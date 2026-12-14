"""No deployment. Two independent ports of frozen PRIME, synchronized costs."""
from rx_v18_math import *
import copy,fcntl
def run():
    from revolution_x.resources import snapshot
    j=Run('metal','PRIME parity',1801)
    with open('runtime/v08/metal.lock','a')as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if snapshot()['host_available_bytes']<7*G:return j.finish(status='low-memory')
        m=frozen('prime');x=pools()[1][:4]
        def cpu(m,x,grad=False):
            with torch.set_grad_enabled(grad):
                m.zero_grad();y=m(x[:,:-1])
                if grad:F.cross_entropy(y.flatten(0,1),x[:,1:].flatten()).backward()
            return y.detach().cpu(),m.E.weight.grad.cpu()if grad else None
        def bench(f):
            a=[]
            for _ in range(16):
                t=clock();f();a.append(clock()-t)
            return np.percentile(a[1:],[50,95]).tolist()
        a,b=cpu(m,x,True)
        rows=[]
        for dev in ('cpu','mps'):
            if dev=='mps':
                if not torch.backends.mps.is_available():continue
                torch.mps.set_per_process_memory_fraction(.12);torch.use_deterministic_algorithms(False)
            gpu=copy.deepcopy(m).to(dev);tx=x.to(dev)
            y,g=cpu(gpu,tx,True)
            err=float((a-y).abs().max());grad=float((b-g).abs().max())
            agree=int((y.argmax(-1)==a.argmax(-1)).sum())
            row=dict(dev=dev,logit=err,grad=grad,agree=agree)
            if err<.001 and grad<.001 and agree==512:
                row.update(forward=bench(lambda:cpu(gpu,tx)),backward=bench(lambda:cpu(gpu,tx,True)))
            if dev=='mps':row['allocated']=torch.mps.driver_allocated_memory()
            rows.append(row);del gpu,tx
        if torch.backends.mps.is_available():torch.mps.empty_cache()
        import mlx.core as mx
        mx.set_memory_limit(12*G);mx.set_cache_limit(2*G)
        w={k:mx.array(v.numpy()) for k,v in m.state_dict().items()}
        mx.eval(w)
        def infer(dtype):
            h=mx.take(w['E.weight'],mx.array(x[:,:-1].numpy().astype('int32')),axis=0)+w['pos']
            h=h.astype(dtype)
            def norm(h,p):return mx.fast.layer_norm(h,w[p+'.weight'].astype(dtype),w[p+'.bias'].astype(dtype),1.e-5)
            def fc(h,p):
                a=h@w[p+'.weight'].astype(dtype).T
                return a+w[p+'.bias'].astype(dtype) if p+'.bias'in w else a
            for i in range(6):
                p=f'blocks.{i%3}.'
                n=norm(h,p+'norm1')
                q,k,v=fc(n,p+'qkv').reshape(4,128,3,4,44).transpose(2,0,3,1,4)
                z=mx.fast.scaled_dot_product_attention(q,k,v,scale=44**-.5,mask='causal')
                g,r=mx.split(mx.sigmoid(fc(n,p+'gate')),2,axis=-1)
                h=h+g*fc(z.transpose(0,2,1,3).reshape(4,128,176),p+'out')
                f=fc(norm(h,p+'norm2'),p+'ff.0')
                h=h+r*fc(.5*f*(1+mx.erf(f*(2**-.5))),p+'ff.2')
            return np.asarray((norm(h,'final')@w['E.weight'].astype(dtype).T).astype(mx.float32))
        for typ in (mx.float32,mx.float16):
            z=infer(typ);err=float(np.max(abs(z-a.numpy())))
            row=dict(dev=str(typ),logit=err,agree=int((z.argmax(-1)==a.numpy().argmax(-1)).sum()))
            if row['agree']==512 and err<.001:row['forward']=bench(lambda:infer(typ))
            row['allocated']=mx.get_peak_memory();rows.append(row)
        j.finish(status='complete',rows=rows)
if __name__=='__main__':run()
