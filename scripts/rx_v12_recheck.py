"""Challenge halting with real early returns. Retest dual learning at matched cue quality."""
from rx_v12_elastic import *
import rx_v12_dual as dual
def views(seed):
    g=torch.Generator().manual_seed(seed+178)
    return [(x,(c+sum(c.mean(0)*0+torch.randn(c.shape,generator=g)*.8+torch.randn(4,12,generator=torch.Generator().manual_seed(999))[j] for _ in range(3)))/4,y,d) for j,(x,c,y,d) in enumerate(original(seed))]
@torch.no_grad()
def check(seed):
    a=P/f'elastic-cell-{seed}'
    net=Net('cell');net.load_state_dict(torch.load(a/'180.pt',weights_only=False)['weights'])
    w=torch.tensor(read(a/'policies.json')['weights'])
    x,par,order,hops,answer=data(2048,seed+3719)
    def execute(adapt):
        # Real batched returns on equal-hop buckets, matching a length-bucketed server.
        correct=[];depth=[]
        for j in range(1,9):
            sel=hops==j
            v=x[sel];p=par[sel];q=order[sel,j];idx=torch.arange(len(v))
            for i in range(8):
                old=v[idx,q]
                v=net.f(torch.cat([v,v.gather(1,p[:,:,None].expand(-1,-1,5))],2)).softmax(-1)
                u=v[idx,q]
                if adapt and ((u[:,:4].amax(1)*w[0]+u[:,4]*w[1]+(u-old).abs().sum(1)*w[2]+i/8*w[3]+w[4])<=0).all():break
            correct.append(int((v[idx,q,:4].argmax(-1)==answer[sel]).sum()))
            depth.append(i+1)
        return dict(success=sum(correct),depth=depth)
    obs={str(a):execute(a) for a in (True,False)}
    samples={True:[],False:[]}
    for r in range(30):
        for mode in ((True,False) if r%2 else (False,True)):
            start=time.perf_counter()
            assert execute(mode)==obs[str(mode)]
            samples[mode].append(time.perf_counter()-start)
    for k,t in samples.items():obs[str(k)].update(seconds=t,median=float(np.median(t)))
    save(P/f'timing-{seed}.json',obs)
    print(seed,[(v['success'],v['depth'],v['median']) for v in obs.values()])
if __name__=='__main__':
    for s in fit_seeds()[:2]:check(s)
    original=dual.bank
    dual.bank=views
    # Disjoint experiment names, identical adaptation and thresholds
    dual.begin=lambda tag,*args:begin('views-'+tag,*args)
    for s in fit_seeds():
        for arm in ['replay','routed','dual']:dual.run(arm,s)
