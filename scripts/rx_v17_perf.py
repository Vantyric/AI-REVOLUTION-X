"""Length, feedback, per-token exit and numerical equivalence checks on actual PRIME."""
from rx_v17_measure import *
import fcntl
@torch.inference_mode()
def depth(m,question,policy):
    x=m.prefix(question);steps=[];v=[]
    for _ in range(48):
        ids=torch.tensor([x[-128:]])
        if policy=='two':
            z=m(ids)[0,-1];depth=2
        else:
            a=m(ids,1)[0,-1];depth=1
            if policy=='vote':
                # Same number of block visits as two rounds. Change input context for second view.
                b=m(torch.tensor([[m.bos]+encode(' ')+x[1:]])[:,-128:],1)[0,-1]
                z=a+b;depth=2
            elif policy=='one' or float(a.softmax(-1).max())>float(policy):z=a
            else:
                z=m(ids,2)[0,-1];depth=3
        steps.append(depth);k=int(z.argmax())
        if k>=m.eos:break
        v.append(k);x.append(k)
    return m.text(v),steps
@torch.inference_mode()
def run():
    m=parent(2560)
    job=Run('perf','adaptive',1701)
    rows=[]
    vs=read(V/'corpus/valid.json')
    for shift in ['near','corrupt']:
        for arm in ['one','two','0.85','0.97','vote']:
            t=clock();hit=0;compute=[];coverage=0
            for r in vs:
                q=r['q']
                if shift=='corrupt':q=q[:4]+q[5:6]+q[4:5]+q[6:]
                y,d=depth(m,q,arm)
                hit+=int(y==r['a']);coverage+=int(bool(y));compute.extend(d)
            rows.append(dict(arm=arm,split=shift,hits=hit,n=len(vs),answered=coverage,seconds=clock()-t,tokens=len(compute),block_passes=sum(compute)))
    span=[];pos=m.pos.detach()
    for length in (128,256,512,1024):
        m.pos=nn.Parameter(F.interpolate(pos.T[None],size=length,mode='linear',align_corners=True)[0].T)
        t=clock();ok=0;n=24;first=[]
        for i in range(n):
            a=i%10
            head=encode(['My passcode is ','الرمز هو ','رمزي هو '][i%3]+str(a)+'.')
            end=encode(['Repeat only my passcode.','أعد الرمز فقط.','عيد رمزي بس.'][i%3]+'\nA:')
            junk=encode('User: Tell me a story.\nAssistant: A cat walked past a tree.\n')*100
            seq=[m.bos]+head+junk[:length-len(head)-len(end)-1]+end
            x=torch.tensor([seq]);pred=int(m(x)[0,-1].argmax())
            ok+=int(m.text([pred])==str(a));first.append(pred)
        span.append(dict(length=length,n=n,first_token_hit=ok,seconds=clock()-t,unique=len(set(first)),**limits()))
    m.pos=nn.Parameter(pos)
    caps=[]
    for cap in (64,128,256,512):
        t=clock();prompts=['Write a short story about water.','وين أبدي؟','اشرح عمل البوصلة.','Tell me a story about the stars.']
        ans,ids=m.greedy(prompts,cap)
        caps.append(dict(cap=cap,lengths=list(map(len,ids)),seconds=clock()-t,hits_limit=sum(len(z)==cap for z in ids),unique_words=[len(set(z.split()))for z in ans]))
    job.finish(rows=rows,span=span,caps=caps)
def metal():
    job=Run('metal','numerical',1701)
    from revolution_x.resources import snapshot
    if not torch.backends.mps.is_available()or snapshot()['host_available_bytes']<8*G:
        job.finish(status='unavailable');return
    import copy
    with open('runtime/v08/metal.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.mps.set_per_process_memory_fraction(.12)
        torch.use_deterministic_algorithms(False)
        m=parent(1024);g=copy.deepcopy(m).to('mps')
        x=pool(768,'dev')[0][:4]
        def check(m,x):
            t=clock();m.zero_grad();z=m(x[:,:-1])
            loss=F.cross_entropy(z.flatten(0,1),x[:,1:].flatten());loss.backward()
            return z.detach().cpu(),m.E.weight.grad.cpu(),clock()-t
        a,b,_=check(m,x);gpu=x.to('mps')
        c,d,_=check(g,gpu)
        err=float((a-c).abs().max());grad=float((b-d).abs().max());same=int((a.argmax(-1)==c.argmax(-1)).sum())
        results=[]
        if err<.001 and grad<.001 and same==512:
            for k in range(5):
                results.append([check(m,x)[2],check(g,gpu)[2]])
        job.finish(status='timed' if results else 'rejected',same=same,logit_max=err,grad_max=grad,times=results,allocated=torch.mps.driver_allocated_memory())
if __name__=='__main__':
    if 'mps'in sys.argv:metal()
    else:run()
