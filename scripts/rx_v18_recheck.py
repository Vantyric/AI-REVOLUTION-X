"""Recover saved states, trace repeat exposure, catch invalid denominators and test incremental decoding."""
from rx_v18_perf import *
def resume():
    j=Run('replay','resume',1801)
    s=1801
    a=torch.load(P/'core-1801/core.pt',weights_only=True)
    net=Router();net.load_state_dict(a['router'])
    opt=torch.optim.AdamW(net.parameters(),lr=.008);opt.load_state_dict(a['router_opt'])
    torch.set_rng_state(a['rng'])
    m=frozen('prime')
    rows=trainrows();x=inputs(m,rows);y=torch.tensor([v['op']if v['op']>=0 else 6 for v in rows])
    # Reproduce 480 exact updates and branch once from identical generator state.
    torch.manual_seed(s);twin=Router();o=torch.optim.AdamW(twin.parameters(),lr=.008)
    used=set()
    def update(net,opt,ix):
        loss=F.cross_entropy(net(x[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
        return loss.item()
    for _ in range(480):
        ix=torch.randint(len(y),(96,));used.update(ix.tolist());update(twin,o,ix)
    unique=len(used)
    err=max(float((p-q).abs().max().detach())for p,q in zip(twin.parameters(),net.parameters()))
    assert err==0
    torch.set_rng_state(a['rng'])
    ix=torch.randint(len(y),(96,));loss=update(net,opt,ix)
    torch.set_rng_state(a['rng'])
    assert loss==update(twin,o,torch.randint(len(y),(96,)))
    after=max(float((p-q).abs().max().detach())for p,q in zip(twin.parameters(),net.parameters()))
    assert after==0
    repeats={}
    for p in sorted(P.glob('*/order.json')):
        order=[tuple(x)for x in read(p)];repeats[p.parent.name]=len(set(order))*128
    valid=[]
    for s in seeds:
        g=random.Random(s+60);r=read(P/f'digits-{s}/result.json');invalid=0
        for w in (4,8,16):
            cases=loadcases(g,w,96);invalid+=sum(not b for a,b in cases)
        n=sum(v['n']for v in r['rows']if v['arm']=='embedded')
        hits=sum(v['hits']for v in r['rows']if v['arm']=='embedded')
        assert hits==n-invalid
        valid.append(dict(seed=s,n=n,invalid=invalid,hits=hits))
    j.finish(equal=err,next_equal=after,next_loss=loss,router_unique=unique,repeat=46080-unique,unique_target_positions=repeats,valid=valid)
@torch.inference_mode()
def timing():
    j=Run('cached','paired KV',1801)
    m=frozen('prime');bank=protected()+pil()[::4]+[dict(q='a '*120+str(i))for i in range(4)]
    rows=[];ref=None
    for k in range(3):
        for mode in (['base','kv'] if k%2==0 else ['kv','base']):
            t=clock();runs=[reply(m,r['q'],64 if i<90 else 32,mode) for i,r in enumerate(bank)]
            ans,steps,tt,elapsed,cache=zip(*runs)
            if ref is None:ref=ans
            rows.append(dict(rep=k,mode=mode,n=len(ans),seconds=clock()-t,p=np.percentile(elapsed,[50,95]).tolist(),first=np.percentile(tt,[50,95]).tolist(),memory=max(cache),differences=sum(a!=b for a,b in zip(ans,ref)),steps=sum(steps)))
    j.finish(rows=rows)
if __name__=='__main__':resume();timing()
