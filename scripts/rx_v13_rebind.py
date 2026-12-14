"""Repair prototype collisions using cross-validated response conflict. Compare fresh cues with same multiview access."""
from rx_v13_operations import *
def clusters(x,q,y,radius):
    centres=[];counts=[];votes=[]
    for a,u,b in zip(x,q,y):
        d=np.sum((np.array(centres)-u)**2,axis=1) if centres else []
        i=int(np.argmin(d)) if len(d) else 0
        if not len(d) or d[i]>radius:
            i=len(centres);centres.append(u.copy());counts.append(0);votes.append(np.zeros((D,D),int))
        counts[i]+=1;centres[i]+=(u-centres[i])/counts[i];votes[i][a,b]+=1
    return np.array(centres),np.array(votes)
def select(x,q,y):
    fit=np.arange(len(x))<len(q)*.75;curve=[]
    for radius in [.15,.3,.5,.75,1.,1.5,2.]:
        keys,v=clusters(x[fit],q[fit],y[fit],radius)
        train_err=(v.sum(2)-v.max(2)).sum()/fit.sum()
        error=1-(v.argmax(2)[nearest(q[~fit],keys),x[~fit]]==y[~fit]).mean()
        curve.append([float(error+train_err+.0002*len(keys)),radius,len(keys)])
    r=min(curve)[1];keys,v=clusters(x,q,y,r)
    f=v.argmax(2);functions,reindex=np.unique(f,axis=0,return_inverse=True)
    return keys,functions,reindex,curve
def run(seed):
    x,q,y,k=training(seed);M,A,B=world(seed)
    exp=Run(f'rebind-{seed}','ODL',seed,data=digest(x,q,y))
    keys,F,map_,curve=select(x,q,y)
    np.savez(exp.path/'bank.npz',keys=keys,functions=F,map=map_)
    net=Router(False);net.load_state_dict(torch.load(P/f'ops-unified-{seed}/720.pt',weights_only=False)['model']);net.eval()
    stats={};records={}
    for mode,sigma in [('mild',.09),('noisy',.6),('remap',.09)]:
        rg=np.random.default_rng(seed+200);A2=A[::-1] if mode=='remap' else A
        demo=cues(k,A2,B,rg,.09)
        k2,f2,m2,_=select(x,demo,y)
        for length in [32,64,128]:
            n=384
            ops=rg.integers(0,K,(n,length))
            z=rg.integers(D,size=(n,2));flags=rg.integers(0,2,(3,n,length)).astype(bool)
            obs=cues(ops,A2,B,rg,sigma)
            gold=vm(z[:,0],z[:,1],M[ops],*flags)
            for count in ([1,4,16] if mode=='noisy' else [1]):
                noise=np.random.default_rng(seed+length*3)
                tic=clock()
                inp=obs.copy()
                for _ in range(count-1):inp+=cues(ops,A2,B,noise,sigma)
                inp/=count;obs_s=clock()-tic
                for arm in ['induced','unified','rebind']:
                    if arm=='rebind' and mode!='remap':continue
                    t=clock()
                    if arm=='induced':fn=F[map_[nearest(inp,keys)]]
                    elif arm=='rebind':fn=f2[m2[nearest(inp,k2)]]
                    else:fn=look(net,inp)
                    rt=clock()-t;h=vm(z[:,0],z[:,1],fn,*flags)==gold
                    tag=f'{mode}-{length}-{count}-{arm}'
                    stats[tag]=dict(hits=int(h.sum()),observation_s=obs_s,route_s=rt,total_s=clock()-t+obs_s)
                    records[tag]=h.astype(int).tolist()
            limits()
    save(exp.path/'scores.json',records)
    exp.finish(curve=curve,laws=laws(F),keys=len(keys),bytes=keys.nbytes+F.nbytes+map_.nbytes,stats=stats)
    print(seed,min(curve),laws(F),[(k,v['hits']) for k,v in stats.items() if '-128-' in k],flush=True)
if __name__=='__main__':
    for seed in seeds:run(seed)
