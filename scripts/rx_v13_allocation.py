"""Unknown-horizon graph traversal. Stop quality includes wall time and active-row dispatch."""
from rx_v13_common import *
from rx_v12_cpu import torch,nn,F,oh,seedall,tally,ok,flat
CAP=32
def graph(seed,n,shift):
    g=torch.Generator().manual_seed(seed)
    links=torch.rand(n,40,generator=g).argsort(1)
    u=torch.arange(n)
    depth=torch.randint(1,11,(n,),generator=g)
    depth[::6]=torch.randint(17,33,(len(depth[::6]),),generator=g)
    if shift:depth=torch.randint(10,33,(n,),generator=g)
    edges=links.roll(-1,1).gather(1,links.argsort(1))
    last=links[u,depth-1];edges[u,last]=last
    value=torch.randint(8,(n,40),generator=g)
    terminal=torch.zeros(n,40);terminal[u,last]=1
    mark=(terminal*2-1)*1.4+torch.randn(n,40,generator=g)*(.88 if shift else .49)
    x=torch.cat([oh(value,8),mark[:,:,None]],2)
    # The observation has no program length, skill label, or target channel.
    return (edges,x,links[:,0]),depth,value[u,last],terminal
class Gate(nn.Module):
    def __init__(self,width):
        super().__init__();self.f=nn.Sequential(nn.Linear(9,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,9))
    def forward(self,x):return self.f(x)
@torch.no_grad()
def infer(m,inputs,policy,price,depth=None):
    edges,x,pos=inputs;n=len(pos);rows=torch.arange(n)
    answer=torch.zeros(n,dtype=torch.long);counts=torch.zeros(n,dtype=torch.long)
    state=pos;old=torch.full_like(state,-1)
    for j in range(CAP):
        z=m(x[rows,state]);v=z[:,:8].argmax(1)
        answer[rows]=v;counts[rows]+=1
        nxt=edges[rows,state]
        if policy=='fixed':state=nxt;continue
        if policy=='exact':done=nxt==state
        elif policy=='residual':done=state==old
        elif policy=='ideal':done=depth[rows]<=j+1
        elif policy=='confidence':done=z[:,:8].softmax(1).amax(1)>.97
        elif policy=='learned':done=z[:,8]>0.
        elif policy=='value':
            # p(stop) and error cost are computed in the same evaluation as the value.
            done=.875*torch.sigmoid(-z[:,8])<=price
        else:raise ValueError(policy)
        active=~done
        rows,old,state=rows[active],state[active],nxt[active]
        if not len(rows):break
    return answer,counts
def run(seed,width):
    seedall(seed)
    train,_,_,term=graph(seed,1024,False)
    m=Gate(width);opt=torch.optim.AdamW(m.parameters(),lr=.008);init=flat(m)
    exp=Run(f'alloc-{width}-{seed}','ODL',seed,width=width,params=tally(m),data=digest(*train,term),steps=360)
    events=[]
    for i in range(360):
        r=torch.randint(1024,(192,));c=torch.randint(40,(192,))
        x=train[1][r,c];z=m(x)
        loss=F.cross_entropy(z[:,:8],x[:,:8].argmax(1))+F.binary_cross_entropy_with_logits(z[:,8],term[r,c],pos_weight=torch.tensor(30.))
        opt.zero_grad();loss.backward();opt.step()
        events.append(loss.item())
        if i in [179,359]:torch.save(dict(weights=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),step=i+1),exp.path/f'{i+1}.pt')
    save(exp.path/'events.json',events)
    # Choose price with a separate calibration draw. No test-time counterfactual evaluations.
    val,_,y,_=graph(seed+100,384,False)
    choices=[]
    for price in [.0001,.001,.005,.02,.10]:
        a,n=infer(m,val,'value',price)
        choices.append([price,ok(a==y),float(n.float().mean())])
    price=max(choices,key=lambda z:z[1]-.001*z[2])[0]
    results={};raw={}
    for shift in [False,True]:
        test,d,y,_=graph(seed+200,768,shift)
        methods=['fixed','confidence','learned','value','residual','exact','ideal','grouped']
        for size in [1,16,96]:
            # Clock the same complete examples for every policy within each batch size.
            n=96 if size==1 else 768
            def f(policy):
                order=torch.argsort(d[:n]) if policy=='grouped' else torch.arange(n)
                out=torch.empty(n,dtype=torch.long);visited=torch.empty_like(out)
                for group in order.split(size):
                    v,h=infer(m,tuple(t[group] for t in test),('exact' if policy=='grouped' else policy),price,d[group] if policy=='ideal' else None)
                    out[group]=v;visited[group]=h
                return out,visited
            times={k:[] for k in methods}
            for it in range(6):
                perm=methods.copy();random.shuffle(perm)
                for policy in perm:
                    tic=clock();a,nv=f(policy);elapsed=clock()-tic
                    if it:times[policy].append(elapsed)
                    if it==1:
                        tag=f'{int(shift)}-{size}-{policy}'
                        raw[tag]=dict(correct=(a==y[:n]).int().tolist(),visited=nv.tolist())
                        results[tag]=dict(n=n,hits=int((a==y[:n]).sum()),depth=float(nv.float().mean()),early=int((nv<d[:n]).sum()))
            for k,v in times.items():
                tag=f'{int(shift)}-{size}-{k}'
                results[tag].update(ms=1000*statistics.median(v),timings=v)
            limits()
    save(exp.path/'outcomes.json',raw)
    e=exp.finish(price=price,calibration=choices,metrics=results,delta=(flat(m)-init).norm().item())
    print(seed,width,'price',price,[(k,results['0-96-'+k]['hits'],round(results['0-96-'+k]['ms'],2)) for k in methods],round(e['seconds'],2))
if __name__=='__main__':
    for s in seeds[:2]:
        for w in [32,256]:run(s,w)
