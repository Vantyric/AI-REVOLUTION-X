"""Induce codebook centroids from unlabelled recurrent posteriors. Independent equivalence and transfer checks."""
from rx_v13_neural import *
from rx_v13_discovery import Lab,infer
from collections import deque

def prove(root):
    info=read(root/'recipe.json');s=info['settings'];b=s['base']
    lab=Lab(b,s['op'],info['seed'])
    m=np.load(root/'deploy.npz');raw=np.array(lab.alphabet)
    code=m['enc'];tab=m['table']
    lut=tab[:,code[np.arange(3),raw].sum(1)] if code.ndim==2 else tab[:,code]
    assert np.array_equal(lut,np.load(root/'reference.npz')['tab'])
    queue=deque([(0,0)]);visited=set();violations=0
    # Paired reachable-state product against an independently stated arithmetic relation.
    while queue:
        state,mem=queue.popleft()
        if (state,mem) in visited:continue
        visited.add((state,mem))
        for q,(x,y,z) in enumerate(lab.alphabet):
            a=lab.maps[0][x];c=lab.maps[1][y];d=lab.maps[2][z]
            if lab.op=='delay':
                out=int(mem>=2);nxt=2*(mem&1)+(a+c+d)%2
            elif lab.op=='sub':
                out=(a+b-c-mem)%b;nxt=int(a<c+mem)
            else:
                total=sum([a,c,d,mem]) if lab.op=='sum' else sum([c]*(a+1)+[d,mem])
                nxt,out=divmod(total,b)
            v,t=lut[state,q];violations+=int(v!=out)
            if (int(t),nxt) not in visited:queue.append((int(t),nxt))
    assert not violations and len(visited)==len(tab)
    # Both paths pay for input mapping.
    x=np.random.default_rng(info['seed']+400).integers(b,size=(1024,64,3))
    base=infer(lut,(x[:,:,0]*b+x[:,:,1])*b+x[:,:,2])
    ti=[[],[]]
    for r in range(12):
        for k in ([0,1] if r%2 else [1,0]):
            t=clock()
            ids=(x[:,:,0]*b+x[:,:,1])*b+x[:,:,2]
            if k==1:ids=code[np.arange(3),x].sum(2) if code.ndim==2 else code[ids]
            y=infer(tab if k else lut,ids)
            ti[k].append(clock()-t)
            assert np.array_equal(y,base)
    return dict(name=root.name,transitions=len(visited)*b**3,violations=violations,medians=np.median(ti,1).tolist(),times=ti)

@torch.no_grad()
def fit_codes(m,samples,k):
    z=oh(torch.zeros(len(samples),dtype=torch.long),m.h)
    cloud=[z[:1]]
    for digit in samples.transpose(0,1):
        z=m(digit,z)[:,m.base:].softmax(1);cloud.append(z)
    x=torch.cat(cloud)
    # Reserve a distinct initial code, then farthest-first and fixed-start Lloyd.
    centres=x[:1]
    for i in range(1,k):
        dist=torch.cdist(x,centres).min(1).values
        centres=torch.cat([centres,x[dist.argmax()][None]])
    for _ in range(12):
        idx=torch.cdist(x,centres).argmin(1)
        for i in range(1,k):
            if (idx==i).any():centres[i]=x[idx==i].mean(0)
    return centres
@torch.no_grad()
def induce(m,test,train,k):
    centres=fit_codes(m,train,k)
    d=torch.cartesian_prod(*[torch.arange(m.base)]*3)
    y=m(d.repeat(k,1),centres.repeat_interleave(len(d),0))
    table=torch.stack((y[:,:m.base].argmax(1),torch.cdist(y[:,m.base:].softmax(1),centres).argmin(1)),1).reshape(k,-1,2)
    x,v,_=test
    idx=((x[:,:,0]*m.base+x[:,:,1])*m.base+x[:,:,2]).numpy().T
    out=infer(table.numpy(),idx).T
    return int((out==v.numpy()).all(1).sum()),centres,table
def train(seed,base,steps,kind='attention'):
    seedall(seed)
    m=Cell(base,3,kind);init=flat(m)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001)
    tr=make(base,'sum',8192,8,seed+10)
    va=make(base,'sum',128,32,seed+180)
    test=make(base,'sum',256,128,seed+678)
    schedule=torch.randint(8192,(steps,64))
    run=Run(f'posterior-{base}-{seed}','ODL',seed,params=tally(m),data=digest(*tr,*va,*test),lr=.003,steps=steps,batch=64)
    state=[]
    for i,idx in enumerate(schedule,1):
        o=predict(m,tr[0][idx]);loss=F.cross_entropy(o[:,:,:base].reshape(-1,base),tr[1][idx].flatten())
        opt.zero_grad();loss.backward();g=nn.utils.clip_grad_norm_(m.parameters(),3.,error_if_nonfinite=True);opt.step()
        log(run.path/'events.jsonl',dict(step=i,loss=float(loss.detach()),grad=float(g)))
        if i in (240,480,960,steps):
            m.eval();limits()
            a=score(m,va,'soft');z=score(m,va,'discrete')
            state.append([i,a['exact'],z['exact']])
            torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=i,plan=schedule),run.path/f'{i}.pt')
            m.train()
    m.eval()
    by_k=[];best=-1
    for k in (2,3,4,6,10,16):
        good,centres,table=induce(m,va,tr[0][:256],k)
        by_k.append([k,good])
        if good>best:best=good;selected=k
    exact,centres,table=induce(m,test,tr[0][:256],selected)
    torch.save(dict(codebook=centres,table=table),run.path/'compiled.pt')
    summaries={k:score(m,test,k) for k in ('soft','discrete')}
    save(run.path/'scores.json',summaries)
    res=run.finish(curve=state,calibration=by_k,k=selected,compiled=exact,soft=summaries['soft']['exact'],hard=summaries['discrete']['exact'],delta=float((flat(m)-init).norm()))
    print(run.path.name,by_k,exact,res['soft'],res['hard'],round(res['seconds'],1),flush=True)
if __name__=='__main__':
    save(P/'equivalence.json',[prove(p) for p in sorted(P.glob('discovery-*'))])
    for s in seeds:
        for b in [4,10]:train(s,b,1800)
