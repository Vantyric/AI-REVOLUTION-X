"""Controlled curriculum, finite verification, continuous and discrete symbol channels."""
from rx_v16_common import *
from rx_v12_cpu import torch,nn,F,tally,seedall
def states(s):
    job=Run(f'states-{s}','discrete',s);seedall(s)
    rng=np.random.default_rng(s)
    def make(n,d):
        a=torch.randint(0,4,(n,d));z=[torch.randint(0,6,(n,))]
        for w in a.T:
            p=z[-1];z.append(torch.stack([(p+1)%6,(p*2)%6,(p-1)%6,5-p],1)[torch.arange(n),w])
        return a,torch.stack(z,1)
    x,y=make(512,4);X,Y=make(512,9)
    rows=[]
    for kind in ['soft','hard','mixed']:
        for sup in ['last','two','all']:
            seedall(s);M=nn.Parameter(torch.randn((4,6,6))*.01);opt=torch.optim.Adam([M],lr=.12)
            def run(a,z):
                state=F.one_hot(z[:,0],6).float();out=[]
                for w in a.T:
                    logits=(state[:,None,:]@M[w]).squeeze(1);out.append(logits)
                    soft=logits.softmax(1);hard=F.one_hot(soft.argmax(1),6).float()
                    state=soft+{'soft':0.,'hard':1.,'mixed':.5}[kind]*(hard-soft).detach()
                return torch.stack(out,1)
            for i in range(180):
                v=run(x,y);idx={'last':[-1],'two':[1,3],'all':list(range(4))}[sup]
                loss=F.cross_entropy(v[:,idx].transpose(1,2),y[:,1:][:,idx]);opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():hits=int((run(X,Y)[:,-1].argmax(1)==Y[:,-1]).sum())
            rows.append(dict(kind=kind,sup=sup,hits=hits,loss=float(loss.detach())))
            torch.save(dict(weights=M.detach(),opt=opt.state_dict(),rng=torch.get_rng_state()),job.path/f'{kind}-{sup}.pt')
    job.finish(rows=rows)
def order(s):
    job=Run(f'order-{s}','delayed',s)
    from rx_v16_skills import grid
    x,y=grid(s,768);X,Y=grid(s+500,512)
    a=torch.cat([x,x*x,x[:,0:1]*x[:,1:2],torch.ones(768,1)],1);b=torch.cat([X,X*X,X[:,0:1]*X[:,1:2],torch.ones(512,1)],1)
    labels=2*y[:,:8]-1;rows=[]
    for mode in ('random','error','delayed','diverse'):
        t=clock();steps=[];w=torch.zeros(6,8);g=torch.Generator().manual_seed(s)
        def update(w,j):
            return w+.1*torch.outer(a[j],labels[j]-a[j]@w)
        for ids in torch.randperm(512,generator=g).view(-1,8):
            def utility(i):
                if mode=='error':return float(((labels[i]-a[i]@w)**2).mean())
                if mode=='diverse':return float((a[i]-a[ids].mean(0)).norm())
                z=update(w,i)
                for j in [512,513,514]:z=update(z,j)
                return -float(((a[520:]@z-labels[520:])**2).mean())
            q=ids.tolist()
            if mode!='random':q.sort(key=utility,reverse=True)
            for j in q:w=update(w,j)
            steps.append(int(((b@w>0)==Y[:,:8].bool()).sum()))
        rows.append(dict(mode=mode,steps=steps,seconds=clock()-t))
    job.finish(rows=rows)
def check(s):
    job=Run(f'check-{s}','verifier',s);g=random.Random(s)
    from rx_v12_data import expr
    rows=[]
    for i in range(120):
        a,b=g.randint(2,90),g.randint(1,30)
        meta=[('text',[a,a]if i%3 else [a,b+100],a if i%3 else None),('code',[(j,a*j+b) for j in (0,1,2)],f'x*{a}+{b}'),('logic',[(a,b+100),(b+100,a+200)],a+200)]
        for k,e,y in meta:
            candidates=[y if y is not None else a,b+100,b+100] if k!='code' else [y,y+'+x*(x-1)*(x-2)',y+'-1']
            g.shuffle(candidates)
            def accept(c,extra):
                if k=='logic':
                    frontier={a}
                    for _ in range(2):frontier={v for u,v in e if u in frontier}
                    return c in frontier
                if k=='text':return all(z==c for z in e)
                return all(expr(c,x)==u for x,u in e)and (not extra or expr(c,5)==e[0][1]+5*(e[1][1]-e[0][1]))
            for mode in ('vote','one','check','extra'):
                t=clock()
                if mode=='vote':z=collections.Counter(candidates).most_common(1)[0][0]
                else:z=next((c for c in (candidates[:1] if mode=='one'else candidates)if accept(c,mode=='extra')),None)
                rows.append(dict(mode=mode,domain=k,hit=z==y,abstain=z is None,seconds=clock()-t))
    job.finish(rows=rows)
if __name__=='__main__':
    for s in seeds:
        for fn in (states,order,check):fn(s)
