"""Can verified code demonstrations teach the effects of seven small functions?
Explicit primitive dictionary. No Python execution. Only the synthetic teaching split is accessed.
"""
from rx_v14_genesis import *
from rx_v14_bank import expr
def problem():
    snippets=[]
    for r,a,b in zip(read(P/'teach.json'),records(P/'teachers/base.jsonl'),records(P/'teachers/nine.jsonl'),strict=True):
        if r['domain']!='code':continue
        assert r['id']==a['id']==b['id']
        vals=[r['answer'],a['text'].strip(),b['text'].strip()]
        k,m=map(int,re.findall(r'\d+',vals[0]))
        # Bounded probes verified against the original independent generator.
        gold=lambda x:(x-k)*m if '-' in vals[0] else x-math.floor(x/k)*k+m
        for x in range(-141,221):
            assert all(expr(t,x)==gold(x) for t in vals)
        snippets.append((k,m,vals))
    return snippets
def build(snips,points,source):
    rows=[];targets=[];choices=[]
    for j,(a,b,t) in enumerate(snips):
        for x in points:
            fx=[x,x-a,x+a,x*b,x%a,(x-a)*b,x%a+b,(x+a)*b,x%a-b,x//a]
            y=expr(t[source],x)
            rows.append(j);targets.append(y);choices.append(fx)
    return torch.tensor(rows),torch.tensor(choices),torch.tensor(targets)
def main(seed,arm,snips):
    seedall(seed)
    train=[0] if arm=='one' else [-100,-17,0,11,68,113,153]
    idx,options,ys=build(snips,train,{'one':0,'original':0,'4B':1,'9B':2}[arm])
    p=Run(f'transfer-{arm}-{seed}','DISTILL',seed,params=70,steps=64,batch=28,lr=.18,distinct=len(idx),arm=arm,data=digest(idx,options,ys))
    dev=build(snips,[x for x in range(-141,221) if x not in [-100,-17,0,11,68,113,153]],0)
    w=nn.Embedding(7,10);init=flat(w)
    opt=torch.optim.AdamW(w.parameters(),lr=.18)
    schedule=torch.randint(len(idx),(64,28))
    for j,u in enumerate(schedule):
        good=options[u]==ys[u,None];assert good.any(1).all()
        l=w(idx[u]).log_softmax(1)
        loss=-l.masked_fill(~good,-1e6).logsumexp(1).mean()
        opt.zero_grad();loss.backward();opt.step()
        log(p.path/'steps.jsonl',dict(step=j+1,loss=float(loss.detach())))
    x,vals,y=dev;bits=vals[torch.arange(len(x)),w(x).argmax(-1)]==y
    torch.save(dict(model=w.state_dict(),opt=opt.state_dict(),plan=schedule,rng=torch.get_rng_state()),p.path/'64.pt')
    save(p.path/'bits.json',bits.int().tolist())
    p.finish(hits=int(bits.sum()),n=len(bits),delta=float((flat(w)-init).norm()),fingerprint=digest(flat(w)))
    print(seed,arm,int(bits.sum()),len(bits))
if __name__=='__main__':
    snippets=problem()
    for seed in (2711,2713,2719):
        for arm in ['one','original','4B','9B']:main(seed,arm,snippets)
