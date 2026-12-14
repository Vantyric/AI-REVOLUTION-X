"""ODL follow-up. Counterbalance syntax and lexical coverage independently.
A/B starts and ABC/ACB/BCA clauses in training. Reserve header C and CAB for test.
All shifted test problems have strictly greater depth than any training example.
"""
from rx_v13_reader import *
from rx_v13_bridge import START, END
def transform(ds,header,clause):
    x,l,t,meta,_=ds
    seq=[]
    for j,(row,lang) in enumerate(zip(x.tolist(),[r[0] for r in meta])):
        b=[i for i,w in enumerate(row) if w in START or w in END]
        prefix=row[:b[0]]; p=prefix[-1]
        a,go,now=[[ids[w] for w in phrase.split()] for phrase in ('from go now','من ابدأ الآن','من ابدي هسه')][lang]
        if header=='cover' and j%2:prefix=[go,now,a,p]
        elif header=='novel':prefix=[a,p,go,now]
        for k,(u,v) in enumerate(zip(b,b[1:])):
            act=row[u:u+2];n,m,d=row[u+2:v]
            tails=[[n,m,d],[n,d,m],[m,d,n],[d,n,m]]
            which=3 if clause=='novel' else (j//2+k)%3 if clause=='cover' else 0
            prefix+=act+tails[which]
        seq.append(torch.tensor(prefix+row[b[-1]:l[j]]))
    return torch.nn.utils.rnn.pad_sequence(seq,batch_first=True),torch.tensor(list(map(len,seq))),t,meta,len({tuple(q.tolist()) for q in seq})
def fit(seed,kind,h,c,data,tests):
    seedall(seed)
    x,l,t,meta,uniq=transform(data,h,c)
    m=Reader(kind,48);init=flat(m);steps=1400
    idx=torch.randint(len(x),(steps,64),generator=torch.Generator().manual_seed(seed+37))
    exp=Run(f'order-{kind}-{h}-{c}-{seed}','ODL',seed,params=tally(m),lr=.006,data=digest(x,l,t,idx),arm=kind,header=h,clause=c,examples=len(x),distinct=uniq,steps=steps)
    optimizer=torch.optim.AdamW(m.parameters(),lr=.006)
    curve=[]
    valid=corpus(384,seed+114,[4])
    for j,i in enumerate(idx,1):
        pred,w=m(x[i],l[i])
        loss=-pred[torch.arange(len(i)),t[i,2]-LETTERS[0]].clamp_min(1e-9).log().mean()+.2*F.cross_entropy(w.flatten(0,1),t[i,:2].flatten())
        optimizer.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);optimizer.step()
        log(exp.path/'steps.jsonl',dict(step=j,loss=loss.item(),grad=float(gn)))
        if j%350==0:
            limits();curve.append([j,eval_read(m,valid)['exact']])
            torch.save(dict(model=m.state_dict(),opt=optimizer.state_dict(),rng=torch.get_rng_state(),plan=idx,step=j,vocab=VOC),exp.path/f'{j}.pt')
    scores={}
    for name,ds in tests.items():
        m.eval();r=eval_read(m,ds)
        r.update(by_language=[sum(r['bits'][i::3]) for i in range(3)],unique=ds[-1],sha=digest(*ds[:3]))
        scores[name]=r
    save(exp.path/'scores.json',scores)
    r=exp.finish(curve=curve,delta=float((flat(m)-init).norm()),scores={k:{a:b for a,b in v.items() if a!='bits'} for k,v in scores.items()},tokens=int(l[idx].sum()))
    print(exp.path.name,[v['exact'] for v in scores.values()],round(r['seconds'],1),flush=True)
if __name__=='__main__':
    for s in [1381,1387,1399]:
        tr=corpus(6144,s,[1,2,3]);raw=corpus(768,s+38,[5,6])
        tests={k:transform(raw,h,c) for k,h,c in [('same','base','base'),('head','novel','base'),('clause','base','novel'),('both','novel','novel')]}
        tests['deep']=corpus(384,s+37,[32],True)
        for kind in ['cyclic','matrix']:
            for h,c in itertools.product(['base','cover'],repeat=2):fit(s,kind,h,c,tr,tests)
