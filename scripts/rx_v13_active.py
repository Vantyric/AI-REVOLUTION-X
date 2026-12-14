"""Active structural completion. Paired pool size, annotation budget, no access to dev at selection.
The first 72 demonstrations are shared. Each purchase is only one-step feedback.
"""
from rx_v13_orbit import *
def adapt(seed,rw,method):
    train=data(seed,4000,[1],False,rw)
    random.Random(seed+2).shuffle(train)
    given=train[:72];pool=train[72:]
    exp=Run(f'active-{int(rw)}-{method}-{seed}','ODL',seed,method=method,random_world=rw,train=hashlib.sha256(repr(train).encode()).hexdigest())
    scores={};states={};purchases=[];start=clock()
    for j in range(9):
        m=fit(given)
        model,k=complete(m,True)
        states[len(given)]=model
        keys,labels,tab,forms=model
        save(exp.path/f'{len(given)}.json',dict(keys=keys,labels=sorted(labels),table=list(tab.items()),forms=list(forms.items()),cycles=k,purchases=purchases))
        if j==8:break
        # Pool prompts are available to every arm. Priority = not inferable, then rare slots.
        freq=collections.Counter(w for x,y in given for w in x)
        def score(x):
            return (method=='uncertain' and predict(model,x,'rank') is None,
                    sum(1/(1+freq[u]) for u in x) if method!='random' else 0)
        idx=sorted(range(len(pool)),key=lambda i:score(pool[i][0]),reverse=True)[:4]
        given.extend(pool[i] for i in idx)
        purchases+= [train.index(pool[i]) for i in idx]
        pool=[v for i,v in enumerate(pool) if i not in idx]
    spent=clock()-start
    test=data(seed,768,[5,6],True,rw)
    for n,model in states.items():
        tic=clock();out=[predict(model,x,'rank') for x,y in test];lat=clock()-tic
        bits=[int(a==y) for a,(_,y) in zip(out,test)]
        save(exp.path/f'check-{n}.json',bits)
        scores[str(n)]=dict(hits=sum(bits),n=len(bits),reject=out.count(None),seconds=lat)
    exp.finish(scores=scores,adapt_s=spent)
    print(exp.path.name,[v['hits'] for v in scores.values()])
if __name__=='__main__':
    for seed in [1543,1553,1559,1567,1571,1579]:
        for rw in [False,True]:
            for method in ['random','rare','uncertain']:adapt(seed,rw,method)
