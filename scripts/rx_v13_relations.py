"""Learning from whole answers by elimination over Z/8 and inferred token substitutions.
Local cost O(d^2) per independent constraint, syntax and cyclic group supplied.
"""
from rx_v13_bridge import *
def learn(A,b):
    # Keep only independent odd pivots. Discard unresolved even constraints.
    rows={}
    for line,label in zip(A,b):
        v=np.r_[line,label].astype(np.int64)%8
        for p,w in rows.items():v=(v-v[p]*w)%8
        idx=np.flatnonzero(v[:-1]%2)
        if not len(idx):continue
        p=idx[0]
        v=v*v[p]%8 # every odd residue is its own inverse
        for q,w in rows.items():rows[q]=(w-w[p]*v)%8
        rows[p]=v
    out=np.zeros(A.shape[1],int);known=set()
    for p,w in rows.items():
        if np.count_nonzero(w[:-1])==1:
            out[p]=w[-1];known.add(p)
    return out,known
def repair(keys,out,known):
    votes=collections.defaultdict(list)
    for i,j in itertools.combinations(sorted(known),2):
        a=keys[i]^keys[j]
        if len(a)==2:votes[a].append((out[i]+out[j])%8==0)
    subst=[a for a,v in votes.items() if len(v)>=3 and all(v)]
    ans=out.copy();n=0
    for j,k in enumerate(keys):
        if j in known:continue
        possible={(-out[i])%8 for i in known if (keys[i]^k) in subst}
        if len(possible)==1:ans[j]=possible.pop();n+=1
    return ans,n
def encode(ds):
    starts,bags,_,y=parse(ds)
    tokens=[[frozenset(np.flatnonzero(t).tolist()) for t in seq if t.any()] for seq in bags.numpy()]
    return tokens,(y[:,2].numpy()-LETTERS[0]-starts.numpy())%8
def design(clauses,keys):
    index={a:i for i,a in enumerate(keys)}
    mat=np.zeros((len(clauses),len(keys)),int)
    for i,seq in enumerate(clauses):
        for key in seq:mat[i,index[key]]+=1
    return mat
def run(seed):
    # Remove one compound form per language. No target or word order is consulted by the learner.
    raw=corpus(1600,seed,[2,3])
    tr,y=encode(raw)
    valid=[i for i,(_,_,*moves) in enumerate(raw[3]) if -2 not in moves]
    tr=[tr[i] for i in valid];y=y[valid]
    te,z=encode(corpus(768,seed+123,[5,6],True))
    keys=sorted(set(itertools.chain.from_iterable(tr+te)),key=lambda a:sorted(a))
    A=design(tr,keys);X=design(te,keys)
    assert len(keys)==24 and sum(A.any(0))==21
    # Reassign the hidden -2 symbol only. Identical observations make this undetectable.
    alt=(z+X[:,~A.any(0)].sum(1))%8
    exp=Run(f'relation-{seed}','ODL',seed,train=digest(A,y),dev=digest(X,z),dimensions=24)
    stats={}
    for n in [12,24,48,96,192]:
        tic=clock();out,k=learn(A[:n],y[:n]);fix,count=repair(keys,out,k);fit=clock()-tic
        for name,model in [('local',out),('inverse',fix)]:
            tic=clock();v=X@model%8;latency=clock()-tic
            stats[f'{n}-{name}']=dict(hits=int(sum(v==z)),n=len(z),counter=int(sum(v==alt)),known=len(k),
                inserted=count if name=='inverse' else 0,fit_s_including_repair=fit,predict_s=latency)
            np.savez(exp.path/f'{n}-{name}.npz',keys=np.array([sorted(a) for a in keys]),values=model,predictions=v,correct=v==z,counter=v==alt)
    exp.finish(stats=stats)
    print(exp.path.name,stats['96-inverse'])
if __name__=='__main__':
    for s in [1401,1409,1423]:run(s)
