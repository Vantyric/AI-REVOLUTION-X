"""Induce substitution classes from raw single-step demonstrations. No clause marks at inference.
Test the limits of monotone occurrence alignment on commutative and order-sensitive worlds.
"""
from rx_v13_words import *
def dataset(n,seed,depth,shift,reflect):
    x,l,y,meta,_=corpus(n,seed,depth,shift)
    pairs=[]
    for row,size,ans,(_,start,*moves) in zip(x.tolist(),l.tolist(),y.tolist(),meta):
        p=start
        for d in moves:p=((-p if reflect and d<0 else p)+d)%8
        if not reflect:assert ans[2]==ids[chr(65+p)]
        pairs.append((tuple(row[:size]),(*ans[:2],ids[chr(65+p)])))
    return list(dict.fromkeys(pairs))
def identify(pairs):
    graph=collections.defaultdict(set);groups=collections.defaultdict(list)
    for x,y in pairs:
        for j,word in enumerate(x):groups[(x[:j],x[j+1:])].append((word,y[-1]))
    for group in groups.values():
        for (u,a),(v,b) in itertools.combinations(group,2):
            if a!=b:graph[u].add(v);graph[v].add(u)
    active=set(graph);keys={};i=0
    while active:
        q=[min(active)]
        while q:
            u=q.pop()
            if u not in active:continue
            active.remove(u);keys[u]=i;q.extend(graph[u])
        i+=1
    return keys
def fit(pairs):
    keys=identify(pairs);labels={y[-1] for _,y in pairs}
    # The output alphabet is observable. Other classes are inferred through minimal text pairs.
    table={};forms={};ambiguous=set()
    for x,y in pairs:
        letters=[u for u in x if u in labels]
        if len(letters)!=1:continue
        sig=tuple(sorted((keys[u],u) for u in x if u not in labels and u in keys))
        key=(letters[0],sig)
        if key in table and table[key]!=y[-1]:ambiguous.add(key)
        table[key]=y[-1];forms[tuple(a for a,b in sig)]=y[:2]
    return keys,labels,{k:v for k,v in table.items() if k not in ambiguous},forms
def predict(m,x,arm):
    keys,labels,tab,forms=m;slots=collections.defaultdict(list)
    start=[u for u in x if u in labels]
    if len(start)!=1:return
    s=start[0]
    for u in x:
        if u in keys and u not in labels:slots[keys[u]].append(u)
    groups=tuple(sorted(slots))
    if groups not in forms or not groups or len(set(map(len,slots.values())))!=1:return
    columns=[slots[g] for g in groups]
    if arm=='bag':columns=list(map(sorted,columns))
    if arm=='cross':columns[0]=columns[0][::-1]
    for vals in zip(*columns):
        s=tab.get((s,tuple(zip(groups,vals))))
        if s is None:return
    return (*forms[groups],s)
def run(seed,reflect):
    raw=dataset(4000,seed,[1],False,reflect)
    assert len(raw)==192
    random.Random(seed+2).shuffle(raw)
    tests={'long':dataset(768,seed+200,[5,6],True,reflect),'deep':dataset(384,seed+201,[32],True,reflect)}
    for n in [96,144,192]:
        pairs=raw[:n];exp=Run(f'align-{int(reflect)}-{n}-{seed}','ODL',seed,train=digest(np.frombuffer(repr(pairs).encode(),np.uint8)),examples=n,reflect=reflect)
        t=clock();m=fit(pairs);fit_s=clock()-t
        keys,labels,tab,forms=m
        save(exp.path/'model.json',dict(keys=keys,letters=sorted(labels),table=list(tab.items()),forms=list(forms.items())))
        scores={}
        for name,test in tests.items():
            for arm in ['bag','cross','rank']:
                tic=clock();out=[predict(m,x,arm) for x,y in test];elapsed=clock()-tic
                bits=[int(a==y) for a,(_,y) in zip(out,test)]
                save(exp.path/f'{name}-{arm}.json',bits)
                scores[name+'-'+arm]=dict(hits=sum(bits),n=len(bits),reject=out.count(None),seconds=elapsed)
        exp.finish(fit_s=fit_s,classes=len(set(keys.values())),table=len(tab),json_bytes=(exp.path/'model.json').stat().st_size,scores=scores)
        print(exp.path.name,[v['hits'] for v in scores.values()])
if __name__=='__main__':
    for seed in [1451,1459,1481]:
        for mode in [False,True]:run(seed,mode)
