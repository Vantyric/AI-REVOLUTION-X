"""Counterexamples to reliance on memory-erasing doubling, and compilation of a trained lexical operator."""
from rx_v14_anchor import *
def load_model(seed):
    ck=P/f'anchor-latent-{seed}/512.pt'
    if seed==2609 and sha(ck)!='4b67f39871571a67820a24ddb5aac8fccf2ebffc5e50ca027fa03203ac5bcbea':raise ValueError('checksum')
    net=Anchor(False)
    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model'])
    return net.eval()
def stress(seed,kind,depth,n=192):
    rng=random.Random(seed);texts=[];targets=[]
    for i in range(n):
        lang=i%3;terms=LANG[lang];state=rng.randrange(8)
        words=[terms[0],str(state)]
        for _ in range(depth):
            t=LANG[rng.randrange(3)] if kind=='switch' else terms
            a=rng.randint(1,2)
            k=rng.randint(4,7) if kind=='novel' else rng.randint(1,3)
            state=(state+(k if a==1 else -k))%8
            filler=rng.choices(t[5].split(),k=8) if kind=='flood' else [rng.choice(t[5].split())]
            words+=filler+[t[a],str(k)]
        texts.append([ix[w] for w in words]);targets.append((lang,state))
    return group(torch.tensor(texts)),torch.tensor(targets)
@torch.no_grad()
def compile_model(net):
    # Operator and digit jointly address the learned matrix. No gold values enter compilation.
    dense=net.tables.detach().argmax(-1).to(torch.uint8).numpy()
    packed,ids=np.unique(dense.reshape(-1,8),axis=0,return_inverse=True)
    ids=ids.reshape(V,8).astype(np.uint16)
    stem=net.stem.weight.detach().argmax(-1).to(torch.uint8).numpy()
    return dense,packed,ids,stem
def syntax(s):
    tokens=s.strip().split()
    if not 4<=len(tokens)<=258 or len(tokens)%2:raise ValueError('length')
    lang=next((j for j,l in enumerate(LANG) if l[0]==tokens[0]),None)
    if lang is None or tokens[1] not in list('01234567'):raise ValueError('initial')
    for k,v in zip(tokens[2::2],tokens[3::2]):
        if k not in LANG[lang][1:4] or v not in (['2'] if k==LANG[lang][3] else ['1','2','3']):raise ValueError('operation')
    return tokens
def operator(s):
    tokens=syntax(s)
    m=load_model(2609)
    with torch.no_grad():l,z=m(group(torch.tensor([[ix[t] for t in tokens]])))
    return dict(engine='experimental-anchor',verified=False,language=int(l.argmax()),value=int(z.argmax()),steps=len(tokens)//2-1)
def verify(seed):
    exp=Run(f'witness-{seed}','H5',seed,checkpoint=sha(P/f'anchor-latent-{seed}/512.pt'))
    net=load_model(seed);start=clock();dense,packed,ids,stem=compile_model(net);dt=clock()-start
    cases={}
    for kind,d in [('retain',32),('retain',128),('switch',32),('flood',32),('novel',32)]:
        data=stress(seed+7,kind,d);cases[kind+str(d)]=scores(net,data)
    # Enumerate all single-step edges, including each starting state. Verify arbitrary continuation by induction only on hard transitions.
    good=0
    for j,l in enumerate(LANG):
        for x in range(8):
            for op in (1,2,3):
                for b in ([2] if op==3 else [1,2,3]):
                    z=dense[ix[l[0]],x,0]
                    y=dense[ix[l[op]],b,z]
                    good+=int(z==x and y==[0,x+b,x-b,2*x][op]%8 and stem[ix[l[0]]]==j)
    # Filler-free paths with known start and syntax. Exclude uncertain outside-domain merges.
    rng=np.random.default_rng(seed)
    sizes=[]
    for length in [16,64,128]:
        v=rng.integers(8,size=768);z=v.copy()
        op=rng.integers(1,4,size=(length,len(v)));num=np.where(op==3,2,rng.integers(1,4,size=op.shape))
        for a,b in zip(op,num):z=np.choose(a-1,[z+b,z-b,2*z])%8
        addr=np.array([[ix[t] for t in l[:4]] for l in LANG])[np.arange(len(v))%3,op]
        r=np.arange(len(v))
        for mode in ['direct','packed','tree']:
            times=[]
            for _ in range(7):
                t=clock();val=v
                if mode=='tree':
                    m=dense[addr,num]
                    while len(m)>1:m=np.take_along_axis(m[1::2],m[::2],axis=2)
                    val=m[0,r,v]
                else:
                    for a,b in zip(addr,num):val=dense[a,b,val] if mode=='direct' else packed[ids[a,b],val]
                times.append(clock()-t)
            sizes.append(dict(mode=mode,length=length,hits=int((val==z).sum()),n=len(z),seconds=statistics.median(times[1:])))
    save(exp.path/'scores.json',cases)
    np.savez(exp.path/'compiled.npz',packed=packed,ids=ids,stem=stem)
    exp.finish(edges=good,n=168,compile_s=dt,dense=dense.nbytes,storage=packed.nbytes+ids.nbytes,operator_only=net.tables.numel()*4,
        costs=sizes,scores={k:{i:v for i,v in r.items() if i!='bits'} for k,r in cases.items()})
    print(seed,good,{k:v['hits'] for k,v in cases.items()})
if __name__=='__main__':
    for s in (2609,2617,2621):verify(s)
