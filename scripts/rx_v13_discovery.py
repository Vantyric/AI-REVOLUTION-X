"""Black-box residual discovery with learned coordinate compression. No network imports or oracle calls in prediction."""
from rx_v13_common import *
class Lab:
    def __init__(self,base,op,seed):
        self.base=base;self.op=op;self.queries=0;self.volume=0
        rng=random.Random(seed)
        self.maps=[rng.sample(range(base),base) for _ in range(3)]
        self.alphabet=list(itertools.product(range(base),repeat=3))
    def answer(self,word):
        self.queries+=1;self.volume+=len(word)
        s=0;out=[]
        for x in word:
            a,b,d=[m[j] for m,j in zip(self.maps,self.alphabet[x])]
            if self.op=='delay':
                # Two-bit shift. Last symbol alone cannot distinguish all prefixes.
                y=s//2;s=(s%2)*2+((a^b^d)&1)
            else:
                v=(a+b+d+s if self.op=='sum' else a-b-s if self.op=='sub' else (a+1)*b+d+s)
                y=v%self.base;s=abs(v//self.base)
            out.append(y)
        return tuple(out)
def discover(query,m,probes):
    def signature(p):return tuple(query(p+w)[-len(w):] for w in probes)
    prefix=[()];keys={signature(()):0};out=[];trace=[]
    for a,p in enumerate(prefix):
        row=[]
        for x in range(m):
            px=p+(x,)
            y=query(px)[-1];z=signature(px)
            if z not in keys:
                keys[z]=len(prefix);prefix.append(px)
                trace.append([len(prefix),list(px)])
            row.append([y,keys[z]])
        if len(prefix)>40:raise ValueError('state budget')
        out.append(row)
    return np.array(out,dtype=np.int16),trace
def group(tab):
    # Words can share an instruction iff every residual agrees on output AND successor.
    signatures=tab.transpose(1,0,2).reshape(tab.shape[1],-1)
    values,idx,classes=np.unique(signatures,axis=0,return_index=True,return_inverse=True)
    return tab[:,idx],classes
def lattice(alphabet,classes,b):
    # Fit a short integer key from equality constraints on training responses.
    # No digit values or target sums enter the fit. Anchor the first symbol in each channel.
    X=np.eye(b,dtype=np.float64)[alphabet].reshape(len(classes),-1)
    X=X[:,np.arange(3*b)%b!=0]
    _,idx=np.unique(classes,return_index=True)
    A=X-X[idx[classes]]
    e,v=np.linalg.eigh(A.T@A)
    basis=v[:,e<1e-7]
    if basis.shape[1]!=1:return None
    col=basis[:,0]
    scale=np.abs(col[np.abs(col)>1e-5]).min()
    key=np.rint(col/scale).astype(int)
    code=(X@key).astype(int);code-=code.min()
    if len(set(code))!=len(idx) or not np.array_equal(code,code[idx[classes]]):return None
    if code.max()+1!=len(idx):return None
    coeff=np.zeros(3*b,int);coeff[np.arange(3*b)%b!=0]=key;coeff=coeff.reshape(3,b)
    coeff-=coeff.min(1,keepdims=True)
    assert np.array_equal(code,coeff[np.arange(3),alphabet].sum(1))
    return coeff.astype(np.int16),code
def infer(tab,x,flip=False):
    s=np.zeros(x.shape[1],int);ans=[]
    for i,col in enumerate(x):
        if flip and i==len(x)//2:s=(s+1)%len(tab)
        y,s=tab[s,col].T
        ans.append(y)
    return np.stack(ans)
def run(seed,b,op):
    lab=Lab(b,op,seed);m=b**3
    run=Run(f'discovery-{op}{b}-{seed}','ODL',seed,base=b,op=op,symbols=m,remap=lab.maps)
    # Training-only conformance search. Find first failing residual continuation.
    tick=clock()
    tab,events=discover(lab.answer,m,[(0,)])
    rng=np.random.default_rng(seed+19)
    witness=None
    for w in rng.integers(m,size=(96,12)):
        v=lab.answer(tuple(w))
        guess=infer(tab,w[:,None])[:,0]
        if not np.array_equal(v,guess):
            pos=int(np.flatnonzero(v!=guess)[0]);witness=w[max(0,pos-1):pos+1].tolist();break
    initial=len(tab)
    if witness:tab,events=discover(lab.answer,m,[(0,),tuple(witness)])
    discovery_s=clock()-tick;queries=lab.queries;volume=lab.volume
    tic=clock()
    small,code=group(tab)
    alpha=np.array(lab.alphabet)
    result=lattice(alpha,code,b)
    if result is not None:
        coeff,address=result
        assert np.array_equal(tab,tab[:,np.unique(address,return_index=True)[1]][:,address])
        enc=coeff
        table=tab[:,np.unique(address,return_index=True)[1]]
    else:table=small;enc=code.astype(np.int16)
    compress_s=clock()-tic
    # Immediate-output merge is a deliberate negative control.
    _,idx,c=np.unique(tab[0,:,0],return_index=True,return_inverse=True)
    lossy=tab[:,idx][:,c]
    np.savez(run.path/'deploy.npz',table=table,enc=enc)
    np.savez(run.path/'reference.npz',tab=tab,lossy=lossy)
    scores={};n=96
    for length in [8,128,4097]:
        x=rng.integers(m,size=(length,n))
        truth=np.array([lab.answer(tuple(w)) for w in x.T]).T
        raw=alpha[x]
        tic=clock();ref=infer(tab,x);raw_s=clock()-tic
        tic=clock()
        loc=enc[np.arange(3),raw].sum(2) if result is not None else enc[(raw[:,:,0]*b+raw[:,:,1])*b+raw[:,:,2]]
        pred=infer(table,loc);fast_s=clock()-tic
        assert np.array_equal(ref,pred)
        hits=[int(np.all(mat==truth,axis=0).sum()) for mat in (ref,infer(lossy,x),infer(tab,x,True))]
        scores[str(length)]=dict(n=n,exact=hits[0],naive=hits[1],flip=hits[2],dense_s=raw_s,encoded_s=fast_s,hash=digest(x,truth))
    stats=run.finish(discovery_s=discovery_s,compression_s=compress_s,queries=queries,query_symbols=volume,states=len(tab),initial=initial,split=events,witness=witness,
        classes=small.shape[1],lattice=result is not None,raw_bytes=tab.nbytes,compact_bytes=enc.nbytes+table.nbytes,scores=scores)
    print(op,b,seed,'states',initial,len(tab),'key',small.shape[1],stats['lattice'],'bytes',tab.nbytes,stats['compact_bytes'],'4097',hits,'q',queries)
if __name__=='__main__':
    for seed in seeds[:2]:
        for op,b in [('sum',4),('sum',10),('sub',5),('mix',4),('delay',2)]:run(seed,b,op)
