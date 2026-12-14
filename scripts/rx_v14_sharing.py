"""Exact reuse, storage vs work and typed programs. No output cache shared between cases."""
from rx_v14_common import *
def factor(seed):
    rng=np.random.default_rng(seed);key=rng.integers(0,8192,16384)
    group=key//64;slot=key%64;answers=[]
    for kind in ('shared','mixed','independent'):
        a=rng.integers(0,256,(128,64),dtype=np.uint8)
        n={'shared':128,'mixed':64,'independent':0}[kind]
        a[:n]=a[np.arange(n)%8];idx=rng.integers(0,64,16384)
        # Multi-output knowledge blocks. Only the projected column is required per query.
        tab=a[(np.arange(128)[:,None,None]),(np.arange(64)[:,None]*np.arange(64)[None,:])%64]
        t=clock();reps,code=np.unique(tab.reshape(128,-1),axis=0,return_inverse=True)
        reps=reps.reshape(-1,64,64);code=code.astype('uint8');pack=clock()-t
        assert np.array_equal(reps[code],tab)
        raw=tab.nbytes;size=code.nbytes+reps.nbytes
        traces={}
        for mode in ('full','sparse','factor'):
            def infer(k):
                row=group[k];pos=slot[k];col=idx[k]
                if mode=='full':return tab[row,pos][np.arange(len(row)),col]
                return tab[row,pos,col] if mode=='sparse' else reps[code[row],pos,col]
            groups=np.arange(4096)
            t=[]
            for i in range(13):
                start=clock();infer(groups);t.append(clock()-start)
            test=np.arange(4096,len(key));times=[]
            for _ in range(13):
                start=clock();pred=infer(test);times.append(clock()-start)
            g=group[test];u=slot[test];v=idx[test];hits=int((pred==tab[g,u,v]).sum())
            unique=len(np.unique((g*64+u)*64+v))
            if mode=='full':unique=len(np.unique(g*64+u))*64
            if mode=='factor':unique=len(np.unique((code[g].astype(int)*64+u)*64+v))+len(np.unique(g))
            traces[mode]=dict(hits=hits,n=len(test),unique=unique,read=len(test)*{'full':64,'sparse':1,'factor':2}[mode],
                seconds=statistics.median(times),pilot=statistics.median(t[1:]),bytes=size if mode=='factor' else raw)
        choose=min(['factor','sparse'],key=lambda k:traces[k]['pilot']/.00003+traces[k]['bytes']/raw)
        answers.append(dict(kind=kind,encode_s=pack,choose=choose,results=traces))
    return answers
def programs(seed):
    rng=np.random.default_rng(seed)
    n=32;tables=rng.integers(0,n,(12,n));tables[10]=tables[3];tables[11]=tables[4]
    # Composite learned from all primitive pairs. Explicit control-flow skeleton supplied as a prior.
    learned=np.zeros_like(tables)
    for k in rng.permutation(n*12):learned[k//n,k%n]=tables[k//n,k%n]
    ids=rng.permutation(12);code=ids.argsort()
    rows=[]
    for repeat in (1,16,128):
        roots=4096//repeat;init=rng.integers(n,size=roots)
        path=ids[rng.integers(0,10,(roots,64))];suffix=rng.integers(0,10,(4096,4))
        def execute(z,x):
            for j,q in enumerate(x.T):
                op=code[q]
                z=learned[op,z]
                if j%5==0:z=np.where(z%2,learned[(op+1)%10,z],z)
            return z
        def one(mode):
            if mode=='separate':z=execute(init.repeat(repeat),path.repeat(repeat,0))
            else:
                t=execute(init,path)
                # Lossy control conflates nearby states without a future equality witness.
                if mode=='unsafe':t=t//2*2
                z=t.repeat(repeat)
            for q in suffix.T:z=learned[q,z]
            return z
        ref=one('separate')
        for mode in ['separate','exact','unsafe']:
            spans=[]
            for _ in range(6):
                t=clock();res=one(mode);spans.append(clock()-t)
            rows.append(dict(mode=mode,repeat=repeat,n=len(res),hits=int((ref==res).sum()),seconds=statistics.median(spans[1:]),
                             table_lookups=(4096 if mode=='separate' else roots)*(64+13)+4*4096))
    return rows
if __name__=='__main__':
    for s in (2683,2687,2689):
        run=Run(f'sharing-{s}','ODL',s,rows=128)
        run.finish(factors=factor(s),programs=programs(s))
