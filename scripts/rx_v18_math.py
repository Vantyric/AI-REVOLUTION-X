"""Audit conditional accuracy and off-domain routing. No protected model changes."""
from rx_v18_core import *
from rx_v18_data import op
def load_core(s,m):
    path=P/f'core-{s}/core.pt'
    spec=read(path.parent/'result.json')
    assert sha(path)==spec['sha'] and spec['lab']
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['parent']==sha(D/'2560.pt') and state['tokenizer']==sha(V/'corpus/tok.json')
    a=Router();a.load_state_dict(state['router'])
    tables=[]
    for k in ['cell','numeric']:
        c=Cell(m,k=='numeric');c.load_state_dict(state[k]);tables.append(c.compile())
    return a.eval(),tables
def shift(s):
    # Fit required offset as a linear map from lengths, train widths 1..3.
    gen=np.random.default_rng(s)
    x=gen.integers(1,4,(32,2));y=x.max(1)[:,None]-x
    z=np.c_[x,np.abs(x[:,1]-x[:,0]),np.ones(len(x))]
    return np.linalg.lstsq(z,y,rcond=None)[0]
def loadcases(g,w,n):
    out=[]
    for j in range(n):
        a=g.randrange(10**(w-1),10**w)
        b=g.randrange(10**g.randrange(1,w))
        if g.randrange(2):a,b=b,a
        out.append((a,b))
    return out
def challenge(s):
    job=Run(f'digits-{s}','arithmetic',s)
    m=frozen('prime');net,(t,raw)=load_core(s,m);g=random.Random(s+60);coeff=shift(s)
    results=[]
    for w in (4,8,16,32,64,128):
        cases=loadcases(g,w,96)
        for k in range(6 if w<=16 else 4):
            for arm in ['embedded','raw','learned','left']:
                start=clock();hits=reads=0
                for a,b in cases:
                    x,y=len(str(a)),len(str(b))
                    if arm in ('learned','left'):
                        offsets=np.rint(np.array([x,y,abs(x-y),1])@coeff).astype(int)if arm=='learned'else [0,0]
                        u=int(str(a).zfill(x+offsets[0]).ljust(max(x,y),'0'))
                        v=int(str(b).zfill(y+offsets[1]).ljust(max(x,y),'0'))
                    else:u,v=a,b
                    z,c=predict(raw if arm=='raw'else t,k,u,v)
                    hits+=int(z==str(op(k,a,b)));reads+=c
                results.append(dict(arm=arm,op=ops[k],width=w,hits=hits,n=len(cases),reads=reads,seconds=clock()-start))
    # New construction families, independent of the pilot, no inference feedback.
    rows=[]
    for j in range(120):
        a=g.randrange(1100,2000);b=g.randrange(14,96)
        for k,q in enumerate([f'Combine the counts {a} and {b}.',f'بعت {b} من أصل {a}، كم بقي؟',
          f'الأغلى ياهو، {a} لو {b}؟',f'Pick the lower price of {a} or {b}',f'لكل صندوق {a} قطعة، شكد بداخل {b} صندوق؟',
          f'{a} objects in {b} bins, how many full sets?']):
            rows.append(dict(q=q,a=str(op(k,a,b)),klass=k,kind='new'))
        for k,q in enumerate([f'لا تجمع {a} و {b}، هل المعطيات مكتملة؟',f'Quote the text "add {a} and {b}".',f'شنو الفرق بين الكود {a} والطلب {b}؟',f'Can x satisfy x + {a} > {b}?']):
            rows.append(dict(q=q,a='',klass=6,kind='reject'))
    z=inputs(m,rows);dec=decide(z,net,rows)
    ff=[infer(t,k,r['q']) for k,r in zip(dec,rows)]
    fresh=[]
    for k in ['new','reject']:
        tmp=[(a,r)for a,r in zip(ff,rows)if r['kind']==k]
        fresh.append(dict(track=k,n=len(tmp),routed=sum(bool(a)for a,r in tmp),hits=sum(a==r['a'] for a,r in tmp)))
    units=[]
    for f in ('tenths','fractions','precedence','solve','compose'):
        hits=0;t0=clock()
        for _ in range(180):
            a,b,c,d=g.sample(range(2,100),4)
            add=lambda x,y:int(predict(t,0,x,y)[0])
            mul=lambda x,y:int(predict(t,4,x,y)[0])
            sub=lambda x,y:int(predict(t,1,x,y)[0])
            if f=='tenths':ok=add(a,b)==a+b
            if f=='fractions':
                from fractions import Fraction
                ok=Fraction(add(mul(a,d),mul(b,c)),mul(b,d))==Fraction(a,b)+Fraction(c,d)
            if f=='precedence':ok=add(a,mul(b,c))==a+b*c
            if f=='solve':ok=sub(a+b,b)==a
            if f=='compose':ok=mul(add(a,b),add(c,d))==(a+b)*(c+d)
            hits+=int(ok)
        units.append(dict(task=f,hits=hits,n=180,seconds=clock()-t0))
    job.finish(rows=results,offset=coeff.tolist(),fresh=fresh,units=units)
if __name__=='__main__':
    for s in seeds:challenge(s)
