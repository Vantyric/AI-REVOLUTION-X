from rx_v19_eval import *
from rx_v18_math import frozen,answers
from skills import controller
def export():
 rows=[r for f in P.glob('*/results.jsonl')for r in records(f)if r['cfg'][1:]==[176,3,'transformer',256] and r['loss']=='answer']
 r=max(rows,key=lambda a:(a['hits'],-a['dev']))
 root=Path('cognition')
 save(P/'selected.json',r)
 hashes={}
 for dest,file,fields in [('cognition',P/r['name']/(str(r['step'])+'.pt'),['weights','cfg','abc']),('operations',P/'evaluation/gate-1901.pt',['weights'])]:
    st=torch.load(file,weights_only=True,map_location='cpu')
    p=root/(dest+'.pt')
    torch.save({k:st[k]for k in fields},p);hashes[p.name]=sha(p)
 save(root/'weights.json',hashes)
 print(r)
def routed():
 j=Run('routed','PRIME plus calculator',1901)
 bank=protected();base=read(S/'measure/parent.json')
 m=frozen('prime')
 qs=[r['q']for r in bank]
 old=answers(m,bank[:90],64)+answers(m,bank[90:],32)
 rows=[]
 for s in seeds:
    net=controller()
    net.load_state_dict(torch.load(P/f'evaluation/gate-{s}.pt',weights_only=True)['weights'])
    conf,index=net(torch.stack([features(q)for q in qs])).softmax(1).max(1)
    out=[(calc(q,k)if p>.8 else '')or v for q,k,p,v in zip(qs,index.tolist(),conf.tolist(),old)]
    flags=[int(v==r['a'])for r,v in zip(bank,out)]
    lost=[i for i,(a,b)in enumerate(zip(base,flags))if a>b]
    rows.append(dict(seed=s,old=sum(flags),lost=len(lost),direct=sum(i>=314 for i in lost),baseline=sum(v==r['a']for r,v in zip(bank,old))))
 j.finish(rows=rows)

def assess():
 j=Run('final-language','no tools',1901)
 rows=[]
 for d in sorted(P.glob('extended-*')):
    for p in sorted(d.glob('*.pt'),key=lambda p:int(p.stem)):
        if int(p.stem)<512:continue
        a=torch.load(p,weights_only=True,map_location='cpu');m=Model(*a['cfg']);m.load_state_dict(a['weights']);m.eval()
        def respond(qs):
            return sum([reply(m,a['abc'],qs[i:i+24],a['cfg'][-1],64)for i in range(0,len(qs),24)],[])
        b=pil();old=protected();st=[(q,v)for q,k,v in challenge()if k<6];t=clock()
        out=respond([r['q']for r in b+old]+[q for q,v in st])
        keep=[int(r['a']==v)for r,v in zip(old,out[len(b):])]
        base=read(S/'measure/parent.json')
        delta=[i for i,(x,y)in enumerate(zip(base,keep))if x>y]
        rows.append(dict(path=str(p),pilot=mark(b,out[:len(b)]),old=sum(keep),lost=len(delta),direct=sum(i>=314 for i in delta),story=sum(y==v for y,(q,v)in zip(out[-len(st):],st)),seconds=clock()-t))
        save(j.path/(d.name+'-'+p.stem+'.json'),out)
 j.finish(rows=rows)
if __name__=='__main__':export();routed();assess()
