"""Read-only audit of independent language runs and frozen pilot. No answer lookup."""
from rx_v17_lm import *
from rx_v17_bank import grade
def restore(path):
    w=torch.load(path,map_location='cpu',weights_only=True)
    m,size=build(w['cfg']['kind']);m.load_state_dict(w['weights']);return m.eval()
def replay():
    job=Run('replay','restore',1701)
    path=P/'lm-1024-reset-1701'
    p=path/'32.pt';w=torch.load(p,map_location='cpu',weights_only=True)
    m=restore(p);o=opt(m);o.load_state_dict(w['opt']);torch.set_rng_state(w['rng'])
    g=stream(768,1701,'reset')
    for _ in range(32):next(g)
    expected=records(path/'train.jsonl')
    delta=[]
    for step in range(33,129):
        v=update(m,o,next(g),step,'reset',None)
        delta.append(abs(v['nll']-expected[step-1]['nll']))
        assert v==expected[step-1]
    ref=torch.load(path/'128.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(x,ref['weights'][k]) for k,x in m.state_dict().items())
    assert all(torch.equal(v,ref['opt']['state'][k][i])for k,row in o.state_dict()['state'].items()for i,v in row.items())
    job.finish(steps=len(delta),error=max(delta),weights_equal=True,optimizer_equal=True,rng_equal=torch.equal(torch.get_rng_state(),ref['rng']))
def protected():
    return read(V/'corpus/valid.json')+read(V/'corpus/number.json')+[dict(q=r['q'],a=r['a'],lang=r['lang'],family=r['family']) for r in read(V/'corpus/train.json') if r['family']=='greeting']
def answers(m,rows,cap):
    out=[]
    for i in range(0,len(rows),32):
        qs=[r['q']for r in rows[i:i+32]]
        out+=m.greedy(qs,cap)[0]
    return out
def keep(m,rows=None):
    rows=rows or protected()
    pred=answers(m,rows[:90],64)+answers(m,rows[90:],32)
    return [int(a==b['a'])for a,b in zip(pred,rows,strict=True)]
def exam(m,path,full=True):
    t=clock();a=keep(m);old=read(P/'measure/parent.json') if (P/'measure/parent.json').exists() else a
    out=dict(near=sum(a[:90]),number=sum(a[90:314]),direct=sum(a[314:]),lost=sum(x>y for x,y in zip(old,a)),lost_direct=sum(x>y for x,y in zip(old[314:],a[314:])),keep=a)
    if full:
        rows=read(P/'pilot.json');pred=answers(m,rows,32)
        flags=[grade(r,z)for r,z in zip(rows,pred)]
        save(path/'pilot.json',dict(out=pred,flags=flags))
        out.update(overall=sum(flags),closed=sum(v for r,v in zip(rows,flags)if r['mode']!='open'),answered=sum(bool(z)for z in pred),unique=len(set(pred)),invalid=sum('�'in z for z in pred))
    out['cost']=clock()-t
    return out
def select():
    paths=sorted(P.glob("lm-*-1701"))
    un=[r for p in paths if '1024-'in p.name or '2560-'in p.name for r in records(p/'curve.jsonl')]
    best=min(un,key=lambda x:x['dev']['bpb'])
    b=P/f"lm-{best['kind']}-{best['recipe']}-1701"/(str(best['step'])+'.pt')
    assert sha(b)==best['sha']
    save(P/'prose.json',dict(**best,path=str(b),criterion='Minimum stage A development BPB for 1.09M continuation, seed 1701',approved=False))
def measure():
    select()
    job=Run('measure','prose',1701)
    valid=read(P/'prose.json');rows=[]
    for tag,p in [('original',D/'2560.pt'),('early',D/'1024.pt'),('selected',Path(valid['path']))]:
        m=load_prime(p)
        dest=job.path/tag;dest.mkdir()
        result=exam(m,dest);print(tag,result['near'],result['number'],result['overall'],result['lost'])
        if tag=='original':save(job.path/'parent.json',result['keep'])
        rows.append(dict(tag=tag,held=loss(m,768,'held'),**result))
    for f in sorted(P.glob('lm-*/curve.jsonl')):
        r=records(f)[-1]
        p=f.parent/(str(r['step'])+'.pt');assert sha(p)==r['sha']
        m=restore(p);t=clock()
        h=loss(m,r['size'],'held',r['rounds'])
        rows.append(dict(tag=f.parent.name,held=h,cost=clock()-t))
    job.finish(rows=rows)
if __name__=='__main__':
    for key in sys.argv[1:]:{'measure':measure,'replay':replay}[key]()
