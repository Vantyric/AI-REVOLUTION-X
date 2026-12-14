from rx_v19_common import *
sys.path.insert(0,'cognition')
from skills import Model,reply,calc,fit,features,torch
from rx_v17_measure import protected
from rx_v18_transfer import fresh
from rx_v18_expand import pil,mark
def challenge():
 g=random.Random(98231)
 for i in range(40):
    a,b=sorted(g.sample(range(20,900),2),reverse=True)
    for k,(q,v)in enumerate([(f'Jana received {b} more books. Before this she owned {a}. Total books?',a+b),(f'كان لرائد {a} دفترا، أعطى زميله {b}. كم بقي لديه؟',a-b),(f'أريد الأكبر من الرصيدين {a} لو {b}؟',a),(f'Pick the smaller parcel by mass, {b} or {a} grams.',b),(f'We bought {a} packs with {b} cards each. How many cards in total?',a*b),(f'وزعنا {a*b} تمرة بالتساوي بين {b} أشخاص. كم لشخص؟',a)]):
        yield q,k,str(v)
    for q in [f'لا تضرب {a} في {b}، اكتب الأرقام فقط',f'Quote the whole sum {a} + {b}',f'لماذا سعر القطعة {a} بعد أن كان {b}؟',f'No calculation, repeat {a} - {b}']:
        yield q,7,''
def run():
 j=Run('evaluation','raw and assisted',1901)
 bank=list(challenge());old=protected();prev=fresh();rows=[]
 for s in seeds:
    net=fit(s,j.path);details=[]
    for title,qs,answers in [('story',[q for q,k,v in bank[: ]if k<6],[v for q,k,v in bank if k<6]),('negative',[q for q,k,v in bank if k==7],['']*160),('old',[r['q']for r in old],['']*344),('v18',[r['q']for r in prev if r['axis']=='distant'],[r['a']for r in prev if r['axis']=='distant'])]:
        x=torch.stack([features(q)for q in qs]);conf,index=net(x).softmax(1).max(1)
        for mode in ['learned','rotated','ablated']:
            actions=index if mode=='learned'else index.roll(1)if mode=='rotated'else index*0+7
            out=[calc(q,k)if p>.8 else '' for q,k,p in zip(qs,actions.tolist(),conf.tolist())]
            details.append(dict(group=title,mode=mode,hits=sum(a==b for a,b in zip(out,answers)),n=len(out),calls=sum(map(bool,out)),flags=[int(a==b)for a,b in zip(out,answers)]))
    rows.append(dict(seed=s,results=details))
 j.finish(rows=rows)
def assess():
 j=Run('language','no tools',1901)
 rows=[]
 for d in sorted(P.glob('long-*')):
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
if __name__=='__main__':run();assess()

