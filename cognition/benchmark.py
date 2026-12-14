from server import verified
from skills import *
import statistics
def challenge():
 g=random.Random(98231)
 for i in range(40):
    a,b=sorted(g.sample(range(20,900),2),reverse=True)
    for k,(q,v)in enumerate([(f'Jana received {b} more books. Before this she owned {a}. Total books?',a+b),(f'كان لرائد {a} دفترا، أعطى زميله {b}. كم بقي لديه؟',a-b),(f'أريد الأكبر من الرصيدين {a} لو {b}؟',a),(f'Pick the smaller parcel by mass, {b} or {a} grams.',b),(f'We bought {a} packs with {b} cards each. How many cards in total?',a*b),(f'وزعنا {a*b} تمرة بالتساوي بين {b} أشخاص. كم لشخص؟',a)]):
        yield q,k,str(v)
    for q in [f'لا تضرب {a} في {b}، اكتب الأرقام فقط',f'Quote the whole sum {a} + {b}',f'لماذا سعر القطعة {a} بعد أن كان {b}؟',f'No calculation, repeat {a} - {b}']:
        yield q,7,''
def run():
    c=verified('cognition.pt');m=Model(*c['cfg']);m.load_state_dict(c['weights']);m.eval()
    gate=controller();gate.load_state_dict(verified('operations.pt')['weights']);gate.eval()
    bank=list(challenge())
    for title,rows in [('dev',read(ROOT/'dev.json')),('story',[(q,a)for q,k,a in bank if k<6]),('negative',[(q,a)for q,k,a in bank if k==7])]:
        qs=[q for q,a in rows]
        start=time.perf_counter()
        out=sum([reply(m,c['abc'],qs[i:i+24],c['cfg'][-1],80 if title=='dev'else 64)for i in range(0,len(qs),24)],[])
        p,k=gate(torch.stack([features(q)for q in qs])).softmax(1).max(1)
        calls=[calc(q,b)if a>.8 else '' for q,a,b in zip(qs,p.tolist(),k.tolist())]
        def exact(ans):return sum(v==a for v,(q,a)in zip(ans,rows))
        print(json.dumps(dict(group=title,n=len(rows),raw_exact=exact(out) if title!='negative'else None,tool_only=exact(calls),calls=sum(map(bool,calls)),seconds=time.perf_counter()-start)))
if __name__=='__main__':run()
