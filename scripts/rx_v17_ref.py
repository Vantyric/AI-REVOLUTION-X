"""Offline reference questions and token-independent verified teaching."""
from rx_v17_common import *
from rx_v17_bank import grade
def family():
    for j in range(144):
        a=108+j*7;b=2+j%9
        q,y=[(f'Last decimal digit of {a}.',a%10),(f'Is {a} even? Give 1 for even and 0 otherwise.',int(a%2==0)),
           (f'كم عدد الخانات في {a*b*17}؟',len(str(a*b*17))),(f'أعطني الباقي عند قسمة {a} على {b}.',a%b)][j%4]
        yield dict(id=f'learn{j}',q=q,targets=[str(y)],mode='exact')
def main(k):
    import rx_v15_reference as ref
    from rx_v16_refs import verify
    import gc
    ref.P=P
    t=clock();verify(k);check=clock()-t
    t=clock();m,tok=ref.foundation(k);m.eval();ref.mx.eval(m.parameters());load=clock()-t
    obs={}
    for track,bank,cap in [('teach',list(family()),8),('pilot',read(P/'pilot.json'),32)]:
        rows=[]
        for r in bank:
            rule='Answer in one sentence in the same language.' if r['mode']=='open' else 'Respond with only the requested word, expression, or final answer. Use ASCII digits.'
            rows.append(dict(id=r['id'],messages=[dict(role='system',content=rule),dict(role='user',content=r['q'])]))
        out=ref.run(m,tok,f'ref{k}-{track}',rows,8,cap,True)
        flags=[grade(r,y['text'])for r,y in zip(bank,out,strict=True)]
        obs[track]=dict(flags=flags,score=sum(flags),closed=sum(h for h,r in zip(flags,bank)if r['mode']!='open'),answered=sum(bool(y['text'].strip())for y in out))
    t=clock();del m,tok;gc.collect();ref.mx.synchronize();ref.mx.clear_cache()
    save(P/f'ref{k}.json',dict(check=check,load=load,unload=clock()-t,**obs))
    print(k,load,obs['pilot']['score'],obs['teach']['score'])
if __name__=='__main__':main(sys.argv[1])
