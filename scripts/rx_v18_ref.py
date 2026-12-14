"""Isolated offline frozen teachers with disjoint questions and no service connection."""
from rx_v18_common import *
def subset():
    data=read(P/'data/train.json');g=random.Random(181717)
    a=sum([g.sample([r for r in data if r['op']==k],48)for k in range(6)],[])
    g.shuffle(a);return a
def run(k):
    import rx_v15_reference as ref
    from rx_v16_refs import verify
    import gc
    ref.P=P
    t=clock();verify(k);check=clock()-t
    t=clock();m,tok=ref.foundation(k);m.eval();ref.mx.eval(m.parameters());load=clock()-t
    for name,bank,cap in [('teach',subset(),3),('pilot',read(P/'data/pilot.json'),32)]:
        rows=[]
        for i,r in enumerate(bank):
            rule='Classify the required operation. Only output one digit. 0 add, 1 subtract, 2 larger, 3 smaller, 4 multiply, 5 divide.' if name=='teach' else 'Respond with only the final answer. Use ASCII digits.' if r['a']else 'Answer in one sentence in the same language.'
            rows.append(dict(id=str(i),messages=[dict(role='system',content=rule),dict(role='user',content=r['q'])]))
        out=ref.run(m,tok,f'ref{k}-{name}',rows,8,cap,True)
        save(P/f'ref{k}-{name}/answers.json',[v['text']for v in out])
    t=clock();del m,tok;gc.collect();ref.mx.synchronize();ref.mx.clear_cache()
    save(P/f'ref{k}.json',dict(check=check,load=load,unload=clock()-t))
if __name__=='__main__':run(sys.argv[1])
