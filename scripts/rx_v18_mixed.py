"""Matched calls with fresh offline MLX responses. Includes CPU gating and queue overhead."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
from rx_v18_math import *
def run():
    from rx_v16_refs import verify
    import rx_v15_reference as ref
    ref.P=P
    t=clock();verify('9');m,tok=ref.foundation('9');m.eval();ref.mx.eval(m.parameters())
    parent=frozen('prime');gate,(table,_)=load_core(1801,parent);load=clock()-t
    rows=pil()
    for mode in ['mix9','random9']:
        start=clock()
        actions=decide(inputs(parent,rows),gate,rows)
        out=[infer(table,k,r['q'])for k,r in zip(actions,rows)]
        if mode=='random9':
            slots=random.Random(1801).sample(range(len(rows)),sum(map(bool,out)))
            use=[j for j in slots if not out[j]]
            base=answers(parent,[rows[j]for j in use],32)
            for j,v in zip(use,base):out[j]=v
            other=[j for j in range(len(rows))if j not in slots]
        else:other=[j for j,v in enumerate(out)if not v]
        cpu_gate=clock()-start;req=[]
        for i in other:
            rule='Respond with only the final answer. Use ASCII digits.' if rows[i]['a']else 'Answer in one sentence in the same language.'
            req.append(dict(id=str(i),messages=[dict(role='system',content=rule),dict(role='user',content=rows[i]['q'])]))
        results=ref.run(m,tok,mode,req,8,32,True)
        for j,v in zip(other,results):out[j]=v['text']
        elapsed=clock()-start
        save(P/mode/'answers.json',out);save(P/mode/'score.json',dict(cpu_gate=cpu_gate,load=load,elapsed=elapsed,ref=len(other),**mark(rows,out)))
if __name__=='__main__':run()
