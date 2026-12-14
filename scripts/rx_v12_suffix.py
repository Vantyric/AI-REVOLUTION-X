"""Post hoc only. Contrast P(Final) before and after a separate code terminator."""
from rx_v12_follow import *
def sample(tok):
    root=Path('runtime/v11/screen')
    cases={r['id']:r for r in read(root/'code.json')}
    for arm,rejected in read(root/'format-audit.json').items():
        if not rejected:continue
        data={r['id']:r for r in read(root/(arm+'.json'))['items']}
        for err in rejected:
            r=data[err['id']]
            v=r['prediction']
            code,extra=re.split(r'(?m)^Final\s*:',v,maxsplit=1)
            assert code.strip() and extra
            yield arm,r['id'],[encode_chat(tok,cases[r['id']]['messages']+[dict(role='assistant',content=x)]) for x in [code.rstrip(),code]]
if __name__=='__main__':
    m,tok=setup()
    m.freeze();mx.random.seed(1212);linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
    tests=list(sample(tok));assert len(tests)==8
    reports={}
    for name in ['base','v11','replay','kl','shield']:
        health()
        if name!='base':load_step(m,Path('runtime/v11/screen/all-1111/step-000040.state.json') if name=='v11' else P/f'{name}-1212/step-000024.state.json')
        results=[]
        for arm,rid,items in tests:
            raw,prefix=[risk(prob(m,tok,x),tok) for x in items]
            results.append(dict(source=arm,id=rid,raw=raw,prefix=prefix))
        reports[name]=results
        print(name,np.mean([r['raw']['eos'] for r in results]),np.mean([r['prefix']['final'] for r in results]))
    save(P/'suffix.json',reports)
