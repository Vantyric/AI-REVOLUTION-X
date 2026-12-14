"""Repeat layer probes with validated tensor names. No update to any checkpoint."""
from rx_v12_follow import *
def probes(m,tok):
    def loss(mod,it):return assistant_loss(mod,*batch(it))[0]
    fn=nn.value_and_grad(m,loss)
    result=[]
    for r in read(P/'guard.json'):
        y,g=fn(m,chat(r,tok));mx.eval(y,g)
        a=dict(tree_flatten(g));magnitudes={}
        for i in range(len(m.layers)-4,len(m.layers)):
            block={k:v for k,v in a.items() if f'layers.{i}.' in k}
            assert len(block)==14
            magnitudes[str(i)]=norm(block)
        assert math.isclose(sum(v*v for v in magnitudes.values()),norm(a)**2,rel_tol=.0001)
        result.append(dict(domain=r['domain'],id=r['id'],loss=float(y),layers=magnitudes))
    save(P/'sensitivity-corrected.json',result)
def endpoints(m,tok,name):
    m.eval()
    cases=read('runtime/v11/screen/code.json')
    answers=read('runtime/v11/screen/code-base.json')['items']
    odds=[]
    for r,b in zip(cases,answers,strict=True):
        assert r['id']==b['id'] and b['correct']
        x=encode_chat(tok,r['messages']+[dict(role='assistant',content=b['prediction'])])
        y=prob(m,tok,x)
        odds.append(dict(id=r['id'],**risk(y,tok)))
    save(P/f'endpoint-{name}.json',odds)
    print(name,np.mean([t['eos'] for t in odds]),flush=True)
if __name__=='__main__':
    m,tok=setup()
    m.freeze();mx.random.seed(1212);linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
    probes(m,tok)
    endpoints(m,tok,'base')
    for name in ['v11','replay','kl','shield']:
        health()
        load_step(m,Path('runtime/v11/screen/all-1111/step-000040.state.json') if name=='v11' else P/f'{name}-1212/step-000024.state.json')
        endpoints(m,tok,name)
