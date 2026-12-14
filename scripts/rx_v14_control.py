"""Coverage control and matched inference endpoints. dev labels never enter optimizer."""
from rx_v14_weights import *
def coverage(train,tok):
    # Random 24 unique examples with an exact target sum, each visited four times.
    sizes=[len(a)-b for a,b in (encode(tok,r) for r in train[:96])]
    rng=random.Random(2663)
    for _ in range(10000):
        idx=rng.sample(range(96),24)
        if 4*sum(sizes[i] for i in idx)==sum(sizes) and len({train[i]['domain'] for i in idx})==8:
            return [train[i] for i in idx]*4
    raise ValueError('No exact match')
def short(m,tok,rows,path):
    m.eval()
    for i in range(0,len(rows),6):
        part=rows[i:i+6]
        xs=[tok.apply_chat_template(prompt(r,'short'),tokenize=True,add_generation_prompt=True,return_dict=False,enable_thinking=False) for r in part]
        y=batch_generate(m,tok,xs,max_tokens=96,completion_batch_size=6,prefill_batch_size=6,return_token_ids=True)
        for r,t,ids in zip(part,y.texts,y.token_ids,strict=True):
            log(path,dict(id=r['id'],family=r['family'],domain=r['domain'],text=t,n=len(ids),**judge(r,t,'short')))
        health()
    print(path,sum(v['primary'] for v in records(path)))
if __name__=='__main__':
    root=P/'control';root.mkdir();rows=read(P/'dev.json')
    m,tok=setup();m.eval();m.freeze()
    evaluate(m,tok,rows,root/'base.jsonl')
    short(m,tok,rows,root/'base-96.jsonl')
    mx.random.seed(2099);linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
    init=param(m);mx.eval(init)
    fn=nn.value_and_grad(m,lambda model,x,y:assistant_loss(model,x,y)[0])
    train=coverage(order(2099),tok)
    fit(m,tok,init,fn,read(P/'anchors2/bank.json'),read(P/'anchors2/result.json'),train,2099,'coverage',3.,3e-6)
    for name in ('c3','explain','coverage','distill'):
        d=P/f'lora-{name}-2099'
        for step in (8,24):
            state=read(d/f'step-{step:06d}.state.json');p=d/state['weights']
            assert sha(p)==state['weights_sha256']
            weights=mx.load(str(p));assert set(weights)==set(init);setp(m,weights);mx.eval(m.parameters())
            if step==8:evaluate(m,tok,rows,root/(name+'-8.jsonl'))
            else:short(m,tok,rows,root/(name+'-96.jsonl'))
    save(root/'health.json',health())
