"""Restore the midpoint and replay the exact balanced control with no output mutation."""
from rx_v12_follow import *
def verify(m,tok,seed):
    root=P/f'replay-{seed}'
    cfg=read(root/'recipe.json')
    assert cfg['arm']=='replay' and cfg['steps']==24 and cfg['accumulate']==2
    assert all(sha(P/(k+'.json'))==v for k,v in cfg['data'].items())
    for step in (12,24):
        files=read(root/f'step-{step:06}.state.json')
        assert cfg==files['config']
        for name in ['weights','random','optimizer']:assert sha(root/files[name])==files[name+'_sha256']
    start=read(root/'step-000012.state.json')
    load_step(m,root/'step-000012.state.json')
    bank={r['id']:r for r in read(P/'train.json')}
    inputs=[chat(bank[k],tok) for k in cfg['plan']]
    assert [len(a)-b for a,b in inputs]==cfg['targets']
    opt=optim.AdamW(learning_rate=optim.cosine_decay(cfg['lr'],24,end=cfg['lr']*.2),weight_decay=.01)
    opt.state=tree_unflatten(list(mx.load(str(root/start['optimizer'])).items()))
    mx.random.state=[mx.load(str(root/start['random']))['state']]
    m.train()
    fn=nn.value_and_grad(m,lambda mod,j:assistant_loss(mod,*batch(inputs[j]))[0]*cfg['row_weights'][j])
    for i in range(12,24):
        (_,g),(_,h)=fn(m,2*i),fn(m,2*i+1);mx.eval(g,h)
        cl,_=optim.clip_grad_norm(tree_map(lambda a,b:(a+b)*.5,g,h),cfg['clip'])
        opt.update(m,cl);mx.eval(m.trainable_parameters(),opt.state)
        health()
    report={}
    for key,actual in [('weights',param(m)),('optimizer',dict(tree_flatten(opt.state))),('random',{'state':mx.random.state[0]})]:
        expected=mx.load(str(root/files[key]))
        assert set(actual)==set(expected)
        report[key]=dict(equal=sum(bool(mx.array_equal(v,expected[k])) for k,v in actual.items()),total=len(actual))
    print(report)
    save(P/f'resume-mlx-{seed}.json',report)
if __name__=='__main__':
    m,tok=setup();m.freeze();mx.random.seed(1212)
    linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
    verify(m,tok,1212)
