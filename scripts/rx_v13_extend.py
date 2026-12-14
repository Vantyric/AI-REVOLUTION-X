"""A predeclared continuation when equal-family brief rows exhaust before 12000.
The development outcome is not an input to the decision.
"""
from rx_v13_bank import bank,unique
from rx_v13_common import *
def prepare():
    used={r['prompt'] for name in ['dev','monitor','cal','train','mine','review'] for r in read(P/f'{name}.json')}
    new=unique(bank('extra',192,1397,0),used)
    groups=collections.defaultdict(list)
    for r in new:groups[r['domain']].append(r)
    rows=[a for chunk in zip(*groups.values()) for a in chunk]
    print('new balanced rows',len(rows));save(P/'extra.json',rows)
def finish():
    from rx_v13_qwen import setup,mx,linear_to_lora_layers,nn,optim,batch,assistant_loss,data,grade,health,norm,minus,param,setp,save_checkpoint,verdict
    from rx_v09_train import tree_unflatten
    root=P/'q-brief-1313'
    last=records(root/'curve.jsonl')[-1]
    if last['stop']!=['bank-exhausted'] or last['tokens']>=12000:
        print('No eligible continuation',last['stop']);return
    assert sha(P/'train.json')==read(root/'recipe.json')['train']
    out=P/'extension';out.mkdir()
    m,tok=setup();m.freeze();mx.random.seed(1313)
    linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
    init=param(m);mx.eval(init)
    step=last['steps'];count=last['tokens'];seq=last['seq']
    checkpoint=root/f'step-{step:06}.state.json';state=read(checkpoint)
    cfg=dict(state['config'],extra=sha(P/'extra.json'),start=step,parent_hash=sha(checkpoint),extension_git=git())
    for key in ['weights','optimizer','random']:assert sha(root/state[key])==state[key+'_sha256']
    setp(m,mx.load(str(root/state['weights'])))
    opt=optim.AdamW(learning_rate=cfg['lr'],weight_decay=.01)
    opt.state=tree_unflatten(list(mx.load(str(root/state['optimizer'])).items()))
    mx.random.state=[mx.load(str(root/state['random']))['state']]
    rows=read(P/'extra.json');training=data(tok,rows,'brief')
    monitor=read(P/'monitor.json')
    valid=batch(data(tok,monitor[:8],'brief'))
    nll=lambda:float(assistant_loss(m,*valid)[0])
    assert abs(nll()-last['nll'])<1e-5
    fn=nn.value_and_grad(m,lambda model,x,y:assistant_loss(model,x,y)[0])
    m.train();tic=clock()
    for i in range(0,len(rows)-5,6):
        items=training[i:i+6]
        loss,g=fn(m,*batch(items));cl,gn=optim.clip_grad_norm(g,1.)
        mx.eval(loss,gn);assert math.isfinite(float(loss+gn))
        opt.update(m,cl);mx.eval(m.trainable_parameters(),opt.state)
        count+=sum(len(x)-o for x,o in items);seq+=sum(len(x) for x,o in items);step+=1
        log(out/'steps.jsonl',dict(step=step,tokens=count,seq=seq,ids=[r['id'] for r in rows[i:i+6]],loss=float(loss),norm=float(gn)))
        if step%8==0:health()
        if count>=12000:break
        if step%64==0:save_checkpoint(out,step,m,opt,cfg,seq)
    save_checkpoint(out,step,m,opt,cfg,seq)
    rec=dict(target=12000,tokens=count,steps=step,seq=seq,nll=nll(),train_s=clock()-tic,delta=norm(minus(param(m),init)),**health())
    rec['monitor']=grade(m,tok,monitor,out/'monitor-12000.jsonl')
    rec['stop']=verdict(read(P/'q-base/result.json')['monitor'],rec['monitor'])
    rec['stop']+=[u['id'] for u,v in zip(records(P/'q-base/monitor.jsonl'),records(out/'monitor-12000.jsonl')) if u['domain']=='direct' and u['primary'] and not v['primary']]
    save(out/'result.json',dict(**cfg,name='extension',track='weights',curves=[rec],dev=grade(m,tok,read(P/'dev.json'),out/'dev.jsonl'),decision='unapproved',**health()))
    print('brief',step,count,rec['stop'])
if __name__=='__main__':prepare() if sys.argv[1]=='prepare' else finish()
