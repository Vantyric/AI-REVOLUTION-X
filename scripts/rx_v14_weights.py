"""Matched-visit MLX study. Every artifact is private. No dev selection."""
from rx_v14_bank import *
from rx_v13_qwen import setup,mx,linear_to_lora_layers,nn,optim,batch,assistant_loss,param,setp,norm,minus,save_checkpoint,health,encode_chat,batch_generate
def evaluate(m,tok,rows,path,cap=48):
    m.eval();start=clock();a=[]
    for i in range(0,len(rows),6):
        g=rows[i:i+6]
        prompts=[tok.apply_chat_template(prompt(r),tokenize=True,add_generation_prompt=True,return_dict=False,enable_thinking=False) for r in g]
        y=batch_generate(m,tok,prompts,max_tokens=cap,completion_batch_size=6,prefill_batch_size=6,return_token_ids=True)
        for r,t,ids in zip(g,y.texts,y.token_ids,strict=True):
            z=dict(id=r['id'],family=r['family'],domain=r['domain'],text=t,n=len(ids),**judge(r,t))
            a.append(z);log(path,z)
        if i%24==0:health()
    obj=dict(seconds=clock()-start,n=len(a),hits=sum(x['primary'] for x in a),bad=sum(not x['format'] for x in a),semantic=sum(x['semantic'] for x in a),
        tokens=sum(x['n'] for x in a),domains={k:sum(x['primary'] for x in a if x['domain']==k) for k in sorted({x['domain'] for x in a})})
    print(path.parent.name,path.name,obj['hits'],obj['n'],obj['bad'],flush=True)
    return obj
def encode(tok,r,chain=False):
    y=r['answer'];role='direct'
    if chain and r['equation']:
        assert str(expr(r['equation'],0))==y
        y=r['equation']+' = '+y+'\nRESULT: '+y;role='short'
    return encode_chat(tok,prompt(r,role)+[dict(role='assistant',content=y)])
def order(seed):
    groups=collections.defaultdict(list)
    for r in read(P/'train.json'):groups[r['domain']].append(r)
    g=random.Random(seed)
    for a in groups.values():g.shuffle(a)
    return [z for chunk in zip(*groups.values()) for z in chunk]
def fit(m,tok,init,fn,guard,base,train,seed,name,clip,lr,chain=False):
    d=P/('lora-'+name+'-'+str(seed));d.mkdir()
    mx.random.seed(seed);setp(m,init);opt=optim.AdamW(learning_rate=lr,weight_decay=.01)
    tr=[encode(tok,r,chain) for r in train[:96]]
    valid=[encode(tok,r) for r in read(P/'validation.json')[:8]]
    def loss():
        m.eval();val=float(assistant_loss(m,*batch(valid))[0]);m.train();return val
    cfg=dict(seed=seed,name=name,git=git(),lr=lr,clip=clip,batch=4,rank=8,layers=4,scale=8,decay=.01,dropout=0,chain=chain,
        initial_nll=loss(),params=sum(x.size for x in init.values()),revision=read('configs/v10/foundation-mlx.json')['revision'],order=[r['id'] for r in train[:96]])
    save(d/'recipe.json',cfg)
    n=seq=0;steps=[];curves=[]
    for target in [8,24]:
        start=clock();m.train()
        while len(steps)<target:
            offset=len(steps)*4;items=tr[offset:offset+4];assert len(items)==4
            l,g=fn(m,*batch(items));gr,gn=optim.clip_grad_norm(g,clip)
            mx.eval(l,gn);assert math.isfinite(float(l+gn))
            opt.update(m,gr);mx.eval(m.trainable_parameters(),opt.state)
            n+=sum(len(x)-idx for x,idx in items);seq+=sum(len(x) for x,_ in items)
            record=dict(step=len(steps)+1,n=n,seq=seq,loss=float(l),norm=float(gn),clipped=float(gn)>clip)
            log(d/'steps.jsonl',record);steps.append(record)
        train_s=clock()-start;health()
        save_checkpoint(d,target,m,opt,cfg,seq)
        val=loss()
        path=d/f'guard-{target}.jsonl'
        monitor=evaluate(m,tok,guard,path)
        stop=[a['id'] for a,b in zip(records(P/'anchors2/guard.jsonl'),records(path),strict=True) if a['primary'] and not b['primary']]
        if monitor['bad']>base['bad']:stop.append('format')
        if val>cfg['initial_nll']+.5:stop.append('nll')
        row=dict(steps=target,train_s=train_s,nll=val,targets=n,seq=seq,delta=norm(minus(param(m),init)),monitor=monitor,stop=stop,**health())
        curves.append(row);log(d/'curve.jsonl',row)
        if stop:break
    dev=evaluate(m,tok,read(P/'dev.json'),d/'dev.jsonl')
    save(d/'result.json',dict(**cfg,curve=curves,dev=dev,clipped=sum(t['clipped'] for t in steps),approved=False))
if __name__=='__main__':
    m,tok=setup();m.eval();guard=read(P/'guard.json')
    # Retain every original guard and extend the uncovered domain before fitting.
    for j,a in enumerate([5,10,15,20,25]):
        for family,p,y in [('give',f'چان عندي {a} دفاتر ونطيت 2 لصديقي. شكد بقى عندي؟',a-2),
                           ('get',f'عندي {a} دنانير، زادوا 3 دنانير. هسه شكد عندي؟',a+3),
                           ('compare',f'منو الأكبر بالعمر، عمره {a} لو عمره {a+3}؟ اكتب العمر الأكبر.',a+3)]:
            guard.append(dict(id=f'guard2-{family}-{j}',family='guard2-'+family,domain='iraqi',prompt=p,answer=str(y),equation=None))
    root=P/'anchors2'
    if not root.exists():
        root.mkdir()
        save(root/'bank.json',guard)
        base=evaluate(m,tok,guard,root/'guard.jsonl');print(base['domains'])
        save(root/'result.json',base)
    base=read(root/'result.json')
    assert len(base['domains'])==8 and min(base['domains'].values())>=1
    m.freeze();mx.random.seed(2099);linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
    init=param(m);mx.eval(init)
    fn=nn.value_and_grad(m,lambda model,x,y:assistant_loss(model,x,y)[0])
    tr=order(2099)
    if not (root/'pilot.json').exists():
        m.train();norms=[]
        for i in range(0,24,4):
            l,g=fn(m,*batch([encode(tok,r) for r in tr[i:i+4]]))
            _,gn=optim.clip_grad_norm(g,1.);norms.append(float(gn));health()
        save(root/'pilot.json',norms)
    ad=statistics.median(read(root/'pilot.json'))
    recipes={'c1':(1.,3e-6),'c3':(3.,3e-6),'median':(ad,3e-6),'low':(3.,1e-6),'explain':(3.,3e-6),'replay':(3.,3e-6),'distill':(3.,3e-6),'repeat':(3.,3e-6)}
    for name in sys.argv[1:]:
        seed=2111 if name=='repeat' else 2099
        x=order(seed)
        if name=='replay':
            for j in range(7,96,8):x[j]=x[(j//8)%7]
        if name=='distill':
            teacher=read(P/'teachers/verified.json')
            assert len(teacher)>=16
            for i in range(min(24,len(teacher))):x[4*i+3]=teacher[i]
        fit(m,tok,init,fn,guard,base,x,seed,name,*recipes[name],chain=name=='explain')
