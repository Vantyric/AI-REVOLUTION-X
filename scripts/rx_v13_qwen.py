"""Isolated MLX learning curves. Checkpoint progression depends only on the training monitor."""
from rx_v13_common import *
from rx_v12_infer import setup,health,mx,linear_to_lora_layers,batch_generate
from rx_v09_train import save_checkpoint,optim,nn,assistant_loss,encode_chat
from rx_v12_train import param,setp,minus,norm
from rx_v12_data import messages,judge,expr
def prompt(r):
    add=' Output just the expression.' if r['domain']=='code' else ' Write one integer only. No explanation.'
    return messages(dict(r,prompt=r['prompt']+add))
def batch(data):
    length=max(len(x) for x,y in data)
    return mx.array([x+[0]*(length-len(x)) for x,y in data]),mx.array([[o,len(x)] for x,o in data])
def grade(m,tok,rows,path):
    m.eval();results=[]
    tic=clock();gen=0.;verification=0.
    for i in range(0,len(rows),4):
        group=rows[i:i+4]
        x=[tok.apply_chat_template(prompt(r),tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False) for r in group]
        t=clock();y=batch_generate(m,tok,x,max_tokens=48,completion_batch_size=4,prefill_batch_size=4,return_token_ids=True)
        gen+=clock()-t
        for r,text,ids in zip(group,y.texts,y.token_ids,strict=True):
            t=clock();s=judge(r,text);verification+=clock()-t
            item=dict(id=r['id'],domain=r['domain'],family=r['family'],text=text,n=len(ids),**s)
            log(path,item);results.append(item)
        if i%32==0:health()
    metrics=dict(correct=sum(t['primary'] for t in results),semantic=sum(t['semantic'] for t in results),
        domains={d:sum(t['primary'] for t in results if t['domain']==d) for d in sorted(set(t['domain'] for t in results))},
        tokens=sum(t['n'] for t in results),bad=sum(not t['format'] for t in results),n=len(rows),generate_s=gen,judge_s=verification,elapsed=clock()-tic)
    print(path.name,metrics['correct'],metrics['n'],metrics['bad'],flush=True)
    return metrics
def verdict(a,b):
    losses=[d for d,x in a['domains'].items() if b['domains'][d]<x]
    if b['bad']>a['bad']:losses.append('malformed')
    return losses
def data(tok,rows,arm):
    ans=[]
    for r in rows:
        text=r['answer'];x=prompt(r)
        if arm!='brief' and r['equation']:
            assert str(expr(r['equation'],0))==r['answer']
            x=messages(r,'short')
            text=r['equation']+' = '+text+'\nRESULT: '+text
        ans.append(encode_chat(tok,x+[{'role':'assistant','content':text}]))
    return ans
def run(m,tok,init,arm,seed,base):
    folder=P/f'q-{arm}-{seed}';folder.mkdir()
    setp(m,init);mx.random.seed(seed)
    rows=read(P/'train.json')
    buckets=collections.defaultdict(list)
    for row in rows:buckets[row['domain']].append(row)
    rng=random.Random(seed)
    for b in buckets.values():rng.shuffle(b)
    rows=[a for block in zip(*buckets.values()) for a in block]
    examples=data(tok,rows,arm)
    monitoring=read(P/'monitor.json')
    val=batch(data(tok,monitoring[:8],arm))
    def nll():
        m.eval();loss=float(assistant_loss(m,*val)[0]);m.train()
        return loss
    val0=nll()
    cfg=dict(git=git(),source=sha(__file__),seed=seed,arm=arm,revision=read('configs/v10/foundation-mlx.json')['revision'],rank=8,scale=8,layers=4,params=sum(x.size for x in init.values()),
             train=sha(P/'train.json'),monitor=sha(P/'monitor.json'),val0=val0,lr=3e-6,clip=1.,batch=6)
    save(folder/'recipe.json',cfg)
    opt=optim.AdamW(learning_rate=cfg['lr'],weight_decay=.01)
    fn=nn.value_and_grad(m,lambda model,x,y:assistant_loss(model,x,y)[0])
    index=count=steps=seq=0;curves=[];bad=0
    for target in [250,2000,6000,12000]:
        tic=clock();m.train()
        while count<target and index+6<=len(examples):
            group=examples[index:index+6]
            loss,g=fn(m,*batch(group));clipped,gn=optim.clip_grad_norm(g,cfg['clip'])
            mx.eval(loss,gn)
            if not math.isfinite(float(loss+gn)):raise RuntimeError('nonfinite')
            opt.update(m,clipped);mx.eval(m.trainable_parameters(),opt.state)
            count+=sum(len(x)-o for x,o in group);seq+=sum(len(x) for x,o in group)
            steps+=1
            log(folder/'steps.jsonl',dict(step=steps,ids=[r['id'] for r in rows[index:index+6]],tokens=count,seq=seq,loss=float(loss),norm=float(gn)))
            index+=6
            if steps%8==0:health()
            if steps%64==0 and count<target:save_checkpoint(folder,steps,m,opt,cfg,seq)
        value=nll();bad=bad+1 if value>val0+.5 else 0
        save_checkpoint(folder,steps,m,opt,cfg,seq)
        rec=dict(target=target,tokens=count,seq=seq,steps=steps,unique=index,nll=value,train_s=clock()-tic,delta=norm(minus(param(m),init)),**health())
        rec['monitor']=grade(m,tok,monitoring,folder/f'monitor-{target}.jsonl')
        losses=verdict(base,rec['monitor'])
        old=records(P/'q-base/monitor.jsonl');now=records(folder/f'monitor-{target}.jsonl')
        losses.extend(x['id'] for x,y in zip(old,now) if x['domain']=='direct' and x['primary'] and not y['primary'])
        if bad>=2:losses.append('nll')
        if count<target:losses.append('bank-exhausted')
        rec['stop']=losses
        curves.append(rec);log(folder/'curve.jsonl',rec)
        print(arm,steps,count,round(value,3),losses,flush=True)
        if losses:break
    dev=grade(m,tok,read(P/'dev.json'),folder/'dev.jsonl')
    save(folder/'result.json',dict(**cfg,name=folder.name,track='weights',curves=curves,dev=dev,decision='unapproved',**health()))
if __name__=='__main__':
    m,tok=setup()
    root=P/'q-base'
    if not root.exists():
        root.mkdir()
        metrics={split:grade(m,tok,read(P/(split+'.json')),root/(split+'.jsonl')) for split in ['monitor','dev']}
        save(root/'result.json',dict(name='q-base',track='weights',git=git(),**metrics,**health()))
    m.freeze();mx.random.seed(1313)
    linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
    init=param(m);mx.eval(init)
    for arm in sys.argv[1:]:
        run(m,tok,init,arm,1313,read(root/'result.json')['monitor'])
