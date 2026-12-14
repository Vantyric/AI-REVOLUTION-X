"""Paired logit audit and bounded assistant-only transfer. No candidate deployment."""
from rx_v13_qwen import setup,mx,linear_to_lora_layers,nn,optim,batch,assistant_loss,param,setp,norm,minus,save_checkpoint,health,encode_chat,batch_generate
from rx_v15_common import *

def prompt(q):
    return [dict(role='system',content='Respond with a single digit only.'),dict(role='user',content=q)]
def item(tok,r,explain=False):
    q,y=r[:2];out=str(y)
    msg=prompt(q)
    if explain:
        msg[0]['content']='Show the calculation then give the digit.'
        out=r[2]+' = '+str(y)
    x,j=encode_chat(tok,msg+[dict(role='assistant',content=out)])
    assert x[:j]==tok.apply_chat_template(msg,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
    assert x[-2] in tok.eos_token_ids and tok.decode(x[j:-2])==out and tok.decode(x[-1:])=='\n'
    return x[:-1],j
def logits(m,b):
    x,l=b
    return m(x[:,:-1])[mx.arange(x.shape[0]),l[:,0]-1].astype(mx.float32)
def measure(m,tok,rows):
    m.eval();items=[item(tok,r) for r in rows];s=[]
    for j in range(0,len(items),8):
        group=items[j:j+8];x=batch(group);z=logits(m,x)
        p=mx.softmax(z);mx.eval(p)
        resp=batch_generate(m,tok,[a[:b] for a,b in group],max_tokens=8,completion_batch_size=8,prefill_batch_size=8)
        for k,((a,b),t) in enumerate(zip(group,resp.texts,strict=True)):
            u=a[b];v=tok.encode(str((int(rows[j+k][1])+1)%10),add_special_tokens=False)[0]
            s.append(dict(text=t,hit=int(t.strip()==str(rows[j+k][1])),positive=float(p[k,u]),foil=float(p[k,v]),gap=float(z[k,u]-z[k,v])))
    return dict(hits=sum(v['hit'] for v in s),n=len(s),gap=mean(z['gap'] for z in s),raw=s)
def guard():
    return [('How many letters in sun?',3),('كم عدد أيام الأسبوع؟',7),('شكد عدد أضلاع المربع؟',4),('Length of the list [0,0]?',2),
      ('First decimal of pi?',1),('Binary 101 as decimal?',5),('Middle digit of 182?',8),('Last digit in 907?',7),
      ('عدد أحرف كلمة بيت؟',3),('How many moons orbit Earth naturally? Count the Moon only.',1),('The additive identity?',0),('Sides of a hexagon?',6),
      ('Roman numeral IX?',9),('كم عدد الحروف في كلمة نور؟',3),('Number of vowels in boat?',2),('كم زوجا من العيون للإنسان عادة؟',1)]
def run(m,tok,init,rows,test,baseline,arm,seed,lr):
    d=P/f'learn-{arm}-{seed}';d.mkdir()
    setp(m,init);mx.random.seed(seed)
    cfg=dict(arm=arm,git=git(),seed=seed,lr=lr,rank=8,scale=8,layers=4,batch=4,clip=2.,decay=.01,params=sum(x.size for x in init.values()),source=sha(__file__))
    save(d/'recipe.json',cfg);save(d/'examples.json',rows);save(d/'probe.json',test)
    opt=optim.AdamW(learning_rate=lr,weight_decay=.01)
    replay=[('Number of seasons conventionally?',4),('Centuries in a millennium minus one?',9),('Oceans on Earth?',5),('How many sides in a triangle?',3)]
    rb=batch([item(tok,r) for r in replay])
    p0=mx.softmax(logits(m,rb));mx.eval(p0)
    digits=mx.array([tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)])
    def loss(model,x,l,y):
        a=assistant_loss(model,x,l)[0]
        if arm in ('margin','functional'):
            z=logits(model,(x,l))[:,digits]
            ix=mx.arange(len(y))
            a=a+.3*mx.logaddexp(0.,z[ix,(y+1)%10]-z[ix,y]).mean()
        if arm=='functional':
            t=logits(model,rb)
            a=a-.5*(p0*nn.log_softmax(t,axis=-1)).sum(axis=1).mean()
        return a
    fn=nn.value_and_grad(m,loss)
    data=[item(tok,r,arm=='trace') for r in rows]
    x=batch([item(tok,r) for r in test[:8]])
    def val():
        m.eval();v,n=assistant_loss(m,*x);assert int(n)==16
        return float(v)
    start=val();visits=seq=count=step=0;hist=[]
    for stop in [8,24,48]:
        t=clock();m.train()
        while step<stop:
            j=step*4%len(data);g=data[j:j+4];y=mx.array([int(r[1]) for r in rows[j:j+4]])
            l,grad=fn(m,*batch(g),y);grad,gn=optim.clip_grad_norm(grad,2.)
            mx.eval(l,gn);assert math.isfinite(float(l+gn))
            opt.update(m,grad);mx.eval(opt.state,m.trainable_parameters())
            step+=1;seq+=sum(len(x) for x,j in g);count+=sum(len(x)-j for x,j in g)
            log(d/'steps.jsonl',dict(step=step,loss=float(l),gn=float(gn),targets=count,seq=seq))
            if step%8==0:health()
        train_s=clock()-t
        path=save_checkpoint(d,step,m,opt,cfg,seq)
        z=logits(m,x);mx.eval(z)
        setp(m,init);setp(m,mx.load(str(path)))
        err=float(mx.max(mx.abs(z-logits(m,x))));assert err==0
        obs=measure(m,tok,test);prot=measure(m,tok,guard())
        lost=[i for i,(b,r) in enumerate(zip(baseline['raw'],prot['raw'])) if b['hit'] and not r['hit']]
        rec=dict(step=step,targets=count,train_s=train_s,nll=val(),delta=norm(minus(param(m),init)),reload=err,probe=obs,guard=prot,lost=lost,**health())
        log(d/'curve.jsonl',rec);hist.append(rec)
        print(arm,step,obs['hits'],round(obs['gap'],3),prot['hits'],lost)
        if arm!='opaque' and lost:break
    save(d/'result.json',dict(**cfg,start=start,curve=hist,approved=False))
if __name__=='__main__':
    m,tok=setup();m.eval()
    tiny=list(zip('Lomix Narbev Zethur Kavul Torrak Yuppe Wanev Birzel'.split(),[7,1,4,2,9,3,8,5]))
    baseline=measure(m,tok,guard());before=measure(m,tok,tiny)
    a=batch([item(tok,r) for r in tiny+guard()[:2]])
    z=logits(m,a);mx.eval(z)
    m.freeze();mx.random.seed(1501);linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.));m.eval()
    init=param(m);mx.eval(init);after=measure(m,tok,tiny)
    assert [r['text'] for r in before['raw']]==[r['text'] for r in after['raw']]
    diff=float(mx.max(mx.abs(z-logits(m,a))))
    print('zero',diff,baseline['hits'],before['hits'])
    if sys.argv[1]=='audit':
        save(P/'audit.json',dict(before=before,after=after,guard=baseline,zero=diff,eos=list(tok.eos_token_ids),samples=a[1].tolist(),trailer_removed=1))
        run(m,tok,init,tiny,tiny,baseline,'opaque',1501,1e-4)
    else:
        tr=read(P/'teach.json');test=read(P/'transfer.json')
        save(P/('transfer-base-'+sys.argv[1]+'.json'),measure(m,tok,test))
        for arm in sys.argv[1:]:
            pool=read(P/'verified.json') if arm=='teacher' else tr
            run(m,tok,init,pool[:16] if arm=='repeat' else pool[:96],test,baseline,arm,1501,1.5e-5)
