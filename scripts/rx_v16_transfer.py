"""Prospective post-training audit. No access to chat bank. Never selects live weights."""
from rx_v16_prime import *
from rx_v16_live import PIN
from string import ascii_uppercase

def synthetic(split):
    rng=random.Random({'fit':300,'new':310,'shift':320}[split])
    frames=[
     [['Take the final letter of {}','أرجع آخر حرف من {}','انطيني آخر حرف من {}'],
      ['What ends {}?','بأي حرف ينتهي {}؟','{} شنو آخر حرف بيه؟']],
     [['First {} then {}. Give the second code.','الرمز الأول {} ثم {}. أعد الرمز الثاني.','أول رمز {} وبعدين {}. أريد الثاني.'],
      ['Code updated from {} to {}. Which is active?','تغير الرمز من {} إلى {}. أيهما يعمل؟','بدلنا {} برمز {}. شنو الرمز هسه؟']],
     [['Is {} even? Return 1 or 0.','هل {} زوجي؟ أجب 1 أو 0.','{} زوجي؟ جاوب 1 لو 0.'],
      ['Return one for even and zero for odd. {}','أعط 1 للزوجي و0 للفردي. {}','للزوجي 1 وللفردي 0. {}']],
     [['Compute Python {} // {}','احسب في بايثون {} // {}','شكد ببايثون {} // {}'],
      ['Evaluate {} // {} in Python','قيّم {} // {} ببايثون','بايثون شنو تطلع {} // {}']]]
    seen=set()
    for k,f in enumerate(frames):
        for lang in range(3):
            n=0
            while n<(180 if split=='fit' else 30):
                digits=3 if split=='fit' else 4 if split=='new' else 5
                a=rng.randrange(10**(digits-1),10**digits);b=rng.randrange(2,10)
                one,two=rng.sample(ascii_uppercase,2)
                inp=[''.join(rng.choices(ascii_uppercase,k=digits))+one,(one+str(a),two+str(a+1)),a,(a,b)][k]
                q=f[int(split=='shift')][lang].format(*(inp if isinstance(inp,tuple) else (inp,)))
                if q in seen:continue
                seen.add(q);n+=1
                yield dict(q=q,a=str([one,two+str(a+1),int(a%2==0),a//b][k]),family=['end','update','parity','python'][k],lang=['en','ar','iq'][lang])

def run(seed,mix,steps):
    job=Run(f'sft-{mix}-{seed}','masked',seed,mix=mix,steps=steps)
    torch.manual_seed(seed);rng=random.Random(seed)
    assert sha(P/'candidate.json')==PIN
    v=read(P/'candidate.json');assert sha(v['path'])==v['hash']
    m=load_prime(v['path']);opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01)
    split={k:list(synthetic(k)) for k in ['fit','new','shift']}
    split['retention']=read(C/'valid.json')
    questions=[r['q'] for val in split.values()for r in val]
    assert len(set(questions))==len(questions)
    save(job.path/'split.json',split)
    def prepare(r):
        start=m.prefix(r['q'])
        tail=encode(' '+r['a'])+[m.eos]
        return torch.tensor((start+tail)[:-1]),torch.tensor([-100]*(len(start)-1)+tail)
    old=[prepare(r) for r in read(C/'train.json') if r['q'] and r['family'].startswith(('science-','place','story','greeting'))]
    new=[prepare(r) for r in split['fit']]
    def evaluate(step):
        m.eval()
        rows={}
        for name,items in split.items():
            if name=='fit':items=items[::9]
            pred=sum([m.greedy([r['q'] for r in items[j:j+32]],48 if name=='retention' else 12)[0]for j in range(0,len(items),32)],[])
            flags=[int(r['a']==p)for r,p in zip(items,pred,strict=True)]
            rows[name]=dict(hits=sum(flags),n=len(pred),by={k:sum(ok for r,ok in zip(items,flags)if r['family']==k)for k in sorted(set(i['family']for i in items))})
            save(job.path/f'{name}-{step}.json',dict(flags=flags,pred=pred))
        print(seed,mix,step,rows['new'],rows['shift']['hits'],rows['retention']['hits'],flush=True)
        return rows
    baseline=evaluate(0)
    trained=0;seen=0
    for i in range(1,steps+1):
        m.train()
        replay=8 if mix=='replay' else 0
        samples=rng.choices(new,k=24-replay)+rng.choices(old,k=replay)
        x,y=zip(*samples)
        X=nn.utils.rnn.pad_sequence(x,batch_first=True)
        Y=nn.utils.rnn.pad_sequence(y,batch_first=True,padding_value=-100)
        trained+=int((Y!=-100).sum());seen+=sum(len(z)for z in x)
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(X).flatten(0,1),Y.flatten())
        loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        log(job.path/'train.jsonl',dict(step=i,loss=float(loss.detach()),targets=trained,input_tokens=seen))
        if i%100==0:limits()
    p=job.path/'last.pt'
    torch.save(dict(weights=m.state_dict(),config=m.config,tokenizer=sha(C/'tok.json'),opt=opt.state_dict(),rng=torch.get_rng_state(),sampler=rng.getstate(),step=steps,seed=seed),p)
    final=evaluate(steps)
    job.finish(params=v['params'],targets=trained,input_tokens=seen,baseline=baseline,final=final,parent=v['hash'],weights=sha(p),approved=False)
if __name__=='__main__':
    for seed in [1601,1607]:
        for mode in ['replay','alone']:run(seed,mode,500)
