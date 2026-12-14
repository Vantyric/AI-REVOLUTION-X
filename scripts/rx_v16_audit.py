"""Independent audit. Recreate one optimization step. No checkpoint selection."""
from rx_v16_prime import *
from rx_v16_probes import judge
from rx_v16_live import LocalPrime
def audit():
    job=Run('audit','replay',1601)
    live=LocalPrime()
    v=live.spec
    p=P/v['name']
    torch.manual_seed(1601)
    m=load_prime(p/'32.pt')
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.02,betas=(.9,.98))
    state=torch.load(p/'32.pt',map_location='cpu',weights_only=True)
    opt.load_state_dict(state['opt']);torch.set_rng_state(state['rng'])
    gen=stream(m,1601)
    for _ in range(32*16):next(gen)
    m.train();x=torch.tensor([next(gen)for _ in range(16)])
    loss=F.cross_entropy(m(x[:,:-1]).flatten(0,1),x[:,1:].flatten())
    loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    for g in opt.param_groups:g['lr']=.0025
    opt.step()
    row=records(p/'train.jsonl')[32]
    assert float(loss.detach())==row['nll'] and float(gn)==row['norm']
    r=read(P/'bank.json')
    bank=[a for a in r if a['split']!='calibrate']
    number=read(C/'number.json')
    valid=read(C/'valid.json')
    scores=[]
    for f in [p/'0.pt',p/'1024.pt',p/'2560.pt']+sorted(P.glob('sft-*/last.pt')):
        model=load_prime(f)
        for k,items in [('bank',bank),('number',number)]:
            pred=sum([model.greedy([r['q'] for r in items[j:j+24]],48 if k=='bank' else 20)[0]for j in range(0,len(items),24)],[])
            flags=[judge(r,t) if k=='bank' else int(t==r['a'])for r,t in zip(items,pred,strict=True)]
            groups={key:[sum(v for r,v in zip(items,flags)if r['family']==key),sum(r['family']==key for r in items)]for key in sorted(set(r['family']for r in items))}
            scores.append(dict(model=f.parent.name,step=f.stem,set=k,hits=sum(flags),n=len(pred),by=groups,flags=flags))
    view=[]
    for k,items in [('near',valid),('bank',bank)]:
        flags=[];cover=0;first=[];speed=[]
        for r in items:
            if not live.supports(r['q']):
                flags.append(0);continue
            t=clock();events=[];meta=live.stream(r['q'],[],events.append,t)
            text=''.join(x['delta']for x in events).strip()
            first.append(meta['ttft']);speed.append(meta['tps']);cover+=int(not meta['abstained'])
            flags.append(judge(r,text)if k=='bank'else int(text==r['a']))
        view.append(dict(split=k,n=len(items),hits=sum(flags),answered=cover,ttft=first,tps=speed))
    job.finish(reproduced=row,scores=scores,live=view)
if __name__=='__main__':audit()
