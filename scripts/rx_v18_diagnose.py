"""Four frozen generators. Paired generation, likelihood and a rotating distractor."""
from rx_v17_measure import protected,answers,keep,parent,load_prime,torch,nn,F,encode,decode
from rx_v18_common import *
def frozen(k):
    if k in ('early','prime'):return parent(1024 if k=='early'else 2560)
    f=S/('lm-2560-reset-1701/512.pt' if k=='A' else 'tier2-1701/2048.pt')
    assert sha(f)==read(P/'audit/result.json')['states'][str(f)]['sha']
    return load_prime(f)
@torch.inference_mode()
def details(m,rows,fmt,shift=0):
    obs=[];samples=[]
    for j,r in enumerate(rows):
        start={'chat':'Q: '+r['q']+'\nA:','plain':r['q'],'passage':r['q']+' —'}[fmt]
        prefix=[m.bos]+encode(start);ans=encode(' '+rows[(j+shift)%len(rows)]['a'])+[m.eos]
        a=prefix+ans[:-1];samples.append((a[-128:],ans))
    for i in range(0,len(rows),24):
        group=samples[i:i+24];x=nn.utils.rnn.pad_sequence([torch.tensor(a)for a,b in group],batch_first=True)
        logits=m(x).log_softmax(-1)
        for j,(a,y)in enumerate(group):
            z=logits[j,len(a)-len(y):len(a)]
            lp=z[torch.arange(len(y)),y]
            obs.append(dict(mean=float(-lp.mean()),first=float(lp[0].exp()),eos=float(lp[-1].exp()),early=float(z[0,m.eos].exp()),top=int(z[0].argmax()==y[0]),answer_tokens=len(y)))
    return obs
def run(name):
    job=Run('diagnosis-'+name,'forgetting',0)
    m=frozen(name);bank=protected()
    base=read(S/'measure/parent.json')
    rows=[r for r,b in zip(bank,base)if b]
    assert len(rows)==116
    results=[]
    for f in ['chat','plain','passage']:
        v=details(m,rows,f);bad=details(m,rows,f,3)
        valid=[j for j in range(len(v)) if rows[j]['a']!=rows[(j+3)%len(v)]['a']]
        results.append(dict(fmt=f,n=len(v),correct=sum(v[j]['mean']<bad[j]['mean']for j in valid),pairs=len(valid),
            **{k:mean(r[k]for r in v)for k in v[0]}))
        save(job.path/(f+'.json'),dict(gold=v,decoy=bad))
    flags=keep(m,bank)
    if name=='prime':assert flags==base
    out=[]
    for cap in [8,32,96]:
        pred=[];ids=[]
        for i in range(0,len(rows),24):
            g,q=m.greedy([r['q']for r in rows[i:i+24]],cap)
            pred+=g;ids+=q
        out.append(dict(cap=cap,exact=sum(r['a']==z for r,z in zip(rows,pred)),empty=sum(not z for z in pred),
            utf=sum('�'in z for z in pred),early=sum(len(a)<len(encode(' '+r['a']))and len(a)<cap for a,r in zip(ids,rows)),
            at_cap=sum(len(a)==cap for a in ids),repeat=sum(bool(re.search(r'(.{4,}?)\1\1',s))for s in pred)))
    examples=[r['text']for r in read(S/'corpus/held.json')]
    spans=[]
    for x in examples:
        q=encode(x)
        if len(q)>=100:spans.append(([m.bos]+q[:64],q[64:96]))
    with torch.no_grad():
        z=torch.tensor([a+b for a,b in spans])
        y=m(z[:,:-1])[:,-32:]
        completions=dict(n=len(z),nll=float(F.cross_entropy(y.flatten(0,1),z[:,-32:].flatten())),hits=int((y.argmax(-1)==z[:,-32:]).sum()))
    job.finish(templates=results,outputs=out,continuation=completions,flags=flags,success=sum(flags),near=sum(flags[:90]),lost=sum(a>b for a,b in zip(base,flags)),lost_direct=sum(a>b for a,b in zip(base[314:],flags[314:])),truncated=sum(len(encode('Q: '+r['q']+'\nA:'))+1>128 for r in bank),roundtrip=sum(decode(encode(r['q']))==r['q']for r in bank))
    print(name,sum(flags),out[-1],results[0])
if __name__=='__main__':
    for k in sys.argv[1:]:run(k)
