"""Out-of-sample perturbations of binding only. Never fitted to pilot or protected labels."""
from rx_v17_sentence import *
from rx_v17_adapt import examples17,learn,answers,trial
from rx_v17_perf import depth
@torch.inference_mode()
def stress(s):
    job=Run(f'stress-{s}','binding and transfer',s)
    m=parent(2560);a=Speak(m)
    p=P/f'say-{s}/say.pt';w=torch.load(p,map_location='cpu',weights_only=True)
    assert sha(D/'2560.pt')==w['parent']
    a.load_state_dict(w['model'])
    rows=[];g=random.Random(s);bank=make(s+81519,360,'compound')
    for kind in ['old','novel','similar','renamed-op']:
        replace={'old':{},'novel':dict(Aya='Salma',Bob='Hector',نور='نادر',زيد='شمس'),
           'similar':dict(Aya='JohnA',Bob='JohnB',نور='سليم',زيد='سليمة'),
           'renamed-op':{'gained':'won','spent':'paid','ربح':'كسب','صرف':'دفع','أخذ':'حصل','نطى':'أعطى'}}[kind]
        raw=[];masks=[];seq=[]
        for q,t,l in bank:
            words=[replace.get(w,w) for w in q.split()]
            for j in range(0,12,3):
                if g.random()<.5:words[j:j+2]=words[j:j+2][::-1]
            raw.append((' '.join(words),t,l))
            masks.append([[float(words[j+a]==words[-1])for a in (0,1)] for j in range(0,12,3)])
            seq.append(torch.tensor([m.bos]+encode(' '+sentence(t,l))+[m.eos]))
        h,x,y,b,_=prepare(m,raw)
        c=nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=-100)
        u,v,q=x.chunk(3,-1);ab=torch.stack([u,v],2)
        for mode in ['soft','sharp','exact','permuted']:
            t=clock();sim=F.cosine_similarity(ab,q[:,:,None,:],dim=-1)
            binding=(sim*a.gate[0]+a.gate[1]).sigmoid()
            if mode=='sharp':binding=torch.exp(-100*(1-sim).clamp_min(0))
            if mode in ('exact','permuted'):binding=torch.tensor(masks)
            if mode=='permuted':binding=binding.roll(1,0)
            sign=a.sign(ab.flip(2)*20).squeeze(-1).tanh()
            z=(binding*sign*y[:,:,None]).sum((1,2))
            state=(-2*(2*z[:,None]-torch.arange(40)).square()).softmax(1)
            latent=a.embed(torch.cat([h*.15,state*10],1)).tanh()
            token=c[:,:1];state=None;out=[]
            for _ in range(c.size(1)-1):
                logits,state=a.output(latent,token,state)
                token=logits.argmax(2);out.append(token)
            right=c[:,1:]
            flags=((torch.cat(out,1)==right)|(right==-100)).all(1)
            rows.append(dict(shift=kind,arm=mode,n=len(bank),hits=int(flags.sum()),scalar=int(((z-b).abs()<.25).sum()),seconds=clock()-t))
    job.finish(rows=rows,parent=sha(p))
def diagnose():
    job=Run('cycle','limited self learning',2719)
    m=parent(2560);weak={}
    for goal in ['high','even']:
        rows=examples17(goal,range(8810,8870))
        weak[goal]=sum(t!=r['a'] for r,t in zip(rows,answers(m,rows,4)))
    pick=max(weak,key=weak.get)
    save(job.path/'proposal.json',dict(errors=weak,n=60,choice=pick,parent=sha(D/'2560.pt')))
    candidate=job.path/'candidate'
    record=learn(candidate,pick,2719)
    assert sha(D/'2560.pt')==read(job.path/'proposal.json')['parent']
    checks=[]
    if record['available']:
        for n in [10019,10099,32120,123456,0,104]:
            checks.append(trial(candidate,record['hash'],n)['agree'])
    job.finish(errors=weak,choice=pick,checks=checks,after=record['after'],stable=record['stable'],approved=False)
def depth_test():
    job=Run('exit','adaptive retention',1701)
    m=parent(2560);bank=read(V/'corpus/valid.json');rows=[]
    for j in range(5):
        for arm in (['0.85','two']if j%2 else ['two','0.85']):
            t=clock();out=[depth(m,r['q'],arm)[0]for r in bank]
            flags=[int(a==r['a'])for a,r in zip(out,bank)]
            if not rows:base=flags
            rows.append(dict(arm=arm,rep=j,seconds=clock()-t,hits=sum(flags),lost=sum(x>y for x,y in zip(base,flags)),flags=flags))
    job.finish(rows=rows)
if __name__=='__main__':
    for s in seeds:stress(s)
    diagnose();depth_test()
