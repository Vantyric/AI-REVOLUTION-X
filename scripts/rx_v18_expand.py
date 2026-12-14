"""Equal-target language interventions. Each arm stops at its first protection checkpoint."""
from rx_v18_diagnose import *
from rx_v16_prime import Prime
from rx_v17_shield import Rank
from functools import lru_cache
def pil():return read(P/'data/pilot.json')
def norm(s):return ' '.join(s.translate(str.maketrans('٠١٢٣٤٥٦٧٨٩','0123456789')).strip(' .؟!').casefold().split())
def mark(rows,outputs):
    assert len(rows)==len(outputs)
    ids=[i for i,r in enumerate(rows)if r['a']]
    flags=[int(norm(outputs[i])==norm(rows[i]['a']))for i in ids]
    return dict(hits=sum(flags),flags=flags,n=len(ids),answered=sum(bool(norm(outputs[i]))for i in ids),bad_utf=sum('�'in s for s in outputs),
        unique=len(set(outputs)),open_lengths=[len(z)for z,r in zip(outputs,rows)if not r['a']])
@lru_cache(None)
def pools():
    def pack(data):
        codes=[]
        for s in data:codes.extend([769]+encode(s)+[768])
        return torch.tensor([codes[j:j+129]for j in range(0,len(codes)-128,128)])
    def qa(rows):
        return ['Q: '+r['q']+'\nA: '+r['a'] if r['q']else r['a'] for r in rows]
    return [pack(qa(read(V/'corpus/train.json'))),pack(qa(read(P/'data/train.json'))),
            pack([r['text']for r in read(S/'corpus/train.json')])]
class Aug(Prime):
    def states(self,x,rounds=None):
        h=super().states(x,rounds)
        if self.arm=='D':
            with torch.no_grad():side=self.prose.states(x)
            return h+self.path(side)
        if self.arm=='C':return h+self.path(h)
        return h+self.path(self.final(h))
def model(arm):
    m=frozen('prime')
    if arm=='E':m=Prime('prime',176,3)
    if arm in ('B','C','D','rank'):
        m.requires_grad_(False)
        if arm=='rank':
            for block in m.blocks:block.out=Rank(block.out)
        else:
            m.__class__=Aug;m.arm=arm
            if arm=='D':m.prose=frozen('B').requires_grad_(False)
            m.path=nn.Sequential(nn.Linear(176,24,bias=False),nn.GELU(),nn.Linear(24,176,bias=False))
            nn.init.zeros_(m.path[-1].weight)
    return m
def getmix(seed,replay):
    g=random.Random(seed)
    a=round(512*replay/100);b=round((512-a)*.7)
    seq=[0]*a+[1]*b+[2]*(512-a-b);g.shuffle(seq)
    z=[(k,g.randrange(len(pools()[k])))for k in seq]
    return z,torch.stack([pools()[k][i]for k,i in z])
def assess(job,m):
    m.eval();flags=keep(m);before=read(S/'measure/parent.json')
    lost=[i for i,(a,b)in enumerate(zip(before,flags))if a>b]
    t=clock();z=answers(m,pil(),32)
    save(job.path/'answers.json',z)
    return dict(keep=flags,lost=lost,old=sum(flags),direct_lost=sum(i>=314 for i in lost),pilot=mark(pil(),z),infer=clock()-t,stopped=bool(lost),approved=False)
def run(spec):
    k,s,p=spec.split(':');s=int(s);p=int(p)
    job=Run(f'grow-{k}-{s}-{p}','protected expansion',s,arm=k,replay=p)
    torch.manual_seed(s)
    m=model(k);w=[v for v in m.parameters()if v.requires_grad]
    budget=sum(v.numel()for v in w);lr=.001 if k=='E' else .002 if k in ('B','C','D','rank')else .00014
    cfg=dict(params=sum(v.numel() for v in m.parameters()),trainable=budget,lr=lr)
    extras=0;t=clock();steps=0;seen=0;bytes_seen=0
    if k=='F':
        other=frozen('B');assert m.config==other.config
        with torch.no_grad():
            for key,v in m.state_dict().items():
                u=other.state_dict()[key];assert v.shape==u.shape and v.dtype==u.dtype
                v.lerp_(u,.03)
        cfg.update(lr=0,trainable=0);state={}
    elif k=='control':
        cfg.update(lr=0,trainable=0);state={}
    else:
        z,data=getmix(s,p)
        save(job.path/'order.json',z)
        bytes_seen=sum(len(decode([j for j in row[1:] if j<768]).encode())for row in data.tolist())
        cfg['source_targets']={int(a):b*128 for a,b in collections.Counter(k0 for k0,i in z).items()}
        opt=torch.optim.AdamW(w,lr=lr,weight_decay=.01)
        if k in ('functional','projection'):old=frozen('prime').requires_grad_(False)
        m.train();t=clock()
        for step,v in enumerate(data.split(16),1):
            x,y=v[:,:-1],v[:,1:]
            opt.zero_grad();logits=m(x);main=F.cross_entropy(logits.flatten(0,1),y.flatten())
            loss=main
            if k in ('functional','projection'):
                j=[i for i,(a,b)in enumerate(z[(step-1)*16:step*16])if a==0]
                if j:
                    extras+=len(j)*128
                    with torch.no_grad():q=old(x[j]).softmax(-1)
                    reg=F.kl_div(logits[j].log_softmax(-1),q,reduction='none').sum(-1).mean()
                    if k=='functional':loss=main+3*reg
                    else:tg=torch.autograd.grad(reg,w,retain_graph=True)
            loss.backward()
            if k=='projection' and j:
                dot=sum((v.grad*a).sum()for v,a in zip(w,tg))
                scale=dot.clamp(max=0)/(1e-9+sum(a.square().sum()for a in tg))
                for v,a in zip(w,tg):v.grad.sub_(scale*a)
            gn=nn.utils.clip_grad_norm_(w,1.,error_if_nonfinite=True);opt.step()
            steps=step;seen+=y.numel()
            log(job.path/'train.jsonl',dict(step=step,nll=main.item(),total=loss.item(),norm=gn.item(),targets=seen))
        state=opt.state_dict()
    elapsed=clock()-t
    if k!='control':
        torch.save(dict(weights=m.state_dict(),opt=state,arm=k,rng=torch.get_rng_state(),seed=s,step=steps,tokenizer=sha(V/'corpus/tok.json')),job.path/'last.pt')
    m.eval()
    with torch.no_grad():
        v=pools()[1][:8];score=F.cross_entropy(m(v[:,:-1]).flatten(0,1),v[:,1:].flatten()).item()
    out=assess(job,m)
    job.finish(**cfg,**out,steps=steps,targets=seen,training_probe_nll=score,aux_targets=extras,train_s=elapsed,bytes_proxy=bytes_seen)
    print(spec,out['old'],len(out['lost']),out['pilot']['hits'],round(elapsed,3))
if __name__=='__main__':
    for spec in sys.argv[1:]:run(spec)
