"""Study verified hard vs distributional supervision on the student's own features."""
from rx_v16_prime import *
def fit(seed):
    job=Run(f'student-{seed}','teachers',seed)
    a=read(P/'tutors.json')
    ref=[records(P/f'ref-{k}/choices.jsonl')for k in '49']
    assert all(u['id']==v['id']==r['id'] for r,u,v in zip(a,*ref,strict=True))
    t=clock();m=load_prime(P/'lm-prime-176-3-bpe-1601/1024.pt')
    with torch.no_grad():
        z=[]
        for r in a:
            x=torch.tensor([m.prefix(r['q'])])
            z.append(m.final(m.states(x))[0,-1].clone())
        Z=torch.stack(z)
    # New QA head on the trained causal state. Alternative: learn an independent country-to-concept mapping.
    names=sorted({r['capital'] for r in a})
    q=torch.tensor([[names.index(x) for x in re.findall(r'[0-3]=(.+?)(?= [0-3]=|$)',r['q'])]for r in a])
    expected=torch.tensor([r['a']for r in a]);T=torch.tensor([r['split']=='teach' for r in a]);test=~T
    Y=torch.tensor([names.index(r['capital'])for r in a])
    inputs=torch.eye(16)[torch.tensor([int(r['id'].split('-')[0])for r in a])]
    dist=torch.tensor([[w['p'] for w in v]for v in ref])
    valid=(dist.argmax(-1)==expected).all(0)
    assert torch.equal(q[torch.arange(len(a)),expected],Y)
    elapsed=clock()-t;stats=[]
    for arm in ('untrained','gold','hard','soft','shuffled','concept','concept-control'):
        torch.manual_seed(seed);t=clock()
        concept='concept'in arm
        x=inputs if concept else Z
        h=nn.Linear(x.size(1),16 if concept else 4);opt=torch.optim.AdamW(h.parameters(),lr=.015)
        y=dist.mean(0);hard=y.argmax(-1)
        if arm=='soft':target=(y.clamp(min=1e-10).log()/2).softmax(1)
        elif arm=='shuffled':target=hard.roll(5)
        elif arm in ('hard','concept'):target=q[torch.arange(len(q)),hard] if concept else hard
        else:target=Y if concept else expected
        use=T&valid if arm in ('hard','soft','concept')else T
        steps=0 if arm=='untrained' else 160
        for _ in range(steps):
            loss=F.cross_entropy(h(x[use]),target[use])
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            p=h(x);pred=(p.gather(1,q) if concept else p).argmax(1)
            hits=(pred==expected)
        stats.append(dict(arm=arm,train=int(hits[T].sum()),hits=int(hits[test].sum()),n=int(test.sum()),visits=int(use.sum())*steps,seconds=clock()-t))
        torch.save(dict(head=h.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state()),job.path/(arm+'.pt'))
    job.finish(rows=stats,features_s=elapsed)
    print(seed,[v['hits']for v in stats])
if __name__=='__main__':
    for s in seeds:fit(s)
