"""Structured language transfer from surface phrases. No operator labels or internal-state targets."""
from rx_v13_words import *
LETTERS=[ids[s] for s in 'ABCDEFGH']
START={ids[s] for s in ['then','ثم','بعدها']}
END={ids[s] for s in ['what','ما','شنو']}
def parse(ds):
    x,l,y,_,_=ds
    # Clause punctuation and alphabet are public syntax. No direction or number lexicon.
    groups=[];letter=[];headers=[]
    for sentence in x.tolist():
        letter.append(LETTERS.index(next(t for t in sentence if t in LETTERS)))
        b=[i for i,t in enumerate(sentence) if t in START or t in END]
        groups.append([sentence[i:j] for i,j in zip(b,b[1:])])
        headers.append(sentence[b[-1]])
    # Each clause is a bag of its observed words, intentionally permutation invariant.
    cap=max(map(len,groups));g=torch.zeros(len(x),cap,len(VOC))
    for i,seq in enumerate(groups):
        for j,words in enumerate(seq):g[i,j,words]=1.
    return torch.tensor(letter),g,torch.tensor(headers),y
class Program(nn.Module):
    def __init__(self,kind,d):
        super().__init__();self.kind=kind
        self.form=nn.Embedding(len(VOC),2*len(VOC))
        self.code=nn.Sequential(nn.Linear(len(VOC),d),nn.SiLU(),nn.Linear(d,8 if kind=='phase' else 64))
        self.cell=nn.Sequential(nn.Linear(d+8,d),nn.SiLU(),nn.Linear(d,8)) if kind=='recurrent' else None
        self.register_buffer('pair',(torch.arange(8)[None]-torch.arange(8)[:,None])%8)
        if kind=='recurrent':self.code=nn.Sequential(nn.Linear(len(VOC),d),nn.SiLU())
    def forward(self,x,steps,header):
        a=oh(x,8);valid=steps.any(2);code=self.code(steps)
        if self.kind=='free':bank=code.reshape(len(x),steps.shape[1],8,8).softmax(-1)
        elif self.kind=='phase':bank=code.softmax(-1)[:,:,self.pair]
        for j in range(steps.shape[1]):
            if self.kind=='recurrent':next_a=self.cell(torch.cat([a,code[:,j]],1)).softmax(-1)
            else:next_a=torch.bmm(a[:,None],bank[:,j]).squeeze(1)
            a=torch.where(valid[:,j,None],next_a,a)
        return a,self.form(header).reshape(len(x),2,-1)
@torch.no_grad()
def test(m,ds):
    a,g,h,t=ds;tic=clock()
    p,tags=m(a,g,h)
    out=torch.cat([tags.argmax(2),torch.tensor(LETTERS)[p.argmax(1)][:,None]],1)
    right=(out==t[:,:3]).all(1)
    return dict(hits=int(right.sum()),value=int((out[:,2]==t[:,2]).sum()),n=len(a),seconds=clock()-tic,bits=right.int().tolist())
def run(seed,kind,d,limit,steps):
    seedall(seed);train=corpus(6144,seed,[1,2,3])
    raw=tuple(v[:limit] for v in train[:3])+(None,None)
    pack=parse(raw)
    X,Y,Z,T=pack
    m=Program(kind,d);init=flat(m)
    opt=torch.optim.AdamW(m.parameters(),lr=.012)
    plan=torch.randint(limit,(steps,64),generator=torch.Generator().manual_seed(seed+37))
    exp=Run(f'bridge-{kind}-{d}-{limit}-{seed}','ODL',seed,data=digest(*pack,plan),params=tally(m),d=d,limit=limit,steps=steps,lr=.012)
    valid=parse(corpus(384,seed+31,[2,3]))
    curve=[]
    for step,i in enumerate(plan,1):
        a,form=m(X[i],Y[i],Z[i])
        loss=F.cross_entropy(form.reshape(-1,len(VOC)),T[i,:2].flatten())-a[torch.arange(len(i)),T[i,2]-LETTERS[0]].clamp_min(1e-12).log().mean()
        opt.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
        log(exp.path/'events.jsonl',dict(step=step,loss=loss.item(),grad=float(gn)))
        if step in [100,300,600,steps]:
            limits();curve.append([step,test(m,valid)['hits']])
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),step=step,plan=plan),exp.path/f'{step}.pt')
    tests={}
    for name,n,shift,depth,plus in [('new_order',768,True,[1,2,3],34),('long',768,False,[5,6],35),('deep',384,True,[32],37)]:
        ds=corpus(n,seed+plus,depth,shift)
        t=clock();prepared=parse(ds);pre=clock()-t
        tests[name]=dict(**test(m,prepared),parse_s=pre)
    save(exp.path/'scores.json',tests)
    e=exp.finish(curve=curve,delta=float((flat(m)-init).norm()),scores={k:{a:b for a,b in v.items() if a!='bits'} for k,v in tests.items()})
    print(exp.path.name,tally(m),[v['hits'] for v in tests.values()],round(e['seconds'],2),flush=True)
if __name__=='__main__':
    for s in seeds:
        for k,d in [('recurrent',48),('free',64),('phase',16)]:
            for n in [512,6144]:run(s,k,d,n,900)
