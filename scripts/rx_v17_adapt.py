"""Isolated answer adapter for the real frozen PRIME. Never promoted. No user corpus."""
from rx_v17_measure import *
class Head(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.source=m.requires_grad_(False)
        self.proj=nn.Sequential(nn.Linear(352,48),nn.Tanh(),nn.Linear(48,176))
    @torch.no_grad()
    def hidden(self,q):
        # Numeric surface split into digits. Expose last character, not its parity.
        seq=[self.source.prefix(s)for s in q]
        x=nn.utils.rnn.pad_sequence([torch.tensor(v)for v in seq],batch_first=True)
        h=self.source.states(x)
        last=h[torch.arange(len(x)),[len(v)-1 for v in seq]]
        endings=torch.tensor([encode(s[-1])[0]for s in q])
        return torch.cat([last,self.source.E(endings)*25],1)
    def forward(self,h):
        return F.linear(self.source.final(h[:,:176]+self.proj(h)),self.source.E.weight)
def prompts(goal):
    return {'even':['Even? 1 or 0. ','زوجي؟ 1 أو 0. ','زوجي لو لا؟ 1 لو 0. '],
            'high':['Last digit above four? ','هل الآحاد أكبر من أربعة؟ ','آخر رقم أكبر من أربعة؟ ']}[goal]
def label(goal,n):return int(n%2==0)if goal=='even'else int(n%10>4)
def build_q(goal,n):return prompts(goal)[n%3]+str(n)
def examples17(goal,nums):return [dict(q=build_q(goal,v),a=str(label(goal,v)))for v in nums]
def decode_trial(head,n,goal):
    m=head.source;q=build_q(goal,n)
    with torch.no_grad():
        z=head(head.hidden([q]))[0].softmax(-1);k=int(z.argmax());raw=m.text([k])
    return dict(goal=goal,out=raw,expected=str(label(goal,n)),agree=raw==str(label(goal,n)),confidence=float(z[k]))
def learn(root,goal,seed):
    assert goal in ('even','high')
    root.mkdir(mode=0o700)
    torch.manual_seed(seed);start=clock()
    m=parent(2560);a=Head(m)
    before=keep(m)
    train=examples17(goal,range(100,400))
    test=examples17(goal,range(7200,7380))
    raw=answers(m,test,4)
    def features(rows):return torch.cat([a.hidden([r['q']for r in rows[i:i+32]])for i in range(0,len(rows),32)])
    z=features(train);h=features(test)
    y=torch.tensor([encode(' '+r['a'])[0]for r in train])
    opt=torch.optim.AdamW(a.proj.parameters(),lr=.012)
    for i in range(200):
        idx=torch.randint(len(z),(48,));pred=a(z[idx])
        obj=F.cross_entropy(pred,y[idx])
        opt.zero_grad();obj.backward();nn.utils.clip_grad_norm_(a.proj.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i%25==0:
            limits()
            if clock()-start>35:raise TimeoutError()
    with torch.no_grad():
        def score(k):
            return sum(m.text([v])==r['a']for r,v in zip(test,a(k).argmax(1).tolist()))
        after=score(h);shuffle=score(torch.roll(h,1,0))
        mask=h.clone();mask[:,176:]=0;zero=score(mask)
    previous=keep(m)
    weight=root/'adapter.pt'
    torch.save(dict(adapter=a.proj.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),goal=goal,seed=seed,step=200,parent=sha(D/'2560.pt')),weight)
    base=sum(t==r['a']for r,t in zip(test,raw))
    r=dict(goal=goal,before=base,after=after,zero=zero,shuffle=shuffle,n=len(test),seed=seed,old_before=before,old_after=previous,trainable=sum(v.numel()for v in a.proj.parameters()),steps=200,targets=9600,stable=before==previous,
           available=after>=171 and after>base and before==previous and zero<after,approved=False,seconds=clock()-start,hash=sha(weight),**limits())
    save(root/'result.json',r);return r
def trial(root,digest,n):
    p=root/'adapter.pt'
    if not 0<=n<=999999 or sha(p)!=digest or not read(root/'result.json')['available']:raise ValueError()
    obj=torch.load(p,map_location='cpu',weights_only=True)
    assert sha(D/'2560.pt')==obj['parent']
    h=Head(parent(2560));h.proj.load_state_dict(obj['adapter'])
    return decode_trial(h,n,obj['goal'])
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='web':
        r=learn(P/'interactive'/str(int(sys.argv[2])),sys.argv[3],2711)
        print(json.dumps({k:v for k,v in r.items()if not k.startswith('old')}))
    else:
        for s in seeds:
            for k in ('even','high'):
                r=learn(P/f'adapt-{k}-{s}',k,s)
                print(s,k,r['before'],r['after'],r['zero'],r['shuffle'])
