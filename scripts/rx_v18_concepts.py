"""Independent follow-up voice, with supervised concept bottleneck, explicit vocabulary prior and no reference text at inference."""
from rx_v18_semantic import *
def words(s):return re.findall(r'\w+',s.casefold())
def lex(rows):
    # Maximum contiguous match against training subjects only. No bank or answers.
    keys=[[words(r[0])[1:],words(r[1])]for r in topics]
    z=[]
    for r in rows:
        w=words(r['q'])
        seen=[int(any(w[i:i+len(k)]==k for k in group for i in range(len(w))))for group in keys]
        z.append(seen)
    return torch.tensor(z,dtype=torch.float)
class Channel(Voice):
    def __init__(self,m):
        super().__init__(m)
        self.down=nn.Sequential(nn.Linear(1200,48),nn.SiLU(),nn.Linear(48,3))
        self.gate=nn.Linear(27,96)
    def mix(self,u,v):return torch.tanh(self.gate(torch.cat([u,self.down(v).softmax(1)],1))*4)
@torch.no_grad()
def say(net,m,v,topic,mode):
    if mode=='zero':topic=0*topic
    if mode=='wrong':topic=topic.roll(1,1)
    if mode=='no_style':v=0*v
    z=net.mix(topic,v)
    out=[];h=None;tok=torch.full((len(v),1),m.bos)
    for _ in range(56):
        y,h=net(tok,z,h);tok=y.argmax(2);out.append(tok)
    return [m.text(q[:q.index(m.eos)])if m.eos in q else ''for q in torch.cat(out,1).tolist()]
def run(s):
    j=Run(f'concept-{s}','vocabulary aided voice',s)
    torch.manual_seed(s);m=frozen('prime');net=Channel(m)
    train=[r for r in examples()if r['train']]
    test=[r for r in examples()if not r['train']]
    outside=[]
    for e,a,*_ in topics:
        outside.extend([dict(q=f'How much does {e} cost?',a=''),dict(q=f'كيف أصنع {a}؟',a=''),dict(q=f'منو اخترع {a}؟',a='')])
    x=inputs(m,train);z=lex(train)
    y=torch.tensor([r['lang']for r in train])
    ids=nn.utils.rnn.pad_sequence([torch.tensor([m.bos]+encode(' '+r['a'])+[m.eos])for r in train],batch_first=True,padding_value=-100)
    opt=torch.optim.AdamW(net.parameters(),lr=.005);trace=[];total=0
    t=clock()
    for i in range(600):
        ix=torch.randint(len(train),(32,))
        code=net.mix(z[ix],x[ix])
        pred,_=net(ids[ix,:-1].clamp_min(0),code)
        target=ids[ix,1:];total+=int((target!=-100).sum())
        loss=F.cross_entropy(pred.flatten(0,1),target.flatten())+.5*F.cross_entropy(net.down(x[ix]),y[ix])
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if i%50==49:trace.append([i+1,loss.item(),total])
    dt=clock()-t
    torch.save(dict(weights=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),step=600,parent=sha(D/'2560.pt')),j.path/'channel.pt')
    prior=answers(m,protected()[:90],64)+answers(m,protected()[90:],32)
    rows=[]
    for group,bank,prev in [('old',protected(),prior),('new',test,answers(m,test,56)),('pilot',pil(),read(P/'grow-control-1801-0/answers.json')),('other',outside,['']*len(outside))]:
        v=inputs(m,bank);slots=lex(bank);active=slots.sum(1)==1
        for mode in ['full','zero','wrong','no_style']if group=='new'else ['full']:
            text=say(net,m,v,slots,mode)
            out=[t if flag else b for flag,t,b in zip(active,text,prev)]
            flags=[int(z==r['a'])for z,r in zip(out,bank)if r['a']]
            lost=[i for i,(r,z,w)in enumerate(zip(bank,out,prev))if r['a'] and z!=r['a']==w]
            if mode=='full':save(j.path/(group+'.json'),out)
            rows.append(dict(bank=group,arm=mode,hits=sum(flags),flags=flags,lost=lost,n=len(flags),routed=int(active.sum()),languages=[sum(b==r['a'] for b,r in zip(out,bank)if r.get('lang')==l)for l in range(3)]))
    j.finish(params=sum(p.numel()for p in net.parameters()),steps=600,rows=rows,trace=trace,targets=total,fit=dt,approved=False)
if __name__=='__main__':
    for s in seeds:run(s)
