"""PRIME soft operation channel. Compare text-only, parsed direct, solved and latent ablations."""
from rx_v17_lm import *
names=['Aya','Bob','نور','زيد']
verbs=[('gained','spent'),('ربح','صرف'),('أخذ','نطى')]
def make(seed,n,shift):
    rng=random.Random(seed);data=[]
    while len(data)<n:
        lang=len(data)%3
        a,b=rng.sample(names[:2]if lang==0 else names[2:],2)
        query=rng.choice([a,b]);d=3
        if shift=='compound':d=4
        events=[];v=0
        for j in range(d):
            who=[a,b,query,query][j]
            sign=rng.randrange(2)if j>=2 else 0
            val=rng.randrange(1,10)
            if shift=='fraction':val=val-.5
            if shift=='long':val+=10
            op=verbs[lang][sign]
            events.append(([op,who]if shift=='invert'else [who,op])+[str(val)])
            if query==who:v+=(-1 if sign else 1)*val
        q=' '.join(sum(events,[]))+' ? '+query
        if not 0<=v<=19:continue
        if shift=='train'and (float(events[0][-1])+float(events[1][-1]))%5==0:continue
        if shift=='pairs'and (float(events[0][-1])+float(events[1][-1]))%5!=0:continue
        data.append((q,v,lang))
    return data
def prepare(m,raw):
    # No role labels. Numeric literals in surface order and preceding word embeddings.
    x=[];y=[];target=[];p=[];solved=[]
    for q,v,lang in raw:
        words=q.split();entries=[]
        for i,t in enumerate(words):
            if re.fullmatch(r'\d+(?:\.\d+)?',t):
                def embed(z):return m.E.weight[encode(z)].mean(0)
                entries.append((torch.cat([embed(words[i-2]),embed(words[i-1]),embed(words[-1])]),float(t)))
        total=0.
        for j in range(0,len(words)-2,3):
            who,op,t=words[j:j+3]
            if who in sum((list(z) for z in verbs),[]):who,op=op,who
            if who==words[-1]:total+=(1 if op in [z[0]for z in verbs] else -1)*float(t)
        solved.append(total)
        x.append(torch.stack([z for z,w in entries]));y.append(torch.tensor([w for z,w in entries]));target.append(v)
        p.append(torch.tensor(m.prefix(q)))
    H=[]
    for i in range(0,len(p),32):
        items=p[i:i+32];X=nn.utils.rnn.pad_sequence(items,batch_first=True)
        H.append(m.final(m.states(X))[torch.arange(len(items)),[len(j)-1 for j in items]])
    return torch.cat(H),torch.stack(x),torch.stack(y),torch.tensor(target,dtype=torch.float32),torch.tensor(solved)
class Link(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.role=nn.Sequential(nn.Linear(528,48),nn.Tanh(),nn.Linear(48,1))
        self.mix=nn.Linear(176+40+4,176)
        self.norm=nn.LayerNorm(176)
        self.register_buffer('vocab',m.E.weight.detach().clone())
    def forward(self,h,x,y,arm,act='keep',parsed=None):
        beta=self.role(x)[:,:,0]
        z=(y*beta).sum(1)
        if arm=='fixed':z=parsed
        state=torch.softmax(-((2*z[:,None]-torch.arange(40))**2)*1.8,1)
        if arm in ('direct','bare')or act=='zero':state=state*0
        if act=='shuffle':state=state.roll(1,0)
        raw=F.pad(y,(0,4-y.size(1)))/10
        if arm!='direct':raw*=0
        context=self.mix(torch.cat([h*.12,10*state,raw],-1))
        return F.linear(self.norm(context),self.vocab),z
def run():
    m=parent(2560).requires_grad_(False)
    for s in seeds:
        job=Run(f'bridge-{s}','latent',s)
        # Report single-token lexicalization separately. Fractions evaluate scalar binding only.
        with torch.no_grad():
            data={k:prepare(m,make(s+j*1000,1536 if not j else 240,k))for j,k in enumerate(['train','pairs','invert','fraction','compound','long'])}
        H,X,Y,T,B=data['train']
        codes=torch.tensor([encode(' '+str(i))[0]for i in range(20)])
        assert all(len(encode(' '+str(i)))==1 for i in range(20))
        rows=[]
        for arm in ['bare','direct','fixed','learned','joint','outcome']:
            torch.manual_seed(s);a=Link(m);o=torch.optim.AdamW(a.parameters(),lr=.005)
            t=clock()
            for j in range(480):
                idx=torch.randint(0,len(T),(48,));p,z=a(H[idx],X[idx],Y[idx],arm,parsed=B[idx])
                value=F.cross_entropy(p,codes[T[idx].long()])
                if arm in ('joint','learned'):
                    reg=F.mse_loss(z,T[idx])
                    if arm=='learned':
                        if j<180:value=reg
                        else:a.role.requires_grad_(False)
                    else:value=value+reg
                o.zero_grad(set_to_none=True);value.backward()
                nn.utils.clip_grad_norm_(a.parameters(),1.,error_if_nonfinite=True);o.step()
            elapsed=clock()-t
            torch.save(dict(model=a.state_dict(),opt=o.state_dict(),rng=torch.get_rng_state(),step=480),job.path/f'{arm}.pt')
            with torch.no_grad():
                for k,(h,x,y,u,known) in list(data.items())[1:]:
                    for action in (['keep','zero','shuffle'] if arm in ('joint','learned','outcome','fixed') else ['keep']):
                        v,w=a(h,x,y,arm,action,known)
                        if k=='fraction':ok=None
                        else:ok=int((v.argmax(1)==codes[u.long()]).sum())
                        rows.append(dict(arm=arm,shift=k,intervention=action,hits=ok,scalar=int(((w-u).abs()<.25).sum())if arm not in ('direct','bare')else None,n=len(h),train_s=elapsed))
        job.finish(rows=rows,steps=480,params=sum(p.numel()for p in a.parameters()))
if __name__=='__main__':run()
