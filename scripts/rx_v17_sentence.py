"""Factor the role and operation. Autoregressive text uses the pinned PRIME vocabulary."""
from rx_v17_bridge import *
class Speak(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.register_buffer('vocab',m.E.weight.detach().clone())
        self.sign=nn.Sequential(nn.Linear(176,24),nn.Tanh(),nn.Linear(24,1))
        self.gate=nn.Parameter(torch.tensor([6.,-3.]))
        self.embed=nn.Linear(216,72)
        self.recur=nn.GRU(72+176,72,batch_first=True)
        self.up=nn.Linear(72,176)
    def latent(self,h,x,y,action):
        u,v,q=x.chunk(3,-1)
        ab=torch.stack([u,v],2)
        # Learn a sign from the other word and a binding weight from lexical affinity.
        sim=F.cosine_similarity(ab,q[:,:,None,:],dim=-1)
        binding=(sim*self.gate[0]+self.gate[1]).sigmoid()
        sign=self.sign(ab.flip(2)*20).squeeze(-1).tanh()
        z=(binding*sign*y[:,:,None]).sum((1,2))
        state=(-2*(2*z[:,None]-torch.arange(40)).square()).softmax(1)
        if action=='zero':state=state*0
        if action=='shuffle':state=state.roll(5,0)
        return self.embed(torch.cat([h*.15,state*10],1)).tanh(),z
    def output(self,latent,ids,s=None):
        x=torch.cat([latent[:,None].expand(-1,ids.size(1),-1),self.vocab[ids]*20],2)
        a,s=self.recur(x,s)
        return self.up(a)@self.vocab.T,s
def sentence(y,lang):
    return ['The total is ','المجموع ','الباقي '][lang]+str(int(y))+'.'
def buildset(s,m,k):
    data=make(s,1536 if k=='train'else 240,k if k!='names'else 'pairs')
    if k=='names':
        data=[(' '.join(dict(Aya='Jane',Bob='Max',نور='مريم',زيد='بكر').get(w,w) for w in q.split()),y,l) for q,y,l in data]
    with torch.no_grad():h,x,y,t,_=prepare(m,data)
    ids=[torch.tensor([m.bos]+encode(' '+sentence(v,l))+[m.eos])for q,v,l in data]
    return h,x,y,t,nn.utils.rnn.pad_sequence(ids,batch_first=True,padding_value=-100)
def run(s):
    job=Run(f'say-{s}','compositional sentences',s)
    torch.manual_seed(s);m=parent(2560).requires_grad_(False)
    data={k:buildset(s+9000+j,m,k) for j,k in enumerate(['train','pairs','invert','names','long','compound','fraction'])}
    a=Speak(m);o=torch.optim.AdamW(a.parameters(),lr=.008)
    t=clock()
    for i in range(900):
        idx=torch.randint(1536,(48,))
        h,x,y,b,c=[t[idx]for t in data['train']]
        h,z=a.latent(h,x,y,'keep')
        loss=F.mse_loss(z,b)
        if i>=150:
            out,_=a.output(h,c[:,:-1].clamp_min(0))
            loss=loss+F.cross_entropy(out.flatten(0,1),c[:,1:].flatten())
        o.zero_grad();loss.backward();nn.utils.clip_grad_norm_(a.parameters(),1.,error_if_nonfinite=True);o.step()
        if i%50==0:log(job.path/'train.jsonl',dict(step=i+1,objective=float(loss.detach()),**limits()))
    train_s=clock()-t
    torch.save(dict(model=a.state_dict(),opt=o.state_dict(),rng=torch.get_rng_state(),step=900,parent=sha(D/'2560.pt'),seed=s),job.path/'say.pt')
    rows=[]
    with torch.no_grad():
        for k,(h,x,y,b,c) in list(data.items())[1:]:
            for action in ['keep','zero','shuffle']:
                latent,z=a.latent(h,x,y,action)
                token=c[:,:1];state=None;out=[]
                for _ in range(c.size(1)-1):
                    p,state=a.output(latent,token,state)
                    token=p.argmax(2);out.append(token)
                right=c[:,1:]
                flags=((torch.cat(out,1)==right)|(right==-100)).all(1)
                rows.append(dict(shift=k,action=action,hits=int(flags.sum())if k!='fraction'else None,n=len(c),
                    scalar=int(((z-b).abs()<.25).sum())if action=='keep'else None))
    job.finish(rows=rows,params=sum(p.numel()for p in a.parameters()),train_s=train_s)
if __name__=='__main__':
    for s in seeds:run(s)
