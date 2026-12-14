"""Learned identity binding and a recurrent multilingual sentence decoder with an information bottleneck."""
from rx_v18_core import *
def training(s,n=1536):
    g=random.Random(s)
    rows=[]
    for _ in range(n):
        l=g.randrange(3);pos=g.randrange(2);k=g.randrange(2)
        a,b=g.sample([['Ira','Jack','Bela','June','Sue','Ted'],['زيد','ليث','صبا','حيدر','ليلى','هند']][int(l!=0)],2)
        val=g.sample(range(12,100),2)
        op=[['received','spent'],['كسب','دفع'],['أخذ','نطى']][l][k]
        rows.append(dict(q=f'{a} {op} {val[0]}. {b} {op} {val[1]}. '+['Change for','التغير عند','شكد تغير رصيد'][l]+' '+[a,b][pos]+'?',target=val[pos]*(-1 if k else 1),direction=k,first=int(pos==0),lang=l))
    return rows
def features_for(m,rows):
    E=m.E.weight.detach();v=[];qs=[]
    @lru_cache(None)
    def emb(q):return E[encode(q)].mean(0)
    for r in rows:
        words=r['q'].rstrip('?').split()
        hint=words[2].strip('.') if words[1]=='means'else None
        if hint:words=words[3:]
        names=[words[0],words[3]];query=words[-1]
        stem=words[1]
        # Slots come from the input grammar. No operation identifier or answer is fed.
        def match(u):
            a,b=query,u
            return [F.cosine_similarity(emb(a),emb(b),dim=0).item(),sum(x==y for x,y in zip(a,b))/max(len(a),len(b)),float(a==b)]
        v.append(([match(u)for u in names],emb(stem),emb(hint or stem),[int(words[2][:-1]),int(words[5][:-1])],int(r['direction']),1-r['first']))
    a,b,c,d,e,f=zip(*v)
    return torch.tensor(a),torch.stack(b)*20,torch.stack(c)*20,torch.tensor(d),torch.tensor(e),torch.tensor(f)
class Meaning(nn.Module):
    def __init__(self):
        super().__init__();self.ptr=nn.Linear(2,1,bias=False);self.verb=nn.Sequential(nn.Linear(176,24),nn.Tanh(),nn.Linear(24,2))
    def forward(self,s,u):return self.ptr(s[:,:,:2]).squeeze(-1),self.verb(u)
def label(v,l,style=0):
    if style==0:return ['The change is ','التغير هو ','صار الفرق '][l]+str(v)+'.'
    return ['It went ','الرصيد ','الرصيد '][l]+(['down by ','نقص بمقدار ','نقص '][l]if v<0 else ['up by ','زاد بمقدار ','زاد '][l])+str(abs(v))+'.'
class Speak(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.register_buffer('E',m.E.weight.detach().clone())
        self.init=nn.Linear(3+2+2+40,96);self.rnn=nn.GRU(176,96,batch_first=True);self.up=nn.Linear(96,176)
    def forward(self,x,z,state=None):
        if state is None:state=self.init(z).tanh()[None]
        y,state=self.rnn(15*self.E[x],state)
        return self.up(y)@self.E.T,state
def states(v,l,f):
    order=torch.tensor([1,10,100,1000])
    return torch.cat([F.one_hot(l,3),F.one_hot(f,2),F.one_hot((v<0).long(),2),F.one_hot((v.abs()[:,None]//order)%10,10).flatten(1)],1).float()*3
def run(s):
    job=Run(f'binding-{s}','language bridge',s)
    torch.manual_seed(s);m=frozen('prime');tr=training(s)
    x,u,_,y,e,f=features_for(m,tr)
    a=Meaning();o=torch.optim.AdamW(a.parameters(),lr=.04)
    start=clock()
    for i in range(350):
        j=torch.randint(len(e),(48,));p,z=a(x[j],u[j])
        loss=F.cross_entropy(p,f[j])+F.cross_entropy(z,e[j]);o.zero_grad();loss.backward();o.step()
    fit=clock()-start
    # Semantic slots alone reach the lexicalizer. 2-digit training and held >119 differ in length.
    net=Speak(m);opt=torch.optim.AdamW(net.parameters(),lr=.006)
    rng=random.Random(s)
    def textdata(n,lo,hi):
        v=torch.tensor([rng.randrange(lo,hi)*rng.choice([-1,1])for _ in range(n)])
        l=torch.randint(0,3,(n,));style=torch.randint(0,2,(n,))
        text=[torch.tensor([m.bos]+encode(' '+label(d,k,j))+[m.eos])for d,k,j in zip(v.tolist(),l.tolist(),style.tolist())]
        return v,l,style,nn.utils.rnn.pad_sequence(text,batch_first=True,padding_value=-100)
    v,l,style,ids=textdata(3600,10,100)
    t=clock()
    for i in range(720):
        j=torch.randint(len(v),(48,));inp=states(v[j],l[j],style[j])
        out,_=net(ids[j,:-1].clamp_min(0),inp)
        loss=F.cross_entropy(out.flatten(0,1),ids[j,1:].flatten())
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if i%60==0:log(job.path/'decoder.jsonl',dict(step=i+1,loss=loss.item()))
    elapsed=clock()-t
    torch.save(dict(meaning=a.state_dict(),decoder=net.state_dict(),opt=o.state_dict(),decoder_opt=opt.state_dict(),rng=torch.get_rng_state(),source=rng.getstate(),step=720),job.path/'bridge.pt')
    rows=[];speech=[]
    with torch.no_grad():
        for axis in ('name','verb','near'):
            dat=[r for r in read(P/'data/entity.json')if r['axis']==axis] if axis!='near'else training(s+18,256)
            x,u,h,y,e,f=features_for(m,dat)
            v=torch.tensor([r['target']for r in dat])
            def speak(z,l,fl):
                tok=torch.full((len(z),1),m.bos);state=None;out=[]
                for i in range(21):
                    logits,state=net(tok,z,state)
                    tok=logits.argmax(2);out.append(tok)
                decoded=[]
                for codes in torch.cat(out,1).tolist():
                    decoded.append(m.text(codes[:codes.index(m.eos)]) if m.eos in codes else '')
                return sum(t==label(d,k,b)for t,d,k,b in zip(decoded,v.tolist(),l.tolist(),fl.tolist()))
            for method in ['cosine','literal','learned','context','rotated','counter']:
                t=clock();idx,p=a(x,h if method in ('context','rotated','counter')else u)
                ix=idx.argmax(1)
                if method=='cosine':ix=x[:,:,0].argmax(1)
                if method=='literal':ix=x[:,:,2].argmax(1)
                if method=='rotated':ix=ix.roll(1)
                direction=p.argmax(1)
                if method=='counter':direction=1-direction
                estimated=y[torch.arange(len(x)),ix]*(1-2*direction)
                rows.append(dict(axis=axis,method=method,n=len(x),hits=int((estimated==(-v if method=='counter'else v)).sum()),roles=int((ix==f).sum()),sign=int((direction==e).sum()),infer=clock()-t))
                if method=='context':best=estimated
            for lang in range(3):
                l=torch.full_like(v,lang);fl=torch.arange(len(v))%2
                for kind in ['learned','true','zero','shuffle','flip']:
                    z=states(best if kind=='learned'else v,l,fl)
                    if kind=='zero':z[:,5:]=0
                    if kind=='shuffle':z[:,5:]=z[torch.randperm(len(z)),5:]
                    if kind=='flip':z[:,5:7]=z[:,5:7].flip(1)
                    speech.append(dict(axis=axis,lang=lang,method=kind,n=len(v),hits=speak(z,l,fl)))
    job.finish(rows=rows,speech=speech,steps=350,decoder_steps=720,fit=fit,decoder_s=elapsed,params=sum(p.numel()for p in list(net.parameters())+list(a.parameters())))
if __name__=='__main__':
    for s in seeds:run(s)
