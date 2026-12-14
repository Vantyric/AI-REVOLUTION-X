"""Protected sparse expansion. Raw router + shared decimal transitions. No calculator fallback."""
from rx_v18_expand import *
from rx_v18_data import ops,digits
features=1024
def vector(q):
    # Signed hashed character n-grams plus the shared lexical code.
    s=' '+re.sub(r'\d+','@',q.casefold())+' '
    grams=[s[i:i+n]for n in (1,2,3,4)for i in range(len(s)-n+1)]
    a=np.zeros(features,np.float32)
    import zlib
    for w in grams:
        j=zlib.crc32(w.encode());a[j%features]+=(1 if (j&features)else -1)
    return a/max(1.,np.linalg.norm(a))
class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(features+176,48),nn.SiLU(),nn.Linear(48,7))
    def forward(self,z):return self.net(z)
def inputs(m,rows):
    with torch.no_grad():
        a=torch.from_numpy(np.stack([vector(r['q'])for r in rows]))
        seq=[encode(re.sub(r'\d+','#',r['q']))[:126] or [m.bos]for r in rows]
        b=F.embedding_bag(torch.tensor(sum_flat(seq)),m.E.weight,torch.tensor(np.cumsum([0]+list(map(len,seq[:-1])))),mode='mean')
        return torch.cat([a,F.normalize(b)*.35],1)
def sum_flat(seq):return list(itertools.chain.from_iterable(seq))
def cell_data():
    x=torch.cartesian_prod(torch.arange(10),torch.arange(10),torch.arange(2))
    a,b,c=x.T
    return x,torch.stack([a+b+c,a-b-c+10,(a>b).long()-(a<b).long()+1,a*b],1)
class Cell(nn.Module):
    def __init__(self,m,raw=False):
        super().__init__();self.raw=raw
        self.register_buffer('E',m.E.weight.detach()[[encode(str(j))[0]for j in range(10)]])
        self.net=nn.Sequential(nn.Linear(3 if raw else 353,96),nn.GELU(),nn.Linear(96,125))
    def forward(self,x):
        a,b,c=x.T
        z=x.float()/5 if self.raw else torch.cat([self.E[a]*20,self.E[b]*20,c[:,None].float()],1)
        return self.net(z).split([20,20,3,82],1)
    def compile(self):
        x,y=cell_data()
        return torch.stack([a.argmax(1)for a in self(x)],1).view(10,10,2,4).tolist()
def train_cell(m,s,raw):
    torch.manual_seed(s)
    c=Cell(m,raw);x,y=cell_data();o=torch.optim.AdamW(c.parameters(),lr=.009)
    t=clock();curve=[]
    for i in range(640):
        heads=c(x);loss=sum(F.cross_entropy(v,b)for v,b in zip(heads,y.T))
        o.zero_grad();loss.backward();o.step()
        if i%32==31:
            n=sum(int((a.argmax(1)==b).sum())for a,b in zip(heads,y.T))
            curve.append([i+1,loss.item(),n])
            if n==800:break
    return c,dict(seconds=clock()-t,curve=curve,params=sum(p.numel()for p in c.parameters())),o.state_dict()
def strip(x):
    while len(x)>1 and x[-1]==0:x.pop()
    return x
def predict(t,k,u,v,align='right'):
    # Explicit base-ten support and control flow. Every digit operation is read from neural logits.
    a=list(map(int,str(u)[::-1]));b=list(map(int,str(v)[::-1]))
    counter=0
    def pair(a,b):
        w=max(len(a),len(b))
        return zip(a+[0]*(w-len(a)),b+[0]*(w-len(b)))
    def cmp(a,b):
        nonlocal counter
        rel=1
        for x,y in pair(a,b):
            counter+=1;r=t[x][y][0][2]
            if r!=1:rel=r
        return rel
    def plus(a,b,neg=False):
        nonlocal counter
        c=0;out=[]
        for x,y in pair(a,b):
            counter+=1;z=t[x][y][c][int(neg)]
            out.append(z%10);c=int(z<10)if neg else int(z>=10)
        if c and not neg:out.append(c)
        return strip(out)
    prefix=''
    if align=='left':b=b[1:]+b[:1]
    if k==0:r=plus(a,b)
    elif k==1:
        if cmp(a,b)==0:a,b=b,a;prefix='-'
        r=plus(a,b,True)
    elif k in (2,3):r=a if cmp(a,b)==(2 if k==2 else 0)else b
    elif k==4:
        r=[0]
        for i,x in enumerate(a):
            for j,y in enumerate(b):
                z=t[x][y][0][3];counter+=1
                r=plus(r,[0]*(i+j)+[z%10,z//10])
    else:
        if not v:return '',0
        rem=[0];r=[]
        for x in reversed(a):
            rem=strip([x]+rem);digit=0
            while digit<10 and cmp(rem,b)!=0:
                rem=plus(rem,b,True);digit+=1
            if digit>9:return '',counter
            r.insert(0,digit)
    return prefix+''.join(map(str,strip(r)[::-1])),counter
def usable(q):
    vals=digits(q)
    return len(vals)==2 and max(vals)<10**128 and not re.search(r'\d[.٫]\d',q)
def decide(z,net,rows):
    with torch.no_grad():
        p=net(z).softmax(1)
        conf,ix=p.max(1)
        return [k if c>=.8 and usable(r['q'])else 6 for k,c,r in zip(ix.tolist(),conf.tolist(),rows)]
def infer(t,k,q):
    if k==6:return ''
    a,b=digits(q)
    if k in (4,5)and max(a,b)>=10**16:return ''
    if k==5 and not b:return ''
    return predict(t,k,a,b)[0]
@lru_cache(None)
def trainrows():
    pos=read(P/'data/train.json')
    neg=[dict(q=r['q'],op=-1)for r in read(V/'corpus/train.json')if r['q']]
    return pos+neg
def train_router(m,s):
    rows=trainrows();z=inputs(m,rows)
    y=torch.tensor([r['op'] if r['op']>=0 else 6 for r in rows])
    torch.manual_seed(s);a=Router();o=torch.optim.AdamW(a.parameters(),lr=.008)
    t=clock();trace=[]
    for i in range(480):
        ix=torch.randint(len(z),(96,))
        l=F.cross_entropy(a(z[ix]),y[ix])
        o.zero_grad();l.backward();o.step()
        if i%60==59:trace.append([i+1,l.item()])
    return a,dict(seconds=clock()-t,curve=trace,n=len(rows),params=sum(p.numel()for p in a.parameters())),o.state_dict()
def run(s):
    job=Run(f'core-{s}','protected dual path',s)
    m=frozen('prime');a,rstat,ro=train_router(m,s)
    state={'router':a.state_dict(),'router_opt':ro,'seed':s,'parent':sha(D/'2560.pt'),'tokenizer':sha(V/'corpus/tok.json')}
    stats=[]
    for raw in (True,False):
        net,logdata,o=train_cell(m,s,raw)
        table=net.compile()
        x,y=cell_data()
        correct=[sum(int(t[i]==b[i])for t,b in zip(torch.tensor(table).reshape(-1,4).tolist(),y.tolist()))for i in range(4)]
        stats.append(dict(raw=raw,correct=correct,**logdata))
        key='numeric'if raw else 'cell'
        state[key]=net.state_dict();state[key+'_opt']=o
    state['rng']=torch.get_rng_state()
    torch.save(state,job.path/'core.pt')
    # Recompute parent output, then selectively replace after the learned controller.
    old=protected();bank=pil()
    t=clock();xx=inputs(m,old+bank);ds=decide(xx,a,old+bank);route_time=clock()-t
    oldout=answers(m,old[:90],64)+answers(m,old[90:],32)
    replaced=[infer(table,j,r['q'])or v for r,j,v in zip(old,ds,oldout)]
    keepflags=[int(r['a']==z) for r,z in zip(old,replaced)]
    base=read(S/'measure/parent.json')
    assert base==[int(v==r['a']) for v,r in zip(oldout,old)]
    lost=[i for i,(v,w)in enumerate(zip(base,keepflags))if v>w]
    idx=ds[len(old):];prior=read(P/'grow-control-1801-0/answers.json')
    rows=[]
    for mode in ('learned','zero','rotated','oracle','noE','onlyE'):
        actions=idx[:]
        if mode=='zero':actions=[6]*len(bank)
        if mode=='rotated':random.Random(s).shuffle(actions)
        if mode=='oracle':actions=[r['op'] if r['op']>=0 else 6 for r in bank]
        if mode in ('onlyE','noE'):
            z=xx[len(old):].clone()
            if mode=='onlyE':z[:,:features]=0
            else:z[:,features:]=0
            actions=decide(z,a,bank)
        t=clock();generated=[infer(table,k,r['q'])if usable(r['q'])else ''for k,r in zip(actions,bank)]
        out=[v or z for v,z in zip(generated,prior)]
        rows.append(dict(mode=mode,skill_calls=sum(bool(v)for v in generated),compute=clock()-t,**mark(bank,out)))
        if mode=='learned':save(job.path/'answers.json',out)
    gate=not lost and min(correct)==200
    job.finish(router=rstat,cells=stats,route_time=route_time,params=1092966+rstat['params']+stats[-1]['params'],old_routed=sum(k!=6 for k in ds[:len(old)]),old=sum(keepflags),flags=keepflags,lost=lost,direct_lost=sum(i>=314 for i in lost),rows=rows,lab=gate,approved=False,sha=sha(job.path/'core.pt'))
    print(s,len(lost),correct,[(z['mode'],z['hits'],z['skill_calls'])for z in rows])
if __name__=='__main__':
    for s in seeds:run(s)
