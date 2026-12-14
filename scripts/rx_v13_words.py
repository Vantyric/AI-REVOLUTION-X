"""Scratch word-level question answering. No pretrained embedding, no labelled intermediate operators."""
from rx_v13_neural import *
# Fixed synthetic mini-world. New clauses keep training vocabulary but change order and dependencies.
VOC="""<pad> <go> <eos> mark starts at then move steps forward back what is the final position from go now
علامة تبدأ عند ثم تحرك خطوات للأمام للخلف ما الموقع الأخير من ابدأ الآن
نبدي بالرقم بعدها امش خانات كدام ورا شنو الرقم بالأخير من ابدي هسه
A B C D E F G H one two three four واحد اثنين ثلاثة أربعة وحدة ثنين ثلاث أربع""".split()
VOC=list(dict.fromkeys(VOC));ids={s:i for i,s in enumerate(VOC)}
def corpus(n,seed,depth,shift=False):
    g=random.Random(seed);samples=[];labels=[];meta=[];seen=set()
    phrases=[('mark starts at','then move','steps','forward','back','what is the final position','from','go now','one two three four'),
        ('علامة تبدأ عند','ثم تحرك','خطوات','للأمام','للخلف','ما الموقع الأخير','من','ابدأ الآن','واحد اثنين ثلاثة أربعة'),
        ('نبدي بالرقم','بعدها امش','خانات','كدام','ورا','شنو الرقم بالأخير','من','ابدي هسه','وحدة ثنين ثلاث أربع')]
    for j in range(n):
        lang=j%3;head,do,unit,pos,neg,ask,start,go,digits=phrases[lang]
        p=g.randrange(8);initial=p
        count=g.choice(depth);s=[head,chr(65+p)] if not shift else [start,chr(65+p),go]
        ops=[]
        for _ in range(count):
            u=g.randrange(1,5);sign=g.choice([-1,1]);p=(p+u*sign)%8;ops.append(sign*u)
            term=[digits.split()[u-1],unit,pos if sign>0 else neg]
            s+=([do]+term if not shift else [do,term[-1],term[0],unit])
        assert p==(initial+sum(ops))%8
        sentence=' '.join(s+[ask]);seen.add(sentence)
        samples.append([ids[w] for w in sentence.split()])
        labels.append([ids[w] for w in [ask.split()[-2],ask.split()[-1],chr(65+p),'<eos>']])
        meta.append([lang,initial,*ops])
    lengths=torch.tensor(list(map(len,samples)))
    return (torch.nn.utils.rnn.pad_sequence([torch.tensor(a) for a in samples],batch_first=True),lengths,torch.tensor(labels),meta,len(seen))
class Text(nn.Module):
    def __init__(self,dim,arm):
        super().__init__();self.arm=arm
        self.embed=nn.Embedding(len(VOC),dim,padding_idx=0)
        self.encoder=nn.GRU(dim,dim,batch_first=True)
        self.decoder=nn.GRU(dim,dim,batch_first=True)
        self.out=nn.Linear(dim,len(VOC))
        if arm!='plain':
            self.left=nn.Linear(dim,8);self.right=nn.Linear(dim,8);self.project=nn.Linear(8,dim)
    def forward(self,x,l,y=None):
        enc=self.encoder(self.embed(x))[0]
        state=enc[torch.arange(len(x)),l-1]
        if self.arm!='plain':
            # An eight-bin cyclic trace. Increment = local bilinear response at each ordered adjacent pair.
            delta=(self.left(enc[:,:-1])*self.right(enc[:,1:])).sum(2)
            delta=(delta*(x[:,1:]!=0)).sum(1)
            freq=torch.arange(1,5)[None]*delta[:,None]
            state=state+self.project(torch.cat([freq.sin(),freq.cos()],1))
        start=torch.full((len(x),1),ids['<go>']);h=state[None]
        if y is not None:
            return self.out(self.decoder(self.embed(torch.cat([start,y[:,:-1]],1)),h)[0])
        w=start;pred=[]
        for _ in range(4):
            z,h=self.decoder(self.embed(w),h)
            w=self.out(z).argmax(2);pred.append(w)
        return torch.cat(pred,1)
@torch.no_grad()
def measure(m,ds):
    x,l,y,meta,unique=ds;m.eval()
    tic=clock()
    a=torch.cat([m(u,v) for u,v in zip(x.split(128),l.split(128))])
    seconds=clock()-tic
    exact=(a==y).all(1)
    return dict(hits=int(exact.sum()),n=len(x),value=int((a[:,2]==y[:,2]).sum()),format=int((a[:,[0,1,3]]==y[:,[0,1,3]]).all(1).sum()),by_lang=[int(exact[torch.tensor([row[0]==i for row in meta])].sum()) for i in range(3)],distinct=unique,seconds=seconds,bits=exact.int().tolist())
def run(seed,dim,arm,steps):
    seedall(seed)
    training=corpus(6144,seed,[1,2,3])
    valid=corpus(384,seed+31,[2,3])
    # Remove overlapping training texts from iid measurement.
    def unseen(dataset):
        x,l,y,meta,_=dataset
        train_set={tuple(z) for z in training[3]}
        keep=[i for i,z in enumerate(meta) if tuple(z) not in train_set]
        return x[keep],l[keep],y[keep],[meta[i] for i in keep],len({tuple(meta[i]) for i in keep})
    # Fixed equal language counts in primary OOD tests.
    tests={'new_order':corpus(768,seed+34,[1,2,3],True),'long':corpus(768,seed+35,[5,6]),'iid':unseen(corpus(1536,seed+36,[3]))}
    m=Text(dim,arm);init=flat(m)
    opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.0001)
    x,l,y,meta,unique=training;plan=torch.randint(len(x),(steps,64),generator=torch.Generator().manual_seed(seed+37))
    exp=Run(f'words-{arm}-{dim}-{seed}','ODL' if arm=='cycle' else 'core',seed,data=digest(x,l,y,plan),params=tally(m),dim=dim,arm=arm,examples=len(x),distinct=unique,steps=steps,lr=.004)
    curve=[]
    for j,i in enumerate(plan,1):
        m.train();z=m(x[i],l[i],y[i]);loss=F.cross_entropy(z.flatten(0,1),y[i].flatten())
        opt.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
        log(exp.path/'events.jsonl',dict(step=j,loss=loss.item(),grad=float(gn)))
        if j in (100,300,600,steps):
            limits();v=measure(m,valid)
            curve.append([j,v['hits'],v['format']])
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),plan=plan,vocab=VOC,step=j),exp.path/f'{j}.pt')
    results={k:measure(m,ds) for k,ds in tests.items()}
    save(exp.path/'scores.json',results)
    metrics={k:{i:v for i,v in a.items() if i!='bits'} for k,a in results.items()}
    t=exp.finish(curve=curve,scores=metrics,delta=float((flat(m)-init).norm()),tokens=int(l[plan].sum())+steps*256)
    print(t['name'],t['settings']['params'],curve,[(k,a['hits'],a['n']) for k,a in results.items()],round(t['seconds'],2))
if __name__=='__main__':
    for s in seeds[:2]:
        for d in (24,84):
            for arm in ['plain','cycle']:run(s,d,arm,900)
