"""Raw trilingual relocation. Pointer logits over words plus null. Only text enters encode."""
from rx_v18_math import *
def cases(seed,split,n):
    g=random.Random(seed);out=[]
    for _ in range(n):
        l=g.randrange(3);novel=split not in ('fit','diverse')
        names=[['Asha Karim Liz Uma Tom Sam Greg Zara','Tess Teri Mina Mimi Blake Susan Ed Tod'],['قيس ليلى علي عمر نور حسام سيف رنا','هالة هاجر وائل سارة سلام مروان حارث زهراء']][int(l>0)][int(novel)].split()
        places=[['house shop port yard hotel city store beach','hospital library bank school resort camp airport forest'],['الدار البحر النادي القرية المتجر الحديقة الملعب المدينة','الميناء المطار النهر الشاطئ المدرسة المطعم المستشفى السوق']][int(l>0)][int(novel)].split()
        a,b,c,d=g.sample(names,4);loc=g.sample(places,4)
        pairs=list(zip([a,b,c,a],loc));g.shuffle(pairs)
        ask=g.choice([a,a,b,c,d]);first=g.randrange(2)
        def describe(u,v):
            if split=='diverse' and g.random()<.5:
                return [f'The {v} welcomed {u}',f'استقبل {v} الزائر {u}',f'بمكان اسمه {v} وصل {u}'][l]
            if split=='transfer':return [f'{u} arrived near {v}',f'بات {u} قرب {v}',f'{u} مر على {v}'][l]
            if split=='order':return [f'At the {v} was {u}',f'في {v} كان {u}',f'بـ {v} جان {u}'][l]
            return g.choice([[f'{u} went to the {v}',f'{u} visited the {v}'],[f'انتقل {u} إلى {v}',f'ذهب {u} إلى {v}'],[f'{u} راح إلى {v}',f'{u} وصل {v}']][l])
        events=' . '.join(describe(u,v) for u,v in pairs)
        when=[['now','initially'],['الآن','أولاً'],['هسه','بالبداية']][l][first]
        q=events+' . '+['Where is','أين','وين'][l]+' '+ask+' '+when+' ?'
        hits=[v for u,v in pairs if u==ask];answer=hits[0 if first else -1]if hits else ''
        out.append(dict(q=q,a=answer,lang=l,changed=len(hits)==2,first=first))
    return out
def array(m,rows):
    # Generic frequency and within-string similarity features. No known fields, subject or query indices.
    @lru_cache(None)
    def emb(w):return 20*m.E.weight.detach()[encode(w)].mean(0)
    seq=[['!']+r['q'].split() for r in rows];d=max(map(len,seq))
    labels=torch.tensor([w.index(r['a'])if r['a']else 0 for w,r in zip(seq,rows)])
    mask=torch.arange(d)[None,:]>=torch.tensor(list(map(len,seq)))[:,None]
    x=nn.utils.rnn.pad_sequence([torch.stack([emb(v)for v in w])for w in seq],batch_first=True)
    eq=torch.zeros(len(rows),d,3)
    for i,w in enumerate(seq):
        counts=collections.Counter(w);last={a:j for j,a in enumerate(w)}
        eq[i,:len(w)]=torch.tensor([[counts[a]-1,float(last[a]>j),float(a in w[-5:] and j<len(w)-5)]for j,a in enumerate(w)])
    return torch.cat((x,eq),-1),mask,labels
class Locator(nn.Module):
    def __init__(self):
        super().__init__();self.down=nn.Linear(179,32);self.gru=nn.GRU(32,40,bidirectional=True,batch_first=True);self.predict=nn.Linear(80,1)
    def forward(self,x,mask):
        h,_=self.gru(self.down(x));return self.predict(h).squeeze(-1).masked_fill(mask,-1.e6)
def run(s,arm):
    job=Run(f'follow-{arm}-{s}','lexical transfer',s)
    torch.manual_seed(s);m=frozen('prime');rows=cases(s,'fit' if arm=='drop' else 'diverse',2500)
    fresh=cases(212121,'held',600);order=cases(212128,'order',600)
    assert not ({r['q']for r in rows}&{r['q']for r in fresh+order})
    x,mask,y=array(m,rows)
    model=Locator();opt=torch.optim.AdamW(model.parameters(),lr=.006);trace=[]
    hold=cases(304144,'transfer',600)
    tasks=[array(m,a)for a in [fresh,order,hold]]
    @torch.no_grad()
    def test(model):
        results=[]
        for name,(a,b,c),data in zip(['held','order','transfer'],tasks,[fresh,order,hold]):
            for arm in ['full','noeq','noE','shuffled','last']:
                z=a.clone()
                if arm=='noeq':z[:,:,176:]=0
                if arm=='noE':z[:,:,:176]=0
                if arm=='shuffled':z[:,:,176:]=z.roll(7,0)[:,:,176:]
                out=model(z,b).argmax(1)
                if arm=='last':out=(~b).sum(1)-6
                matched=out==c
                res=dict(bank=name,arm=arm,hits=int(matched.sum()),n=len(out),null=int((c==0).sum()),unknown=int(((c==0)&matched).sum()))
                for tag,k in [('changed',[r['changed']for r in data])]+[(f'lang{i}',[r['lang']==i for r in data])for i in range(3)]:
                    res[tag]=[int(matched[k].sum()),sum(k)]
                results.append(res)
        return results
    before=test(model)
    t=clock()
    for step in range(480):
        ix=torch.randint(len(y),(48,))
        inp=x[ix].clone()
        if arm!='mix':
            inp[:,:,:176]*=(torch.rand((*inp.shape[:2],1))>.16)
        loss=F.cross_entropy(model(inp,mask[ix]),y[ix])
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%40==39:trace.append([step+1,loss.item()])
    fit=clock()-t
    after=test(model)
    torch.save(dict(weights=model.state_dict(),optimizer=opt.state_dict(),step=480,rng=torch.get_rng_state(),seed=s),job.path/'pointer.pt')
    job.finish(before=before,rows=after,params=sum(p.numel()for p in model.parameters()),fit=fit,trace=trace,train=len(rows),unique=len(set(r['q']for r in rows)))
if __name__=='__main__':
    for s in seeds:
        for arm in ['drop','mix','mixed']:run(s,arm)
