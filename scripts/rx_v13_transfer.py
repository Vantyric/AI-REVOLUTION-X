"""Compositional transfer of a learned selector with an induced table. Typed fields are supplied.
All labels are final answers only. A false suggestion and optional missing values are explicit.
"""
from rx_v13_neural import *
def cases(seed,n,test,bias=False):
    rng=np.random.default_rng(seed)
    topics=['balance','clock','move'];languages=['en','ar','iq']
    rows=[];a=[];b=[]
    for i in range(n):
        lang=i%3;topic=(i//3)%3
        x,y,z,sel=rng.integers(4,size=4).tolist()
        # Hold out one quarter of value pairs, at every topic. OOD intervention changes by three.
        while (x+y)%4==(0 if not test else -1):x,y=rng.integers(4,size=2).tolist()
        if test:y=(-x)%4
        changed=bool(rng.integers(2));mask=i%11==0
        xx,yy=x,y
        if changed==(sel%2==0):xx=(x+(3 if test else 1))%4
        else:yy=(y+(3 if test else 1))%4
        # Selector names differ across languages. Event takes effect on the corresponding entity.
        name=[['first','second','left','right'],['الأول','الثاني','الأيسر','الأيمن'],['الأول','الثاني','عاليسار','عاليمين']][lang][sel]
        label=['Balance','Clock','Move','رصيد','موعد','حركة','حساب','وكت','خطوة'][lang*3+topic]
        def render(u,v):
            answer=((u if sel%2==0 else v)+z)%4
            hint=int(rng.integers(4));copy=rng.random()
            if mask:
                if sel%2==0:u=4
                else:v=4
                answer=4
            if bias and copy<.95 and answer!=4:hint=answer
            fields=[('A',u),('B',v),('+',z),('~',hint)]
            if test:fields=fields[::-1]
            # The task definition is a four-position cycle. '?' is missing, '~' is a suggestion.
            text=' '.join([label,name]+[f"{f}={d if d!=4 else '?'}" for f,d in fields])
            return text,answer
        t,o=render(x,y);p,q=render(xx,yy)
        assert (o!=q)==(changed and not mask)
        rows.append([t,p,o,q,lang,topic,changed,mask])
    return rows
def encode(rows):
    selectors=['first','second','left','right','الأول','الثاني','الأيسر','الأيمن','عاليسار','عاليمين']
    def decode(text):
        _,name,*fields=text.split()
        lookup=dict(x.split('=') for x in fields)
        return [int(lookup[a]) if lookup[a]!='?' else 4 for a in 'AB+~']+[selectors.index(name)]
    return torch.tensor([[decode(r[0]),decode(r[1])] for r in rows]),torch.tensor([r[2:4] for r in rows])
class Select(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        if arm=='flat':self.full=nn.Sequential(nn.Linear(28,52),nn.SiLU(),nn.Linear(52,5))
        else:
            self.read=nn.Embedding(10,3)
            if arm=='shared':self.op=nn.Parameter(torch.zeros(5,4,5))
            else:self.op=nn.Parameter(torch.zeros(10,5,4,5))
    def forward(self,x):
        a,b,z,h,k=x.T
        if self.arm=='flat':return self.full(torch.cat([oh(a,5),oh(b,5),oh(z,4),oh(h,4),oh(k,10)],1))
        p=self.read(k).softmax(-1)
        slot=(p[:,:,None]*oh(torch.stack([a,b,h],1),5)).sum(1)
        tables=self.op[:,z].transpose(0,1) if self.arm=='shared' else self.op[k,:,z]
        return torch.bmm(slot[:,None],tables).squeeze(1)
def fit(seed,arm,bias):
    seedall(seed)
    data=cases(seed,1536,False,bias);test=cases(seed+300,2304,True)
    x,y=encode(data);a,b=encode(test)
    m=Select(arm);initial=flat(m)
    opt=torch.optim.AdamW(m.parameters(),lr=.02)
    idx=torch.randint(len(x),(480,48))
    exp=Run(f'transfer-{arm}-{int(bias)}-{seed}','ODL',seed,data=digest(x,y,a,b,idx),arm=arm,biased=bias,steps=480,batch_pairs=48,params=tally(m),lr=.02)
    save(exp.path/'train.json',data);save(exp.path/'dev.json',test)
    for j,i in enumerate(idx,1):
        loss=F.cross_entropy(m(x[i].reshape(-1,5)),y[i].flatten())
        opt.zero_grad();loss.backward();opt.step()
        log(exp.path/'steps.jsonl',dict(step=j,loss=loss.item()))
        if j%240==0:torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),plan=idx),exp.path/f'{j}.pt')
    with torch.no_grad():
        tic=clock();good=(m(a.reshape(-1,5)).argmax(1).reshape(-1,2)==b).all(1);elapsed=clock()-tic
        groups={'all':list(range(len(a)))}
        for col,names in [(4,['en','ar','iq']),(5,['balance','clock','move']),(6,['same','different']),(7,['known','unknown'])]:
            for value,name in enumerate(names):groups[name]=[i for i,t in enumerate(test) if t[col]==value and (col!=6 or not t[7])]
        save(exp.path/'bits.json',{k:good[v].int().tolist() for k,v in groups.items()})
        scores={k:dict(hits=int(good[v].sum()),n=len(v)) for k,v in groups.items()}
    exp.finish(scores=scores,delta=float((flat(m)-initial).norm()),inference_s=elapsed)
    print(exp.path.name,tally(m),scores['all'])
if __name__=='__main__':
    for s in (1601,1607,1613):
        for b in [False,True]:
            for arm in ['flat','separate','shared']:fit(s,arm,b)
