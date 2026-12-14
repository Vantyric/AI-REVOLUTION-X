"""Removing typed fields from the transfer model. Read words, predict final answers only.
Paired latent routing vs generic interaction pooling vs a sequence encoder. No roles at evaluation.
"""
from rx_v13_cross import split
from rx_v13_neural import *
vocab='first second left right الأول الثاني الأيسر الأيمن اول ثاني يسار يمين add subtract maximum A B by hint 0 1 2 3 ? choose'.split()
def render(x,reverse,seed):
    # Only the generator sees the typed fields. The network receives ten word IDs.
    out=[];g=random.Random(seed)
    for (a,b,z,h,k,t) in x.reshape(-1,6).tolist():
        pairs=[[vocab.index('choose'),k],[15,19+a],[16,19+b],[12+t,19+z],[18,19+h]]
        # Explicit chooser and numeric fields. Last two symbols are '?' and 'choose'.
        if reverse=='shuffle':g.shuffle(pairs)
        if reverse=='reverse':pairs.reverse()
        out.append(sum(pairs,[]))
    return torch.tensor(out)
class Surface(nn.Module):
    def __init__(self,arm,d=40):
        super().__init__();self.arm=arm;self.emb=nn.Embedding(len(vocab),d)
        if arm=='gru':
            self.seq=nn.GRU(d,d,batch_first=True);self.head=nn.Linear(d,5)
        else:
            self.context=nn.Sequential(nn.Linear(2*d,d),nn.SiLU())
            self.weight=nn.Linear(d,3);self.vec=nn.Linear(d,8)
            if arm=='flat':self.head=nn.Sequential(nn.Linear(24,96),nn.SiLU(),nn.Linear(96,5))
            else:
                self.pointer=nn.Linear(8,2)
                self.table=nn.Parameter(.01*torch.randn(8,8,5))
                self.gate=nn.Linear(d,2)
    def forward(self,words):
        z=self.emb(words)
        if self.arm=='gru':return self.head(self.seq(z)[1][0])
        # No stride-2 trick. Every adjacent phrase including the cross-boundary ones competes.
        u=self.context(torch.cat((z[:,:-1],z[:,1:]),2))
        values=self.vec(u)
        if self.arm=='flat':return self.head((self.weight(u).softmax(1).transpose(1,2)@values).flatten(1))
        selector,op=(self.gate(u).softmax(1).transpose(1,2)@values).unbind(1)
        items=self.weight(u)[:,:,:2].softmax(1).transpose(1,2)@values
        pick=(self.pointer(selector).softmax(1)[:,None]@items).squeeze(1)
        return torch.einsum('bi,bj,ijk->bk',pick.softmax(1),op.softmax(1),self.table)
def run(seed,arm,style):
    seedall(seed)
    x,y=split(seed,3072,False);a,b=split(seed+100,2304,True)
    tr=render(x,style,seed)
    tests={k:render(a,k,seed+100) for k in ['fixed','reverse','shuffle']}
    m=Surface(arm);init=flat(m);steps=1800
    idx=torch.randint(len(tr),(steps,96),generator=torch.Generator().manual_seed(seed+9))
    exp=Run(f'surface-{arm}-{style}-{seed}','ODL',seed,data=digest(tr,y,*tests.values(),b,idx),steps=steps,batch=96,
        lr=.007,params=tally(m),arm=arm,order=style,words_per_example=10)
    opt=torch.optim.AdamW(m.parameters(),lr=.007,weight_decay=.0001)
    np.savez(exp.path/'data.npz',train=tr.numpy(),target=y.numpy(),test=b.numpy(),**{k:v.numpy() for k,v in tests.items()})
    for j,i in enumerate(idx,1):
        loss=F.cross_entropy(m(tr[i]),y.flatten()[i])
        opt.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
        log(exp.path/'steps.jsonl',dict(step=j,loss=loss.item(),grad=float(gn)))
        if j%450==0:
            limits()
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),step=j,vocab=vocab,plan=idx),exp.path/f'{j}.pt')
    scores={};bits={}
    with torch.no_grad():
        for mode,u,target in [('seen',tr,y)]+[(k,v,b) for k,v in tests.items()]:
            tic=clock();z=torch.cat([m(t).argmax(-1) for t in u.split(128)])
            good=(z.reshape(-1,2)==target).all(1)
            scores[mode]=dict(hits=int(good.sum()),n=len(good),seconds=clock()-tic)
            bits[mode]=good.int().tolist()
    save(exp.path/'bits.json',bits)
    exp.finish(scores=scores,delta=float((flat(m)-init).norm()),tokens=steps*96*10)
    print(exp.path.name,tally(m),[v['hits'] for v in scores.values()],flush=True)
if __name__=='__main__':
    assert vocab[19:24]==list('0123?')
    for s in (1693,1697,1699):
        for style in ['fixed','shuffle']:
            for arm in ['gru','flat','pointer']:run(s,arm,style)
