"""Challenge plateau. Continuous/discrete transducers with no supplied instruction boundaries or operation names."""
from rx_v13_words import *
from rx_v13_bridge import LETTERS
# Input text, answer labels only. No hand-parsed start or step count.
class Reader(nn.Module):
    def __init__(self,kind,dim):
        super().__init__();self.kind=kind
        self.embedding=nn.Embedding(len(VOC),dim,padding_idx=0)
        self.encode=nn.GRU(dim,dim,batch_first=True)
        self.form=nn.Linear(dim,2*len(VOC))
        self.step=nn.Linear(dim,8 if kind in ('cyclic','local') else 64)
        self.register_buffer('shift',(torch.arange(8)[None]-torch.arange(8)[:,None])%8)
        self.register_buffer('unit',torch.eye(8))
        if kind=='local':
            self.encode=nn.Conv1d(dim,dim,5,padding=2)
        # Initial bias toward copying, never an operator label.
        with torch.no_grad():
            if kind in ('cyclic','local'):self.step.bias[0]+=4.
            else:self.step.bias+=4*torch.eye(8).flatten()
    def forward(self,x,l):
        z=self.embedding(x)
        h=self.encode(z)[0] if self.kind!='local' else self.encode(z.transpose(1,2)).transpose(1,2).tanh()
        q=self.step(h)
        if self.kind in ('cyclic','local'):mat=q.softmax(-1)[:,:,self.shift]
        else:mat=q.reshape(*x.shape,8,8).softmax(-1)
        # Exact padding mask only. Ordered associative scan of learned distributions.
        mat=torch.where((x!=0)[:,:,None,None],mat,self.unit)
        while mat.shape[1]>1:
            if mat.shape[1]%2:mat=torch.cat([mat,self.unit.expand(len(x),1,8,8)],1)
            mat=mat[:,::2]@mat[:,1::2]
        return mat[:,0,0],self.form(h[torch.arange(len(x)),l-1]).reshape(len(x),2,-1)
@torch.no_grad()
def eval_read(m,ds):
    x,l,t,meta,_=ds
    tic=clock()
    preds=[m(a,b) for a,b in zip(x.split(64),l.split(64))]
    values=torch.cat([r[0] for r in preds]).argmax(1)
    words=torch.cat([r[1] for r in preds]).argmax(-1)
    val=values==t[:,2]-LETTERS[0];form=(words==t[:,:2]).all(1)
    return dict(exact=int((form&val).sum()),value=int(val.sum()),format=int(form.sum()),n=len(x),seconds=clock()-tic,
        bits=(form&val).int().tolist())
def run(seed,kind,dim,staged):
    seedall(seed)
    tr=corpus(6144,seed,[1,2,3]);x,l,t,meta,_=tr
    valid=corpus(384,seed+114,[4])
    m=Reader(kind,dim);init=flat(m);steps=1200
    g=torch.Generator().manual_seed(seed+37)
    idx=torch.randint(len(x),(steps,64),generator=g)
    if staged:
        for j,d in [(0,3),(300,4)]:
            pool=torch.tensor([i for i,r in enumerate(meta) if len(r)<=d])
            idx[j:j+300]=pool[torch.randint(len(pool),(300,64),generator=g)]
    exp=Run(f'reader-{kind}-{int(staged)}-{dim}-{seed}','ODL',seed,params=tally(m),lr=.006,data=digest(x,l,t,idx),arm=kind,staged=staged,dim=dim,steps=steps)
    optimizer=torch.optim.AdamW(m.parameters(),lr=.006)
    curve=[]
    for j,i in enumerate(idx,1):
        pred,w=m(x[i],l[i])
        loss=-pred[torch.arange(len(i)),t[i,2]-LETTERS[0]].clamp_min(1e-9).log().mean()+.2*F.cross_entropy(w.flatten(0,1),t[i,:2].flatten())
        optimizer.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);optimizer.step()
        log(exp.path/'steps.jsonl',dict(step=j,loss=loss.item(),grad=float(gn)))
        if j%300==0:
            limits()
            curve.append([j,eval_read(m,valid)['exact']])
            torch.save(dict(model=m.state_dict(),opt=optimizer.state_dict(),rng=torch.get_rng_state(),plan=idx,step=j,vocab=VOC),exp.path/f'{j}.pt')
    scores={}
    for name,n,shift,depth,plus in [('new_order',768,True,[1,2,3],34),('long',768,False,[5,6],35),('deep',384,True,[32],37),('easy',768,False,[1],38)]:
        scores[name]=eval_read(m,corpus(n,seed+plus,depth,shift))
    save(exp.path/'scores.json',scores)
    r=exp.finish(curve=curve,delta=float((flat(m)-init).norm()),scores={k:{a:b for a,b in v.items() if a!='bits'} for k,v in scores.items()},tokens=int(l[idx].sum()))
    print(exp.path.name,tally(m),curve,[v['exact'] for v in scores.values()],round(r['seconds'],1),flush=True)
if __name__=='__main__':
    for seed in seeds:
        for kind in ['cyclic','local','matrix']:
            for staged in [False,True]:run(seed,kind,48,staged)
