"""Sequential local adaptation. Four bounded tasks, validation-gated staged heads."""
from rx_v12_cpu import *
from rx_v12_fusion import ops,programs,D,W
import copy
T=4
def bank(seed):
    # Fresh observations per task. No task or skill ID available at inference except oracle.
    rng=torch.Generator().manual_seed(seed)
    proto=torch.randn(T,W,generator=torch.Generator().manual_seed(999))
    return [(oh(torch.arange(512)%D,D),proto[j]+.80*torch.randn(512,W,generator=rng),ops[j,torch.arange(512)%D],torch.full((512,),j)) for j in range(T)]
class Memory(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.single=arm in ('sequential','replay')
        if self.single:self.body=nn.Sequential(nn.Linear(D+W,16),nn.SiLU(),nn.Linear(16,D))
        else:
            self.heads=nn.ModuleList([nn.Linear(D,D,bias=False) for j in range(T)])
            self.gates=nn.ModuleList([nn.Linear(W,1) for j in range(T)])
    def forward(self,x,c,y,d,stage):
        if self.single:return self.body(torch.cat([x,c],1)),None
        g=torch.cat([f(c) for f in self.gates[:stage+1]],1)
        q=d.clamp_max(stage) if self.arm=='isolated' else g.argmax(1)
        z=torch.stack([f(x) for f in self.heads[:stage+1]],1)
        return z[torch.arange(len(x)),q],g
@torch.no_grad()
def evaluate(m,test,stage):
    reports=[];raw=[];route=[]
    for j,b in enumerate(test):
        z,g=m(*b,stage)
        correct=z.argmax(1)==b[2];reports.append(ok(correct));raw.append(correct.int().tolist())
        if g is not None:route.append(ok(g.argmax(1)==j))
    return reports,raw,route
def run(arm,seed):
    seedall(seed)
    tr,val,te=[bank(seed+i) for i in [0,1000,2000]]
    m=Memory(arm);ctx=begin(f'dual-{arm}-{seed}',seed,m,.05,digest(*[x for task in tr+val+te for x in task]),240)
    start=evaluate(m,te,0)[0]
    matrix=[];records=[];speed=[];accepted=[];storage=[]
    active=0
    for j in range(T):
        prior=evaluate(m,val,active)[0][:j]
        # Temporary learner is always isolated until the retention decision.
        if arm=='dual':
            trial=copy.deepcopy(m)
            for i in range(j):
                for f in (trial.heads[i],trial.gates[i]):f.requires_grad_(False)
            ctx=(trial,torch.optim.AdamW(filter(lambda p:p.requires_grad,trial.parameters()),lr=.05,weight_decay=.001),*ctx[2:])
        else:trial=m
        hit=None
        for t in range(60):
            replay=arm in ('replay','routed','dual') and j>0
            a=torch.randint(512,(64,));which=torch.full((64,),j)
            if replay:which[:32]=torch.randint(j,(32,))
            batch=[torch.stack(k)[which,a] for k in zip(*tr)]
            x,c,y,d=batch
            if trial.single:z,g=trial(*batch,j)
            else:
                g=torch.cat([f(c) for f in trial.gates[:j+1]],1)
                z=torch.stack([f(x) for f in trial.heads[:j+1]],1)[torch.arange(len(x)),d]
            loss=F.cross_entropy(z,y)
            if arm in ('dual','routed'):loss=loss+F.cross_entropy(g,d)
            tick(ctx,loss,60*j+t+1,t==59,dict(active=active,prior=prior,stage=j))
            if (t+1)%5==0 and hit is None and evaluate(trial,val,j)[0][j]>=.95:hit=t+1
        after=evaluate(trial,val,j)[0]
        passed=arm!='dual' or (after[j]>=.95 and all(b>=a for a,b in zip(prior,after)))
        if passed:
            if arm=='dual':m.load_state_dict(trial.state_dict())
            active=j
        elif arm=='dual':
            # No promotion after a gap in the contiguous skill bank.
            torch.save(m.state_dict(),ctx[2]/f'preserved-{j}.pt')
        if arm=='dual':
            torch.save(m.state_dict(),ctx[2]/f'bank-{j}.pt')
        result,raw,routes=evaluate(m,te,active)
        matrix.append(result);accepted.append(passed);speed.append(hit)
        records.append(dict(raw=raw,route=routes,validation=after,previous=prior))
        storage.append(tally(m) if m.single else (active+1)*(D*D+W+1))
        if not passed:break
    e=len(matrix)
    forward=[matrix[i-1][i]-start[i] for i in range(1,e)]
    back=[matrix[-1][i]-matrix[i][i] for i in range(e-1)]
    forget=[max(a[i] for a in matrix[i:])-matrix[-1][i] for i in range(e-1)]
    with torch.no_grad():
        tic=time.perf_counter()
        for _ in range(100):m(*te[0],active)
        latency=(time.perf_counter()-tic)/100
    save(ctx[2]/'scores.json',records)
    ctx=(m,*ctx[1:])
    mean=lambda a:float(np.mean(a)) if a else None
    stats=dict(start=start,matrix=matrix,admitted=accepted,steps_to_95=speed,active_params=storage,seconds512=latency,
       fwt=mean(forward),bwt=mean(back),forget=mean(forget),accuracy=mean(matrix[-1]),router=mean(routes) if arm in ['routed','dual'] else None,
       symbols=e*60*64,completed=e)
    finish(ctx,stats)
    print(arm,seed,e,round(stats['accuracy'],4),stats['forget'],stats['router'],speed,accepted,flush=True)
if __name__=='__main__':
    for seed in fit_seeds():
        for arm in sys.argv[1:]:run(arm,seed)
