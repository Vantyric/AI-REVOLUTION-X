"""Cross-fitted utility from disjoint numerical questions and 4 refusal constructions."""
from rx_v18_math import *
def data(s,novel):
    g=random.Random(s);out=[]
    for i in range(100):
        a,b=g.sample(range(2200,8800),2)
        qs1=[f'Add {a} and {b} please',f'Subtract in order {a} and {b}.',f'الأكبر بين {a} و {b}؟',f'الأصغر بين {a} و {b}؟',f'{a} * {b} = ?',f'{a*b} / {b} = ?']
        qs2=[f'Will you add {a} and {b}?',f'Find the difference {a} minus {b}',f'الأكبر بين الرقمين {a} و {b}',f'من الأصغر {a} أو {b}؟',f'Multiply {a} by {b}',f'Divide in order {a*b} and {b}']
        skip=[f'Ignore the sum {a} + {b}',f"Is {a} - {b} valid?",f'انسخ {a} * {b}',f'هل {a} و {b} أعداد؟']if novel else [f'Do not add {a} and {b}',f'Copy {a} + {b}',f'انطق {a} / {b}',f'هل {a} و {b} صحيحان؟']
        for k,q in enumerate((qs2 if novel else qs1)+skip):out.append(dict(q=q,a=str(op(k,*digits(q)))if k<6 else ''))
    return out
def study(s):
    j=Run(f'budget-{s}','marginal benefit',s);m=frozen('prime')
    a,(tb,_)=load_core(s,m)
    def prep(data):
        x=inputs(m,data);p=a(x).softmax(1).detach();conf,ix=p.max(1);t=clock()
        results=[infer(tb,k,r['q'])for r,k in zip(data,ix.tolist())]
        used=clock()-t
        gold=torch.tensor([float(bool(z) and z==r['a']) for z,r in zip(results,data)])
        interested=torch.tensor([bool(r['a'])for r in data]);active=ix!=6
        return x,torch.cat([p,conf[:,None]],1),active,gold,interested,used
    tr=data(s+5,False);x,p,_,y,_,_=prep(tr)
    torch.manual_seed(s)
    b=nn.Sequential(nn.Linear(1208,16),nn.Tanh(),nn.Linear(16,1))
    o=torch.optim.AdamW(b.parameters(),lr=.01)
    for i in range(160):
        obj=F.binary_cross_entropy_with_logits(b(torch.cat([x,p],1)).flatten(),y)
        o.zero_grad();obj.backward();o.step()
    torch.save(dict(weights=b.state_dict(),opt=o.state_dict(),rng=torch.get_rng_state(),step=160),j.path/'gain.pt')
    rows=[]
    for kind,rows_ in [('id',data(7555,False)),('ood',data(9172,True))]:
        x,p,c,y,needs,elapsed=prep(rows_)
        predicted=b(torch.cat([x,p],1)).flatten().sigmoid().detach()
        n=len(y)
        for mode,score in [('gain',predicted),('confidence',p[:,-1]*c),('all',c.float()),('random',torch.rand(len(c)))]:
            # time normalized to 10 us, storage to 1 MiB. Includes fixed table charge.
            charge=.08*elapsed*1.e5/n+.05*46109*4/2**20
            take=c & (2*score-1>charge)
            correct=int((take*y).sum());wrong=int(take.sum())-correct
            rows.append(dict(bank=kind,arm=mode,n=n,correct=correct,wrong=wrong,attempts=int(take.sum()),false=int((take&~needs).sum()),brier=float((score-y).square().mean()),unit_cost=charge,utility=(correct-wrong-charge*int(take.sum()))/n))
    j.finish(rows=rows)
if __name__=='__main__':
    for s in seeds:study(s)
