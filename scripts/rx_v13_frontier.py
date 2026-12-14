"""Redesign after the hard constraint rejects useful steps. Keep a costed frontier on anchors."""
from rx_v13_geometry import *
def variant(seed,scale,arm,lengths=None):
    tr,m=warm(seed);test=data(seed+3001,1024);X,Y=data(seed+999,96)
    X=X[:4];Y=Y[:4];init=flat(m)
    run=Run(f'frontier-{arm}-{scale}-{seed}','ODL',seed,params=tally(m),steps=96,lr=.02,data=digest(*tr,X,Y,*test))
    opt=torch.optim.AdamW(m.parameters(),lr=.02)
    plan=torch.randint(640,(96,64));dirs=torch.randint(4,(96,32))
    with torch.no_grad():
        sign=2*Y-1
        orig=(m(X).reshape(4,-1)*sign>0).float()
    budget=torch.tensor([.012,.024,.024,.024])*scale
    penalty=torch.ones(4)*.2;events=[]
    def deficit():
        # Smooth estimate of eroded margin on originally correct cases only.
        cur=sign*m(X).reshape(4,-1)
        return (torch.sigmoid(-4*cur)*orig).mean(1)
    base=deficit().detach()
    for j,idx in enumerate(plan):
        before=flat(m)
        a,b=tr[0][4,idx],tr[1][4,idx]
        loss=bce(m,a,b)
        if arm in ['active','equal']:
            # Stabilize gradients with matched replay, try several actual parameter steps.
            loss=.5*loss+.5*bce(m,tr[0][dirs[j],idx[:32]],tr[1][dirs[j],idx[:32]])
        opt.zero_grad();loss.backward();opt.step();delta=flat(m)-before
        if arm=='active':
            now=deficit().detach()-base
            penalty=(penalty+.9*(now-budget)).clamp(.1,8)
            influence=grad(m,(penalty*deficit()).sum())
            correction=influence/influence.norm().clamp_min(1e-8)
            r=delta.norm()
            choices=[delta]+[(delta-r*w*correction)*size for w in [.15,.45,.85,1.4] for size in [1.,.5,.2]]
            with torch.no_grad():
                def utility():
                    risk=deficit()-base
                    return -float(bce(m,a,b)+torch.sum(penalty*torch.relu(risk-budget)))
                scores=[]
                for move in choices:
                    install(m,before+move);scores.append(utility())
                selected=int(np.argmax(scores));install(m,before+choices[selected])
        else:
            selected=-1;install(m,before+delta*lengths[j]/delta.norm().clamp_min(1e-8))
        lossvec=(deficit().detach()-base)
        events.append(dict(step=j+1,chosen=selected,length=float((flat(m)-before).norm()),penalty=penalty.tolist(),risk=lossvec.tolist(),over=int((lossvec>budget).sum()),loss=loss.item()))
        if j in [47,95]:
            torch.save(dict(weights=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),plan=plan,dirs=dirs,penalty=penalty,step=j+1),run.path/f'{j+1}.pt')
    save(run.path/'events.json',events)
    scores=measure(m,test)
    run.finish(old=mean(scores[:4]),new=scores[4],scores=scores,active=sum(e['chosen']>0 for e in events),violations=sum(e['over']>0 for e in events),
        path_length=sum(e['length'] for e in events),delta=float((flat(m)-init).norm()))
    print(run.path.name,round(mean(scores[:4]),4),round(scores[4],4),flush=True)
    return [e['length'] for e in events]
if __name__=='__main__':
    for s in seeds:
        for scale in [1,3]:
            d=variant(s,scale,'active')
            variant(s,scale,'equal',d)
