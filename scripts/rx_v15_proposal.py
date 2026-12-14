"""Select exactly one approved operation by enum. No model supplied code or hyperparameters."""
from rx_v15_skills import *
def select(text):
    name=text.strip().lower()
    return name if name in skills else None
def test():
    job=Run('proposal','bounded-goal',1571)
    accepted=[]
    for name in '49':
        out=next(r for r in records(P/(name+'-extra/output.jsonl')) if r['id']=='open6')
        k=select(out['text'])
        if k is not None:accepted.append((name,k))
    if not accepted:job.finish(accepted=[],approved=False);return
    model,k=accepted[0];i=skills.index(k)
    X,probe=sample(1571);x=X[i];Y=truth(i,x)
    w=np.zeros(10);pc=np.eye(10)*1e6;t=clock()
    def hits():return int((np.rint(features(probe)@w)==truth(i,probe)).sum())
    base=hits()
    for a,b in zip(features(x),Y):
        gain=pc@a/(1+a@pc@a);w+=gain*(b-a@w);pc-=np.outer(gain,a@pc)
    assert np.isfinite(w).all()
    dt=clock()-t
    np.savez(job.path/'state.npz',w=w,P=pc,x=x,y=Y,seed=1571)
    job.finish(accepted=accepted,selected=model,skill=k,before=base,after=hits(),update_s=dt,steps=64,approved=False)
if __name__=='__main__':test()
