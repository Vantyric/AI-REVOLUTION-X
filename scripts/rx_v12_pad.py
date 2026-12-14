"""Paired crossover timing with a deterministic end-of-program token mask."""
from rx_v12_core import *
@torch.no_grad()
def compare(seed):
    root=P/f'core-11-{seed}'
    m=Core(True);m.load_state_dict(torch.load(root/'300.pt',weights_only=False)['weights'])
    test=[]
    for l in range(1,9):
        s,c,k=programs(seed+887+l,384,l)
        inputs=torch.cat([c,oh((k+1)%K,K)*3],2)
        test.append((s[:,0],F.pad(inputs,(0,0,0,8-l)),s[:,-1]))
    def loop(adapt):
        results=[]
        for a,v,y in test:
            for i in range(8):
                valid=v[:,i].abs().sum(1)>0
                if adapt and not valid.any():break
                a=torch.where(valid,m(a,v[:,i])[0].argmax(1),a)
            results.append((a,y))
        return results
    baseline=loop(False)
    times=[[],[]]
    for r in range(30):
        for arm in ((0,1) if r%2 else (1,0)):
            tic=time.perf_counter();res=loop(arm);times[arm].append(time.perf_counter()-tic)
            assert all(torch.equal(a,x) for (a,y),(x,_) in zip(res,baseline))
    stats=dict(correct=sum(int((a==y).sum()) for a,y in baseline),n=3072,medians=np.median(times,1).tolist(),seconds=times)
    save(P/f'pad-{seed}.json',stats)
    print(seed,stats['correct'],stats['medians'])
if __name__=='__main__':
    for seed in (1277,1289,1291):compare(seed)
