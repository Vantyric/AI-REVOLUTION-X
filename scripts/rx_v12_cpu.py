"""CPU-only RX-CORE diagnostic infrastructure."""
from rx_v12_data import *
import torch,numpy as np,time,resource,os,subprocess,shutil,sys
import torch.nn as nn
from torch.nn import functional as F
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
def seedall(seed):
    random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
def tally(m):return sum(v.numel() for v in m.parameters())
def flat(m):return torch.cat([x.detach().flatten() for x in m.parameters()])
def digest(*tensors):
    h=hashlib.sha256()
    for x in tensors:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()
def begin(tag,seed,m,lr,dat,steps):
    assert shutil.disk_usage('.').free>20*2**30
    p=P/tag;p.mkdir()
    o=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.001)
    git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    c=dict(git=git,seed=seed,params=tally(m),lr=lr,steps=steps,data=dat,torch=str(torch.__version__),script=sha(sys.argv[0]),common=sha(__file__))
    save(p/'recipe.json',c)
    return (m,o,p,flat(m).clone(),[],time.monotonic(),c)
def tick(ctx,loss,step,save_now=False,extra=None):
    m,o,p,_,logs,t,c=ctx
    o.zero_grad(set_to_none=True);loss.backward()
    g=nn.utils.clip_grad_norm_(m.parameters(),3.,error_if_nonfinite=True)
    o.step()
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>2*2**30 or time.monotonic()-t>900:raise RuntimeError('CPU budget')
    logs.append([step,float(loss.detach()),float(g)])
    if save_now or step in [c['steps']//2,c['steps']]:
        with (p/f'{step}.pt').open('xb') as f:
            torch.save(dict(weights=m.state_dict(),opt=o.state_dict(),torch_rng=torch.get_rng_state(),py_rng=random.getstate(),numpy_rng=np.random.get_state(),step=step,extra=extra),f)
def finish(ctx,stats):
    m,o,p,start,logs,t,c=ctx
    save(p/'events.json',logs)
    r=dict(**c,delta=float((flat(m)-start).norm()),seconds=time.monotonic()-t,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          loss_first=logs[0][1],loss_last=logs[-1][1],grad_mean=float(np.mean([l[2] for l in logs])),clipped=sum(l[2]>3 for l in logs),**stats)
    save(p/'result.json',r)
    return r
def oh(x,n):return F.one_hot(x.long(),n).float()
def ok(x):return float(x.float().mean())
def fit_seeds():return [1207,1219,1241]

