"""One shared terminal FFN. Same parent, ~104k additional parameters; no explicit operator."""
from rx_v18_math import *
def run(s):
    j=Run(f'dense-{s}','monolithic extension',s)
    torch.manual_seed(s)
    m=frozen('prime').requires_grad_(False)
    m.__class__=Aug;m.arm='C';m.path=nn.Sequential(nn.Linear(176,295,bias=False),nn.GELU(),nn.Linear(295,176,bias=False))
    nn.init.zeros_(m.path[-1].weight)
    w=list(m.path.parameters());o=torch.optim.AdamW(w,lr=.002)
    mix,x=getmix(s,25)
    save(j.path/'order.json',mix)
    t=clock()
    for i,v in enumerate(x.split(16),1):
        o.zero_grad();pred=m(v[:,:-1]);loss=F.cross_entropy(pred.flatten(0,1),v[:,1:].flatten())
        loss.backward();nn.utils.clip_grad_norm_(w,1.);o.step()
        log(j.path/'train.jsonl',dict(step=i,targets=i*2048,nll=loss.item()))
    dt=clock()-t
    torch.save(dict(weights=m.path.state_dict(),opt=o.state_dict(),rng=torch.get_rng_state(),step=32,parent=sha(D/'2560.pt')),j.path/'dense.pt')
    j.finish(params=sum(p.numel()for p in m.parameters()),trainable=sum(p.numel()for p in w),targets=65536,train_s=dt,**assess(j,m))
if __name__=='__main__':
    for s in seeds:run(s)
