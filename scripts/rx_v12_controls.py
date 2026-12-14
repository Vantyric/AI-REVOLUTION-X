"""Secondary controls. Equal information for the auxiliary task, identical interventions for shuffled learning."""
from rx_v12_cpu import *
import rx_v12_fusion as fusion
import rx_v12_causal as causal
class Auxiliary(nn.Module):
    """Shared nonlinear trunk and two outputs. No expert factorization."""
    def __init__(self,arm):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(20,13),nn.SiLU())
        self.head=nn.Linear(13,8);self.route=nn.Linear(13,6)
    def forward(self,x,c,ids=None):
        h=self.trunk(torch.cat([x,c],1))
        return self.head(h),self.route(h)
def shuffled(seed,n,paired,test=False):
    a,b,y,z,d=original(seed,n,True,test)
    if test:return a,b,y,z,d
    o=torch.randperm(n,generator=torch.Generator().manual_seed(seed+119))
    return a,b[o],y,z[o],d
def verify_control():
    # No distributional claim unless the intervention data are exactly the same.
    for s in fit_seeds():
        a,b,y,z,d=original(s+97,2048,True)
        x,u,t,v,e=shuffled(s+97,2048,True)
        assert torch.equal(a,x) and torch.equal(y,t)
        assert sorted(zip(b.tolist(),z.tolist()))==sorted(zip(u.tolist(),v.tolist()))
if __name__=='__main__':
    original=causal.draw
    verify_control()
    fusion.Modular=Auxiliary
    fusion.begin=lambda tag,*a:begin(tag.replace('routed','aux'),*a)
    causal.draw=shuffled
    causal.begin=lambda tag,*a:begin(tag.replace('paired','shuffled'),*a)
    for s in fit_seeds():
        fusion.run('routed',s)
        causal.run('paired',s)
