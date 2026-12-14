"""Matched iid, paired augmentation, invariance+equivariance on synthetic label shifts."""
from rx_v12_cpu import *
def draw(seed,n,paired,test=False):
    g=torch.Generator().manual_seed(seed)
    rand=lambda m:torch.randint(m,(n,),generator=g)
    x=rand(5);d=rand(8);delta=(torch.arange(n)%2)*(1+rand(2)+(2 if test else 0))
    y=(x+d)%5
    nuisance=torch.where(torch.rand(n,generator=g)<(.0 if test else .96),y,rand(5))
    def view(v,h):return torch.cat([oh(v,5),oh(d,8),oh(h,5)*2],1)
    a=view(x,nuisance)
    if paired:
        u=(x+delta)%5;v=(nuisance+(delta==0)*(1+rand(4)))%5
    else:
        u=rand(5);v=torch.where(torch.rand(n,generator=g)<.96,(u+d)%5,rand(5))
    b=view(u,v)
    y2=(u+d)%5
    if paired:assert ((y2-y)%5==delta).all() and ((nuisance==v)==(delta!=0)).all()
    return a,b,y,y2,delta
def run(arm,seed):
    seedall(seed)
    tr=draw(seed+97,2048,arm!='iid')
    te=draw(seed+791,4096,True,True)
    m=nn.Sequential(nn.Linear(18,64),nn.SiLU(),nn.Linear(64,5))
    ctx=begin(f'causal-{arm}-{seed}',seed,m,.012,digest(*tr,*te),200)
    for i in range(200):
        ids=torch.randint(2048,(64,));a,b,y,z,d=[x[ids] for x in tr]
        h=m(a);k=m(b)
        loss=(F.cross_entropy(h,y)+F.cross_entropy(k,z))/2
        if arm=='consistency':
            desired=h.softmax(1).gather(1,(torch.arange(5)[None]-d[:,None])%5)
            loss=loss+1.5*(k.softmax(1)-desired).square().sum(1).mean()
        tick(ctx,loss,i+1)
    with torch.no_grad():
        a,b,y,z,d=te
        u=m(a).argmax(1);v=m(b).argmax(1)
        joint=(u==y)&(v==z);eq=(v-u)%5==d
        save(ctx[2]/'scores.json',dict(y=y.tolist(),z=z.tolist(),u=u.tolist(),v=v.tolist()))
        scores=dict(accuracy=ok(torch.cat([u==y,v==z])),joint=ok(joint),stable=ok(joint[d==0]),changed=ok(joint[d!=0]),relation=ok(eq))
    finish(ctx,dict(scores=scores,symbols=200*128))
    print(arm,seed,{k:round(v,3) for k,v in scores.items()})
if __name__=='__main__':
    for seed in fit_seeds():
        for arm in sys.argv[1:]:run(arm,seed)
