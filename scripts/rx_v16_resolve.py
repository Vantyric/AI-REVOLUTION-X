"""Counterfactual fixes. Ternary coefficients after regression, bottleneck bridge."""
from rx_v16_common import *
import rx_v16_bridge as bridge,rx_v16_binding as binding
from rx_v12_cpu import torch,nn,F,tally,seedall
def harden(s):
    job=Run(f'harden-{s}','N13',s)
    m=binding.Slot('placed')
    m.load_state_dict(torch.load(P/f'role-placed-{s}/final.pt',map_location='cpu',weights_only=True)['weights'])
    rows=[]
    with torch.no_grad():
        for k,name in enumerate(['normal','digits','depth','invert','noisy']):
            x,z,y=binding.pack(binding.corpus(s+70+k,384,name),'placed')
            v=m.e(x);q=v[:,-1:].expand(-1,x.shape[1],-1)
            h=m.conv(F.pad(v.transpose(1,2),(2,0))).transpose(1,2)
            a=m.w(torch.cat([h,q],-1)).squeeze(-1)
            for arm,alpha in [('plain',a),('nearest',a.round()),('ternary',a.round().clamp(-1,1))]:
                valid=(x[:,3:]>0).all(1)&(((alpha-a).abs()*(z!=0)).amax(-1)<.2)
                ok=((z*alpha).sum(1).round()==y)
                rows.append(dict(arm=arm,shift=name,n=len(x),exact=int(ok.sum()),coverage=int(valid.sum()),trusted=int((ok&valid).sum())))
    job.finish(rows=rows)
def small(s,mode):
    seedall(s);job=Run(f'context-{mode}-{s}','N14',s)
    m=bridge.Bridge('joint')
    X,Y,A,_=bridge.data(s,768,'train')
    # Remove the shortcut from option magnitudes to answer tokens. Soft context remains.
    with torch.no_grad():
        m.quant.weight.zero_();m.quant.weight.requires_grad_(False)
        if mode=='ls':
            for j in range(6):
                q=X[:,0]==j;m.w[j].copy_(torch.linalg.lstsq(X[q,1:].float(),Y[q].float()).solution)
            m.w.requires_grad_(False)
    opt=torch.optim.Adam(m.parameters(),lr=.012);seen=0
    for step in range(500):
        r=torch.randint(len(X),(48,));p,z=m(X[r],A[r])
        l=F.cross_entropy(p.transpose(1,2),A[r],ignore_index=0)
        if mode=='joint':l=l+.1*F.mse_loss(z,Y[r].float())
        seen+=int((A[r]!=0).sum());opt.zero_grad();l.backward();opt.step()
    rows=[]
    with torch.no_grad():
        for shift in ('pairs','number','syntax'):
            x,y,a,q=bridge.data(s+3,300,shift)
            p,z=m(x)
            rows.append(dict(shift=shift,hits=int(((p==a)|(a==0)).all(1).sum()),value=int((z.round()==y).sum())))
    torch.save(dict(m=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state()),job.path/'weights.pt')
    job.finish(rows=rows,tokens=seen)
if __name__=='__main__':
    for s in seeds:
        harden(s)
        for mode in ['ls','joint','latent']:small(s,mode)
