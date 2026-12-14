from rx_v18_math import frozen,protected,keep,answers,torch,F,nn
from rx_v17_shield import prepare,batch,Rank
from rx_v19_common import *
def train(mode):
 j=Run('shield-'+mode,'continual',1901)
 m=frozen('B' if mode=='prose'else 'prime')
 teacher=frozen('prime').requires_grad_(False)
 torch.manual_seed(1901);g=random.Random(1901)
 if mode=='rank':
    m.requires_grad_(False)
    for l in m.blocks:l.out=Rank(l.out)
 weights=[p for p in m.parameters()if p.requires_grad]
 o=torch.optim.AdamW(weights,lr=.0001 if mode=='rank'else .000003)
 bank=[dict(q=q,a=a)for q,a in read('cognition/train.json')]
 dev=[dict(q=q,a=a)for q,a in read('cognition/dev.json')]
 trace=[];base=read(S/'measure/parent.json');before=answers(m,dev,48)
 for i in range(1,33):
    sample=g.choices(bank,k=16)
    if mode in ('replay','kl'):sample[12:]=g.choices([r for r in read(V/'corpus/train.json')if r['q']],k=4)
    x,y=batch([prepare(m,r)for r in sample])
    if mode=='whole':y[:,:-1]=torch.where((x[:,1:]!=0)&(y[:,:-1]==-100),x[:,1:],y[:,:-1])
    m.train();z=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten())
    if mode=='kl':
        with torch.no_grad():p=teacher(x[-4:]).softmax(-1)
        loss=loss+3*F.kl_div(z[-4:].log_softmax(-1),p,reduction='none').sum(-1).mean()
    o.zero_grad();loss.backward();o.step()
    if i in [1,4,8,16,32]:
        m.eval();flags=keep(m);lost=[k for k,(a,b)in enumerate(zip(base,flags))if a>b]
        pred=answers(m,dev,48)
        trace.append(dict(step=i,loss=loss.item(),old=sum(flags),lost=len(lost),direct=sum(k>=314 for k in lost),new=sum(r['a']==s for r,s in zip(dev,pred))))
        torch.save(dict(weights=m.state_dict(),step=i,opt=o.state_dict(),rng=torch.get_rng_state(),sampler=g.getstate()),j.path/f'{i}.pt')
        if lost:break
 j.finish(before=sum(r['a']==s for r,s in zip(dev,before)),trace=trace)
if __name__=='__main__':
 for k in ['answer','whole','replay','kl','rank','prose']:train(k)

