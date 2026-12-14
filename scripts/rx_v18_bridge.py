"""Post-pilot intervention. One generated slot, copied from the estimated signed state only."""
from rx_v18_bind import *
def train(s):
    j=Run(f'copy-{s}','recurrent numeric bottleneck',s)
    torch.manual_seed(s);m=frozen('prime')
    model=Meaning();model.load_state_dict(torch.load(P/f'binding-{s}/bridge.pt',weights_only=True)['meaning'])
    net=Speak(m);opt=torch.optim.AdamW(net.parameters(),lr=.006)
    def targets(a,b,c):
        return label(a,b,c).replace(str(abs(a)),'#')
    def vec(v,l,f):
        state=states(v.sign(),l,f);state[:,7:]=0
        return state
    t=clock();data=training(s+71,1300)
    v=torch.tensor([r['target'] for r in data]);l=torch.tensor([r['lang']for r in data]);f=torch.randint(2,(len(v),))
    z=vec(v,l,f)
    ids=nn.utils.rnn.pad_sequence([torch.tensor([m.bos]+encode(' '+targets(a,b,c))+[m.eos])for a,b,c in zip(v.tolist(),l.tolist(),f.tolist())],batch_first=True,padding_value=-100)
    trace=[]
    for i in range(300):
        ix=torch.randint(len(v),(32,))
        pred,_=net(ids[ix,:-1].clamp_min(0),z[ix])
        loss=F.cross_entropy(pred.flatten(0,1),ids[ix,1:].flatten())
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
        if i%25==24:trace.append([i+1,loss.item()])
    fit=clock()-t
    torch.save(dict(weights=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),step=300,meaning=sha(P/f'binding-{s}/bridge.pt')),j.path/'slot.pt')
    @torch.no_grad()
    def generate(est,l,f,blank):
        z=vec(est,l,f)
        if blank:z[:,5:]=0
        tok=torch.full((len(z),1),m.bos);h=None;out=[]
        for i in range(21):
            p,h=net(tok,z,h);tok=p.argmax(2);out.append(tok)
        return [m.text(ids[:ids.index(m.eos)]).replace('#',str(abs(k)))if m.eos in ids else ''for k,ids in zip(est.tolist(),torch.cat(out,1).tolist())]
    res=[]
    for ax in ['name','verb']:
        rows=[r for r in read(P/'data/entity.json') if r['axis']==ax]
        x,u,h,y,sign,ix=features_for(m,rows)
        a,b=model(x,h)
        val=y[torch.arange(len(y)),a.argmax(1)]*(1-2*b.argmax(1))
        goal=torch.tensor([r['target']for r in rows])
        for lang in range(3):
            l=torch.full_like(goal,lang);f=torch.arange(len(l))//4%2
            for arm in ['learned','gold','none','random','sign','magnitude','style']:
                v=val;want=goal;fmt=f
                if arm=='gold':v=goal
                if arm=='none':v=val*0
                if arm=='random':v=val[torch.randperm(len(val))]
                if arm=='sign':v=-val;want=-goal
                if arm=='magnitude':v=val+val.sign();want=goal+goal.sign()
                if arm=='style':fmt=1-f
                out=generate(v,l,fmt,arm=='none')
                count=sum(t==label(d,lang,k)for t,d,k in zip(out,want.tolist(),fmt.tolist()))
                res.append(dict(axis=ax,lang=lang,arm=arm,hits=count,n=len(out)))
    j.finish(rows=res,trace=trace,fit=fit,params=sum(p.numel()for p in net.parameters()),distinct=len(set(tuple(x)for x in ids.tolist())))
if __name__=='__main__':
    for s in seeds:train(s)
