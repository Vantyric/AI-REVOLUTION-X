"""Measured state continuation, visit-specific KV and simultaneous arrival benchmark."""
from rx_v18_math import *
from rx_v17_queue import LocalPrime,Scheduler,Request
def step(m,seq,kv):
    reset=not kv or kv[0][0].size(-2)>=128
    if reset:kv.clear()
    pos=0 if reset else kv[0][0].size(-2)
    x=torch.tensor([seq[-128:] if reset else seq[-1:]])
    h=m.E(x)+m.pos[pos:pos+x.size(1)]
    for i in range(6):
        u=m.blocks[i%3];n=u.norm1(h)
        q,k,v=u.qkv(n).view(1,-1,3,4,44).permute(2,0,3,1,4)
        if reset:kv.append((k,v))
        else:
            k,v=(torch.cat((a,b),dim=2)for a,b in zip(kv[i],(k,v)))
            kv[i]=k,v
        ctx=F.scaled_dot_product_attention(q,k,v,is_causal=reset)
        g,r=u.gate(n).sigmoid().chunk(2,-1)
        h=h+g*u.out(ctx.transpose(1,2).reshape(1,-1,176))
        h=h+r*u.ff(u.norm2(h))
    return F.linear(m.final(h[0,-1]),m.E.weight)
def reply(m,q,cap,policy):
    t=clock();seq=m.prefix(q);out=[];kv=[];depth=0
    for i in range(cap):
        if policy=='kv':z=step(m,seq,kv);depth+=2
        else:
            x=torch.tensor([seq[-128:]])
            if policy=='base':z=m(x)[0,-1];depth+=2
            else:
                h=m.states(x,1);z=F.linear(m.final(h[0,-1]),m.E.weight);depth+=1
                if z.softmax(-1).max()<=.85:
                    if policy=='repeat':z=m(x)[0,-1];depth+=2
                    else:
                        for u in m.blocks:h=u(h)
                        z=F.linear(m.final(h[0,-1]),m.E.weight);depth+=1
        k=int(z.argmax())
        if not i:tt=clock()-t
        if k>=m.eos:break
        seq.append(k);out.append(k)
    return m.text(out),depth,tt,clock()-t,sum(x.numel()*x.element_size()for p in kv for x in p)
@torch.inference_mode()
def perf():
    j=Run('continuation','exact and adaptive',1801)
    m=frozen('prime');bank=protected();base=read(S/'measure/parent.json')
    results=[];answers_={}
    for arm in ['base','kv','repeat','continue']:
        z=[reply(m,r['q'],64 if i<90 else 32,arm)for i,r in enumerate(bank)]
        ans,d,first,elapsed,bs=zip(*z);answers_[arm]=ans
        flags=[int(r['a']==v)for r,v in zip(bank,ans)]
        results.append(dict(arm=arm,hits=sum(flags),lost=sum(a>b for a,b in zip(base,flags)),differences=sum(a!=b for a,b in zip(answers_['base'],ans)),passes=sum(d),ttft=np.percentile(first,[50,95]).tolist(),p=np.percentile(elapsed,[50,95]).tolist(),seconds=sum(elapsed),cache=max(bs),**limits()))
    j.finish(rows=results,same_continue=answers_['repeat']==answers_['continue'])
def batch():
    j=Run('parallel','live independent scheduler',1801)
    lp=LocalPrime();bank=protected()[:90:6]+pil()[::25]
    results=[]
    for rep in range(5):
        widths=[1,2,4,8,10,16];random.Random(1801+rep).shuffle(widths)
        for w in widths+([10]if rep==4 else []):
            cancel=len(results)==30
            t=clock();srv=Scheduler(lp,w);rs=[Request(lp.model,r['q'],cap=32)for r in bank]
            for r in rs:srv.queue.put_nowait(r)
            srv.tick()
            if cancel:rs[0].cancel.set()
            while srv.active or not srv.queue.empty():srv.tick()
            elapsed=clock()-t
            an=[r.prev for r in rs]
            if not results:ref=an
            if cancel:
                same=sum(a==b for a,b in zip(ref[1:],an[1:]));break
            ends=[e['done']['seconds']for r in rs for e in r.events.queue if 'done'in e]
            results.append(dict(rep=rep,w=w,hits=sum(r['a']==a for r,a in zip(bank,an)if r['a']),seconds=elapsed,n=len(an),rate=len(an)/elapsed,same=an==ref,p=np.percentile(ends,[50,95]).tolist(),ttft=np.percentile([r.first for r in rs],[50,95]).tolist(),**limits()))
    j.finish(rows=results,cancel=same,others=len(rs)-1)
if __name__=='__main__':perf();batch()
