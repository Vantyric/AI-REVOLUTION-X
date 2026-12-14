"""Private-batch scheduler. Real incremental KV at each repeated attention block."""
from rx_v16_prime import *
def step(m,ids,cache=None):
    pos=0 if cache is None else cache[0][0].size(-2)
    assert pos+ids.size(1)<=L
    x=m.E(ids)+m.pos[pos:pos+ids.size(1)];updated=[]
    for j,b in enumerate(list(m.blocks)*2):
        N,l,d=x.size();z=b.norm1(x)
        q,k,v=b.qkv(z).view(N,l,3,4,d//4).permute(2,0,3,1,4)
        if cache is not None:
            assert l==1
            k=torch.cat([cache[j][0],k],2);v=torch.cat([cache[j][1],v],2)
        updated.append((k,v))
        y=F.scaled_dot_product_attention(q,k,v,is_causal=cache is None)
        a=b.out(y.transpose(1,2).reshape(N,l,d))
        g,r=b.gate(z).sigmoid().chunk(2,-1)
        x=x+g*a;x=x+r*b.ff(b.norm2(x))
    return F.linear(m.final(x[:,-1]),m.E.weight),updated
@torch.inference_mode()
def scheduler(m,bank,width,order,cap=32,cancel=None):
    t=clock();seq=[m.prefix(r['q'])for r in bank];out=[[]for r in bank]
    wait=[0.]*len(seq);end=wait.copy();first=wait.copy()
    queue=list(range(len(seq)));active=[]
    if order:queue.sort(key=lambda j:len(seq[j]))
    while queue or active:
        while queue and len(active)<width:
            i=queue.pop(0);wait[i]=clock()-t;active.append(i)
        if cancel in active and len(out[cancel])==1:
            active.remove(cancel);end[cancel]=clock()-t
            if not active:continue
        x=nn.utils.rnn.pad_sequence([torch.tensor(seq[i][-L:]) for i in active],batch_first=True)
        logits=m(x)[torch.arange(len(x)),[min(len(seq[i]),L)-1 for i in active]]
        z=logits.argmax(-1).tolist();tm=clock()-t
        for j,v in list(zip(active,z)):
            if not first[j]:first[j]=tm
            if v<m.eos:out[j].append(v);seq[j].append(v)
            if len(out[j])>=cap or v>=m.eos:end[j]=tm;active.remove(j)
    elapsed=clock()-t
    a=[m.text(v) for v in out]
    return dict(width=width,order=order,time=elapsed,throughput=len(bank)/elapsed,wait=wait,end=end,first=first,p50=float(np.median(end)),p95=float(np.quantile(end,.95)),exact=sum(r['a']==s for r,s in zip(bank,a)),answers=a)
@torch.inference_mode()
def main():
    job=Run('batches','cpu-batch',1601);m=load_prime(read(P/'candidate.json')['path'])
    a=read(C/'valid.json');bank=[a[i]for i in [1,5,9,22,28,32,35,37,44,49,60,63,67,74,80,88]]
    results=[]
    for w in (1,2,4,8,10,16):
        for sort in (False,True):
            r=scheduler(m,bank,w,sort);results.append(r)
            print(w,sort,r['exact'],round(r['throughput'],1))
    interrupted=scheduler(m,bank,10,False,cancel=1)
    same=sum(a==b for j,(a,b)in enumerate(zip(interrupted['answers'],results[8]['answers']))if j!=1)
    # Explicit prefix and byte-identical prefix dictionary scoped only to this run.
    q=m.prefix('Tell me about a');items=[q+encode(' '+w) for w in 'clock compass map scale triangle mirror telescope dictionary square variable shadow function'.split()]
    runs=[]
    for kind in ['none','explicit','graph']:
        laps=[]
        for rep in range(5):
            t=clock();cache={};answers=[]
            if kind=='explicit':_,shared=step(m,torch.tensor([q]))
            for tokens in items:
                if kind=='none':y,_=step(m,torch.tensor([tokens]))
                else:
                    if kind=='graph':
                        prefix=tuple(tokens[:len(q)])
                        if prefix not in cache:cache[prefix]=step(m,torch.tensor([prefix]))[1]
                        shared=cache[prefix]
                    state=shared
                    for v in tokens[len(q):]:y,state=step(m,torch.tensor([[v]]),state)
                answers.append(y)
            laps.append(clock()-t)
        pred=torch.cat(answers)
        if kind=='none':ref=pred
        runs.append(dict(arm=kind,ms=1000*statistics.median(laps),same=int((ref.argmax(-1)==pred.argmax(-1)).sum()),error=float((ref-pred).abs().max())))
    job.finish(rows=results,reuse=runs,cancel_same=same,interrupted=interrupted)
if __name__=='__main__':main()
