"""Recompute on identical full UTF-8 articles. Includes EOS once, no padded targets."""
from rx_v17_measure import *
@torch.inference_mode()
def evaluate(m,size,rounds,docs):
    seq=[];idx=[];idxloss=np.zeros(len(docs))
    for i,r in enumerate(docs):
        ids=[size+1]+tok(size).encode(r['text']).ids+[size]
        for j in range(0,len(ids)-1,128):
            idx.append(i);seq.append(torch.tensor(ids[j:j+129]))
    for j in range(0,len(seq),16):
        x=nn.utils.rnn.pad_sequence(seq[j:j+16],batch_first=True,padding_value=-100)
        y=m(x[:,:-1].clamp_min(0),rounds)
        score=F.cross_entropy(y.flatten(0,1),x[:,1:].flatten(),reduction='none')
        np.add.at(idxloss,idx[j:j+16],score.reshape(len(x),-1).sum(1).numpy()/math.log(2))
    return idxloss
def audit():
    job=Run('documents','byte audit',1701)
    docs=read(C/'held.json')
    sizes=np.array([len(r['text'].encode()) for r in docs])
    rng=np.random.default_rng(1701);ix=rng.integers(len(sizes),size=(10000,len(sizes)))
    arms=[('original',D/'2560.pt',768,None),('early',D/'1024.pt',768,None),('A',Path(read(P/'prose.json')['path']),768,None)]
    for s in seeds:
        for k in ['shared','fresh','b4']:
            a=P/f'lm-{k}-init-{s}';r=records(a/'curve.jsonl')[-1]
            assert r['step']==128 and sha(a/'128.pt')==r['sha']
            arms.append((a.name,a/'128.pt',r['size'],r['rounds']))
        arms.append((f'tier2-{s}',P/f'tier2-{s}/512.pt',768,None))
    arms.append(('B',P/'tier2-1701/2048.pt',768,None))
    rows=[]
    for k,p,size,rounds in arms:
        m=restore(p)if k.startswith('lm')else load_prime(p)
        bits=evaluate(m,size,rounds,docs)
        draws=bits[ix].sum(1)/sizes[ix].sum(1)
        if k=='early':early=draws
        if k=='A':level=draws
        rows.append(dict(name=k,path=str(p),sha=sha(p),bpb=float(bits.sum()/sizes.sum()),bits=bits.tolist(),
          interval=np.quantile(draws,[.025,.975]).tolist(),delta_early=np.quantile(draws-early,[.025,.975]).tolist() if k!='original'else None,
          delta_A=np.quantile(draws-level,[.025,.975]).tolist() if k=='B'else None))
        print(k,rows[-1]['bpb'])
    job.finish(rows=rows,n=len(docs),sizes=sizes.tolist())
if __name__=='__main__':audit()
