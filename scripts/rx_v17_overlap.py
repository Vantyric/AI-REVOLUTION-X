"""Count unique predicted positions, including boundaries, independently of repeated passes."""
from rx_v17_lm import *
def main():
    job=Run('exposure','audit',1701)
    a=read(C/'train.json');b=read(P/'extension/corpus/distinct.json');held=read(C/'held.json')
    def vec(rows):
        freqs=[];tokfreq=[]
        for r in rows:
            ids=encode(r['text'])
            freqs.append(len(ids))
            tokfreq.append(np.bincount(ids,minlength=768))
        return np.array(tokfreq),np.array(freqs)
    X,n=vec(a);Y,t=vec(b);Z,_=vec(held)
    unique_a=int(((n+1)//128).sum()*128)
    assert len(pool(768,'train')[0])*128==unique_a
    expected=read(P/'tier2-1701/result.json')['tokens_once']
    assert expected==int(t.sum()+2*len(t))
    # Replay *indices* including the partial end of an epoch.
    g=random.Random(1701);blocks=list(range(0,expected-128,128));g.shuffle(blocks)
    counts=collections.Counter()
    for i in range(2048):
        if i*16%len(blocks)+16>len(blocks):g.shuffle(blocks)
        counts.update(blocks[k%len(blocks)] for k in range(i*16,i*16+16))
    assert sum(counts.values())==32768
    saved=torch.load(P/'tier2-1701/2048.pt',weights_only=True,map_location='cpu')
    assert saved['order']==blocks and g.getstate()==saved['sampler']
    train=np.concatenate([X,Y]);idf=np.log((len(train)+1)/((train>0).sum(0)+1))+1
    E=parent(1024).E.weight[:768].detach().numpy()
    def unit(q):return q/np.linalg.norm(q,axis=1,keepdims=True).clip(1e-10)
    similarities=[]
    for label,proj in [('bpe',None),('embedding',E)]:
        U=train*idf;H=Z*idf
        if proj is not None:U=U@proj;H=H@proj
        metric=(unit(H)@unit(U).T).max(1)
        similarities.append(dict(method=label,median=float(np.median(metric)),peak=float(metric.max()),over95=int((metric>.95).sum())))
    job.finish(sources=[dict(phase='A',docs=len(a),available=int(n.sum()),positions=unique_a,targets=512*2048),
        dict(phase='B',docs=len(b),available=int(t.sum()),positions=128*len(counts),targets=2048*2048)],similarities=similarities)
if __name__=='__main__':main()
