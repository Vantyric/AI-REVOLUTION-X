"""Bounded continuation in a new directory. Replay never rewrites its source."""
from rx_v17_lm import *
def equal(x,y):
    if type(x)!=type(y):return False
    if torch.is_tensor(x):return torch.equal(x,y)
    if isinstance(x,dict):return x.keys()==y.keys()and all(equal(x[k],y[k])for k in x)
    if isinstance(x,(tuple,list)):return len(x)==len(y)and all(equal(a,b)for a,b in zip(x,y))
    return x==y
def run(step,stop,label):
    assert (step,stop)==(1536,2048)or (step==2048 and step<stop<=2560)
    assert re.fullmatch('[a-z0-9-]{1,32}',label)
    base=P/'tier2-1701';src=base/f'{step}.pt'
    pin={1536:'20c6f9f54d8c1289b788a2d070c730d540131b618bd6981f69792f97b961b3fd',2048:'97ae42240dee1f2d0cd217ebc7e606e33417830716849ec850f2a4ff7f863281'}
    data=P/'extension/corpus/distinct.json'
    assert sha(data)=='33da222067a31d9f64cd10488218ce274c2df36a47e4f79a8921eec154024a20'
    assert sha(src)==pin[step]
    job=Run('resume-'+label,'late replay' if stop==2048 else 'continued research',1701,step=step,stop=stop,source_digest=pin[step])
    w=torch.load(src,map_location='cpu',weights_only=True)
    assert w['step']==step
    m=load_prime(src);o=opt(m);o.load_state_dict(w['opt'])
    r=random.Random();r.setstate(w['sampler']);starts=w['order']
    stream=[]
    for v in read(data):stream.extend([m.bos]+encode(v['text'])+[m.eos])
    assert sorted(starts)==list(range(0,len(stream)-128,128))
    torch.set_rng_state(w['rng'])
    history=records(base/'train.jsonl')
    for j in range(step+1,stop+1):
        if (j-1)*16%len(starts)+16>len(starts):r.shuffle(starts)
        ix=[starts[i%len(starts)]for i in range((j-1)*16,j*16)]
        v=update(m,o,torch.tensor([stream[i:i+129]for i in ix]),j,'flat',None)
        log(job.path/'train.jsonl',v)
        if stop==2048:assert v==history[j-1]
        if j%32==0:limits()
    dev=loss(m,768)
    state=dict(weights=m.state_dict(),opt=o.state_dict(),rng=torch.get_rng_state(),config=m.config,tokenizer=sha(V/'corpus/tok.json'),step=stop,order=starts,sampler=r.getstate())
    matches={}
    if stop==2048:
        assert sha(base/'2048.pt')==pin[2048]
        target=torch.load(base/'2048.pt',map_location='cpu',weights_only=True)
        matches={k:equal(state[k],target[k])for k in target}
        assert all(matches.values())
    else:torch.save(state,job.path/f'{stop}.pt')
    job.finish(matched=matches,steps=stop-step,dev=dev,approved=False)
    print(matches)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
