"""Isolate target, text-byte and wall clock controls on training-only local BPE."""
from rx_v18_expand import *
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
def tokenize(t,path,job):
    train=read(P/'data/train.json')
    slices={l:[r['q'] for r in train if r['lang']==l][:300]for l in ['ar','iq','en']}
    slices['new']=[x['q']for x in read(P/'data/entity.json')][:256]
    slices['digits']=[str(i*19375+8)for i in range(256)]
    slices['code']=[r['q']for r in train if r['family']=='code']
    stats=[]
    for k,ss in slices.items():
        now=clock();ids=t.encode_batch(ss);dt=clock()-now
        assert all(t.decode(z.ids)==s for s,z in zip(ss,ids))
        stats.append(dict(key=k,rows=len(ss),bytes=sum(len(s.encode())for s in ss),chars=sum(map(len,ss)),words=sum(len(s.split())for s in ss),numeric_groups=sum(len(re.findall(r'\d+|\D',s))for s in ss),tokens=sum(len(z.ids)for z in ids),seconds=dt))
    return stats
def data():
    job=Run('vocab','tokenizer',1801)
    group=[r['text']for r in read(S/'corpus/train.json')]+[r['q']+' '+r['a'] for r in read(P/'data/train.json')]
    stats={}
    for n in (768,2048,4096,8192):
        t=Tokenizer(models.BPE());t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);t.decoder=decoders.ByteLevel()
        t.train_from_iterator(group,trainer=trainers.BpeTrainer(vocab_size=n,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),min_frequency=2,show_progress=False))
        assert t.get_vocab_size()==n
        path=job.path/f'tok-{n}.json';t.save(str(path))
        stats[n]=dict(rows=tokenize(t,path,job),sha=sha(path))
    live=Tokenizer.from_file(str(V/'corpus/tok.json'))
    stats['legacy']=dict(rows=tokenize(live,None,job),sha=sha(V/'corpus/tok.json'))
    job.finish(stats=stats)
def code(size):
    return Tokenizer.from_file(str(P/f'vocab/tok-{size}.json'))
def stream(t,n,rows):
    ids=[n+1]
    for s in rows:ids.extend(t.encode(s).ids+[n])
    return ids
def blocks(ids):
    return nn.utils.rnn.pad_sequence([torch.tensor(ids[i:i+129])for i in range(0,len(ids)-1,128)],batch_first=True,padding_value=-100)
@torch.no_grad()
def grade(m,val,nbytes):
    m.eval();tot=0
    for v in val.split(12):
        z=m(v[:,:-1].clamp_min(0),1)
        tot+=float(F.cross_entropy(z.flatten(0,1),v[:,1:].flatten(),reduction='sum'))
    return tot/(nbytes*math.log(2))
def trial(n,w,d,k,s):
    job=Run(f'scale-{k}-{n}-{w}-{d}-{s}','capacity',s,vocab=n,width=w,depth=d,control=k)
    torch.manual_seed(s);g=random.Random(s);t=code(n)
    rows=[r['text']for r in read(S/'corpus/train.json')];g.shuffle(rows)
    test=[r['text']for r in read(S/'corpus/dev.json')][:14]
    nb=sum(len(a.encode())for a in test)
    val=blocks(stream(t,n,test))
    src=rows[:24] if k=='bytes' else rows[:170]
    ids=stream(t,n,src)
    if k=='tokens':assert len(ids)>65536;ids=ids[:65537]
    tr=blocks(ids)
    m=Prime('prime',w,d);m.E=nn.Embedding(n+2,w);nn.init.normal_(m.E.weight,std=.025)
    o=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.02,betas=(.9,.98))
    measured=0;seen=0;curve=[];steps=0
    def checkpoint():
        curve.append(dict(targets=seen,seconds=measured,bpb=grade(m,val,nb),**limits()))
    checkpoint()
    for i,x in enumerate(tr.split(8)):
        m.train();start=clock()
        for g0 in o.param_groups:g0['lr']=.001*min(1,(i+1)/10)
        o.zero_grad();y=x[:,1:];pred=m(x[:,:-1].clamp_min(0),1)
        loss=F.cross_entropy(pred.flatten(0,1),y.flatten())
        loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step()
        measured+=clock()-start;steps=i+1;seen+=int((y!=-100).sum())
        log(job.path/'train.jsonl',dict(step=steps,targets=seen,nll=loss.item(),seconds=measured))
        if steps in (16,32):checkpoint()
        if k=='clock'and measured>=1.7:break
    checkpoint()
    torch.save(dict(model=m.state_dict(),opt=o.state_dict(),rng=torch.get_rng_state(),sampler=g.getstate(),config=m.config,rounds=1,tokenizer=sha(P/f'vocab/tok-{n}.json'),step=steps),job.path/'last.pt')
    with torch.no_grad():
        testx=val[:1,:20].clamp_min(0);t1=clock()
        for _ in range(32):testx=torch.cat([testx,m(testx,1)[:,-1].argmax(-1,keepdim=True)],1)
        gen=clock()-t1
    total=sum(p.numel()for p in m.parameters())
    job.finish(curve=curve,params=total,targets=seen,steps=steps,train_s=measured,input_bytes=sum(len(x.encode())for x in src)if k=='bytes'else None,decode32=gen,bpb=curve[-1]['bpb'],approved=False)
    print(k,n,w,d,s,total,seen,round(measured,2),round(curve[-1]['bpb'],3))
if __name__=='__main__':
    for mode in sys.argv[1:]:
        if mode=='data':data()
        if mode=='grid':
            for k in ['tokens','bytes','clock']:
                for n in [768,2048,4096,8192]:trial(n,128,3,k,1801)
        if mode=='size':
            for w,d in [(176,3),(256,5),(304,6),(384,7),(512,7)]:trial(768,w,d,'tokens',1801)
        if mode=='repeat':
            for s in seeds[1:]:
                for n in [768,4096,8192]:trial(n,128,3,'tokens',s)
        if mode=='matched':
            for n,w in [(2048,156),(4096,132),(8192,96)]:trial(n,w,3,'tokens',1801)
