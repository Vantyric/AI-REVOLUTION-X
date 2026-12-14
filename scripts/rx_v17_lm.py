"""Controlled independent pretraining with deterministic stream and optimizer restore."""
from rx_v16_prime import Prime,torch,nn,F,encode,decode,load_prime
from rx_v17_data import *
from functools import lru_cache
B,L=16,128
D=V/'lm-prime-176-3-bpe-1601'
@lru_cache(None)
def tok(size):
    return Tokenizer.from_file(str(V/'corpus/tok.json' if size==768 else C/f'tok{size}.json'))
def parent(step):
    p=D/f'{step}.pt'
    if sha(p)!={1024:'59021e97e9575f48d07c1591a5907a78bbfb65478f918cd94b6b7b336e76793e',2560:'f77dfec5dec8b627a3dbe5056a837be274be69a07657c66ce950f311153cc169'}[step]:raise ValueError()
    return load_prime(p)
def build(kind):
    if kind in ('1024','2560'):return parent(int(kind)),768
    if kind=='3520':return load_prime(V/'lm-prime-256-5-bpe-1601/1024.pt'),768
    arch,w,n,size={
        'fresh':('prime',176,3,768),'wide':('prime',304,6,768),'plain':('transformer',176,3,768),
        'gru':('gru',220,3,768),'twin':('transformer',128,6,768),
        'b2':('prime',156,3,2048),'b4':('prime',132,3,4096),
        'shared':('prime',176,3,768)}[kind]
    m=Prime(arch,w,n)
    if size!=768:
        m.eos=size;m.bos=size+1;m.E=nn.Embedding(size+2,w);nn.init.normal_(m.E.weight,std=.025)
    return m,size
@lru_cache(None)
def pool(size,k,pack=False):
    t=tok(size)
    src=read(C/f'{k}.json') if k!='old' else read(V/'corpus/train.json')
    seq=[];blocks=[];lan=[]
    for r in src:
        text=r['text']if 'text'in r else (render(r) if r['q']else r['a'])
        s=[size+1]+t.encode(text).ids+[size]
        if pack or k=='old':seq.extend(s)
        else:
            for i in range(0,len(s)-128,128):
                blocks.append(s[i:i+129]);lan.append(r['lang'])
    if seq:
        blocks=[seq[i:i+129]for i in range(0,len(seq)-128,128)]
    return torch.tensor(blocks),lan
def stream(size,seed,recipe):
    rand=torch.Generator().manual_seed(seed)
    a=pool(size,'train',recipe=='packed')[0];b=pool(size,'old')[0]
    def gen(t):
        while True:yield from torch.randperm(len(t),generator=rand).tolist()
    g,h=gen(a),gen(b)
    while True:
        n=4 if recipe=='review' else 0
        x=a[[next(g)for _ in range(B-n)]]
        yield torch.cat([x,b[[next(h)for _ in range(n)]]])if n else x
@torch.inference_mode()
def loss(m,size,split='dev',rounds=None):
    m.eval();x,lang=pool(size,split);rows=[]
    for z in x.split(16):
        pred=m(z[:,:-1],rounds)
        rows.extend(F.cross_entropy(pred.flatten(0,1),z[:,1:].flatten(),reduction='none').reshape(len(z),-1).sum(1).tolist())
    length=[len(tok(size).decode([i for i in r[1:]if i<size]).encode())for r in x.tolist()]
    def bpb(k):
        ids=[j for j,v in enumerate(lang)if k==v or k=='all']
        return sum(rows[j]for j in ids)/(sum(length[j]for j in ids)*math.log(2))
    return dict(bpb=bpb('all'),ar=bpb('ar'),en=bpb('en'),nll=mean(rows)/128,bytes=sum(length),targets=len(rows)*128)
def opt(m):return torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.98),weight_decay=.02)
def update(m,o,x,i,recipe,rounds):
    m.train()
    lr=.00018 if recipe=='flat' else (.001 if recipe=='init' else .0006)*min(i/12,(128/max(128,i))**.65)
    for g in o.param_groups:g['lr']=lr
    o.zero_grad(set_to_none=True)
    v=m(x[:,:-1],rounds)
    l=F.cross_entropy(v.flatten(0,1),x[:,1:].flatten())
    l.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    o.step()
    return dict(step=i,nll=float(l.detach()),grad=float(gn),lr=lr)
def execute(kind,recipe,s,steps,initial):
    torch.manual_seed(s)
    name=f'lm-{kind}-{recipe}-{s}'
    root=P/name
    m,size=build(kind);o=opt(m);g=stream(size,s,recipe)
    turns=1 if kind=='shared'else None
    cfg=dict(kind=kind,recipe=recipe,seed=s,size=size,train=sha(C/'manifest.json'),source=sha(__file__),params=sum(p.numel()for p in m.parameters()),rounds=turns)
    elapsed=0.;trace=root/'curve.jsonl'
    def ck(i):
        t=clock()
        stage=loss(m,size,rounds=turns)
        p=root/f'{i}.pt'
        if p.exists():raise FileExistsError(p)
        torch.save(dict(weights=m.state_dict(),opt=o.state_dict(),rng=torch.get_rng_state(),step=i,cfg=cfg,config=m.config,tokenizer=sha(V/'corpus/tok.json'if size==768 else C/f'tok{size}.json')),p)
        row=dict(**cfg,step=i,targets=i*2048,old_targets=i*512 if recipe=='review' else 0,train_s=elapsed,eval_save_s=clock()-t,dev=stage,sha=sha(p),**limits())
        log(trace,row)
        print(name,i,round(elapsed,2),round(stage['bpb'],4),flush=True)
    if initial:
        assert read(root/'recipe.json')['cfg']==cfg
        last=records(trace)[-1];assert last['step']==initial and sha(root/f'{initial}.pt')==last['sha']
        if steps>initial and last['dev']['bpb']>=records(trace)[0]['dev']['bpb']:raise RuntimeError('no dev gain')
        state=torch.load(root/f'{initial}.pt',weights_only=True,map_location='cpu')
        m.load_state_dict(state['weights']);o.load_state_dict(state['opt']);torch.set_rng_state(state['rng'])
        elapsed=last['train_s']
        for _ in range(initial):next(g)
    else:
        root.mkdir();save(root/'recipe.json',dict(git=git(),cfg=cfg));ck(0)
    for i in range(initial+1,steps+1):
        t=clock();row=update(m,o,next(g),i,recipe,turns);elapsed+=clock()-t;log(root/'train.jsonl',row)
        if i in [32,128,256,512,1024,2048] or i==steps:ck(i)
    save(root/f'run-{steps}.json',dict(steps=steps,initial=initial,git=git(),seconds=elapsed))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        k,r,s,t,i=arg.split(':')
        execute(k,r,int(s),int(t),int(i))
