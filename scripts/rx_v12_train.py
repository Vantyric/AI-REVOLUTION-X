"""Qwen experiments. New LoRA per arm. No production mutation."""
from rx_v12_infer import *
from rx_v09_train import nn,optim,tree_unflatten,tree_map,encode_chat,batch,assistant_loss,validation_nll,log_probability,save_checkpoint
import numpy as np
def param(m):return dict(tree_flatten(m.trainable_parameters()))
def dot(a,b):return sum((a[k].astype(mx.float32)*b[k].astype(mx.float32)).sum() for k in a)
def norm(a):return float(mx.sqrt(dot(a,a)))
def cosine(a,b):return float(dot(a,b))/max(1e-12,norm(a)*norm(b))
def minus(a,b):return {k:a[k]-b[k] for k in a}
def setp(m,a):m.load_weights(list(a.items()),strict=False)
def chat(r,tok,ans=None):
    return encode_chat(tok,messages(r)+[dict(role='assistant',content=ans if ans is not None else r['answer'])])
def prob(m,tok,it):
    # The supervised suffix in ChatML is <|im_end|> then newline.
    tokens,offset=it
    assert tokens[-2]==tok.convert_tokens_to_ids('<|im_end|>')
    l=m(mx.array([tokens[:-2]]))[0,-1].astype(mx.float32)
    return mx.softmax(l)
def risk(p,tok):
    ids={k:tok.encode(v,add_special_tokens=False)[0] for k,v in [('newline','\n'),('final','Final'),('result','Result'),('space',' '),('explain','Explanation')]}
    ids['eos']=tok.convert_tokens_to_ids('<|im_end|>')
    return {k:float(p[v]) for k,v in ids.items()}
def mine():
    rows=read(P/'mine.json'); tests=read(P/'base-mine-direct.json')['grades']
    logs=[json.loads(l) for l in (P/'base-mine-direct.jsonl').read_text().splitlines()]
    errs=collections.Counter(); pairs=[]; signals=[]
    for r,t,l in zip(rows,tests,logs,strict=True):
        assert r['id']==l['id']==t['id'] and judge(r,r['answer'])['primary']
        if t['primary']:continue
        err='cutoff' if l['n']==64 else 'format' if not t['format'] else 'wrong'
        if err=='wrong' and r['domain']!='code' and re.fullmatch('-?[0-9]+',l['text'].strip()) and int(l['text'])!=int(r['answer']):
            pairs.append([r,l['text'].strip()])
        signals.append(dict(id=r['id'],family=r['family'],confirmed=err,hypothesis=r['domain'] if err=='wrong' else None))
        errs[r['family']]+=1
    return errs,pairs,signals
def plan(arm,n,rng):
    bank=read(P/'train.json')
    err,pairs,signals=mine()
    if arm=='dpo':return [r for r,v in pairs],pairs
    if arm=='random':return rng.sample(bank,n*2),[]
    rng.shuffle(bank)
    groups=collections.defaultdict(list)
    for r in bank:groups[r['family']].append(r)
    fs=sorted(groups)
    hard=[k for k in fs if err[k]]
    old=[k for k in fs if k not in hard]
    target=[]
    for i in range(n):
        if arm in ['plain','evolve']:
            keys=hard if arm=='evolve' else fs
            target.extend([groups[keys[j%len(keys)]].pop() for j in [2*i,2*i+1]])
        else:
            target.extend([groups[hard[i%len(hard)]].pop(),groups[old[i%len(old)]].pop()])
    return target,[]
def run(m,tok,arm,seed,init,steps=24):
    tic=time.monotonic();out=P/(arm+'-'+str(seed))
    out.mkdir()
    mx.random.seed(seed);setp(m,init);m.train()
    lr=3e-6 if arm=='low' else 1e-5
    bound=8. if arm=='clip' else 1.
    facts=[read(P/(k+'.json')) for k in ['val','guard']]
    val,guard=[v[:12] for v in facts]
    valid=[chat(r,tok) for r in val]
    anchors=[chat(r,tok) for r in guard if r['domain']=='code']
    protected=[chat(r,tok) for r in guard if r['family'] in ['stamp','band','modplus','affine']]
    rows,pairs=plan(arm,steps,random.Random(seed))
    if pairs:steps=len(pairs)//2
    items=[chat(r,tok) for r in rows]
    opt=optim.AdamW(learning_rate=optim.cosine_decay(lr,steps,end=lr*.2),weight_decay=.01)
    refs=[mx.stop_gradient(prob(m,tok,it)) for it in anchors];mx.eval(refs)
    bp=[risk(p,tok) for p in refs]
    base=validation_nll(m,valid)
    weights=[1.0]*len(rows)
    if arm=='tokens':
        lengths=[len(t)-o for t,o in items]
        weights=[2*x/sum(lengths[2*(j//2):2*(j//2)+2]) for j,x in enumerate(lengths)]
    cfg=dict(git=git_commit(),arm=arm,seed=seed,steps=steps,clip=bound,lr=lr,rank=8,layers=4,scale=8,accumulate=2,source=sha(__file__),
             data={k:sha(P/(k+'.json')) for k in ['train','guard','mine','val','base-mine-direct']},
             plan=[r['id'] for r in rows],row_weights=weights,targets=[len(t)-o for t,o in items],
             families=collections.Counter(r['family'] for r in rows),base=base,before=bp,params=sum(x.size for x in init.values()))
    save(out/'recipe.json',cfg)
    refs_dpo=[]
    for r,v in pairs:
        yes,no=chat(r,tok),chat(r,tok,v)
        refs_dpo.append((yes,no,float(log_probability(m,yes)-log_probability(m,no))))
    def loss(mod,it):return assistant_loss(mod,*batch(it))[0]
    def objective(mod,j):
        if pairs:
            pos,neg,ref=refs_dpo[j]
            return -nn.log_sigmoid(.1*(log_probability(mod,pos)-log_probability(mod,neg)-ref))
        y=loss(mod,items[j])*weights[j]
        if arm=='kl' and j%2==0:
            q=j//2%len(refs);p=prob(mod,tok,anchors[q])
            y=y+4*(refs[q]*(mx.log(refs[q]+1e-12)-mx.log(p+1e-12))).sum()
        return y
    fn=nn.value_and_grad(m,objective);probe=nn.value_and_grad(m,loss)
    if arm in ['plain','shield']:
        grads={}
        for r in guard:
            if r['domain'] in grads:continue
            y,g=probe(m,chat(r,tok));mx.eval(g)
            grads[r['domain']]=dict(tree_flatten(g))
        layers={d:{str(i):norm({k:v for k,v in a.items() if f'layers.{i}.' in k}) for i in range(len(m.layers)-4,len(m.layers))} for d,a in grads.items()}
        assert all(math.isclose(sum(v*v for v in layers[d].values()),norm(a)**2,rel_tol=1e-4) for d,a in grads.items())
        save(out/'map.json',dict(cosine={k:{l:cosine(x,y) for l,y in grads.items()} for k,x in grads.items()},layers=layers))
    # Frozen importance directions. Use Gram-Schmidt on parameter-space gradients.
    basis=[]
    if arm in ('subspace','fisher'):
        for it in protected:
            _,g=probe(m,it);g=dict(tree_flatten(g));mx.eval(g)
            if arm=='subspace':
                for b in basis:
                    coef=dot(g,b);g={k:g[k]-coef*b[k] for k in g}
            length=norm(g)
            if length>1e-9:
                basis.append({k:v/length for k,v in g.items()});mx.eval(basis[-1])
    if arm=='fisher':
        importance={k:sum(v[k]**2 for v in basis)*cfg['params']/len(basis) for k in init}
        mx.eval(importance)
    events=[];seen=0;bad=0
    for i in range(steps):
        before=param(m)
        (l,g),(l2,g2)=fn(m,2*i),fn(m,2*i+1)
        mx.eval(l,g,l2,g2)
        raw=tree_map(lambda a,b:(a+b)*.5,g,g2)
        cl,gn=optim.clip_grad_norm(raw,bound)
        if not math.isfinite(float(l+l2+gn)):raise RuntimeError('nonfinite')
        seen+=sum((len(refs_dpo[j][0][0])+len(refs_dpo[j][1][0])) if pairs else len(items[j][0]) for j in [2*i,2*i+1])
        opt.update(m,cl);mx.eval(m.trainable_parameters(),opt.state)
        delta=minus(param(m),before)
        proposed=norm(delta);factor=1.;alignment=None
        if arm=='shield':
            # Project actual preconditioned step away from uphill retention half-space.
            # This is a constrained optimizer, not an optimizer rollback.
            setp(m,before)
            target=protected[i%len(protected)]
            v,h=probe(m,target);h=dict(tree_flatten(h));mx.eval(h)
            alignment=cosine(delta,h)
            coeff=max(0.,float(dot(delta,h)))/max(float(dot(h,h)),1e-12)
            safe={k:delta[k]-coeff*h[k] for k in h}
            factor=min(1.,.012/max(1e-12,norm(safe)))
            for _ in range(6):
                setp(m,{k:before[k]+factor*safe[k] for k in safe})
                if float(loss(m,target))<=float(v)+.001:break
                factor*=.5
            else:raise RuntimeError('trust constraint infeasible, stop without advancing checkpoint')
        if basis:
            if arm=='subspace':
                safe=delta
                for b in basis:
                    coef=dot(b,safe)
                    safe={k:safe[k]-coef*b[k] for k in safe}
            else:
                # Diagonal proximal shrinkage toward the frozen reference.
                safe={k:(delta[k]+(init[k]-before[k])*.03*importance[k])/(1+.03*importance[k]) for k in delta}
            mx.eval(safe)
            factor=norm(safe)/max(1e-12,proposed)
            setp(m,{k:before[k]+safe[k] for k in safe})
        real=minus(param(m),before);mx.eval(real)
        e=dict(step=i+1,loss=float(l+l2)*.5,grad=float(gn),micro_cos=cosine(dict(tree_flatten(g)),dict(tree_flatten(g2))),proposal=proposed,
               update=norm(real),descent=-cosine(real,dict(tree_flatten(raw))),retention_cos=alignment,scale=factor,elapsed=time.monotonic()-tic,**health())
        events.append(e)
        if i+1 in [steps//2,steps]:
            e['val']=validation_nll(m,valid)
            bad=bad+1 if e['val']>base+.5 else 0
            save_checkpoint(out,i+1,m,opt,cfg,seen)
            print(arm,i+1,round(e['val'],4),flush=True)
        with (out/'log.jsonl').open('a') as f:f.write(json.dumps(e)+'\n')
        if bad>=2:raise RuntimeError('validation')
    save(out/'result.json',dict(final_nll=events[-1]['val'],delta=norm(minus(param(m),init)),after=[risk(prob(m,tok,it),tok) for it in anchors],train_s=time.monotonic()-tic,seq_tokens=seen,targets=sum(cfg['targets']),clipped=sum(x['grad']>bound for x in events),peak=mx.get_peak_memory()))
    generate(m,tok,read(P/'dev.json')[:80],'direct',out/'pilot.json')
if __name__=='__main__':
    m,tok=setup()
    m.freeze();mx.random.seed(1212)
    linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
    init=param(m);mx.eval(init)
    if not (P/'fingerprint.json').exists():save(P/'fingerprint.json',mine()[2])
    for arm in sys.argv[1:]:
        mx.reset_peak_memory()
        run(m,tok,arm,1212,init)
