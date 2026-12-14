"""Separate verified answer training, generalization and cost-aware replay."""
from rx_v17_measure import *
from rx_v17_ref import family
from rx_v17_shield import batch,prepare,objective
def teach(seed):
    job=Run(f'student-{seed}','distill',seed)
    source=list(family());rows=[dict(q=r['q'],a=r['targets'][0])for r in source]
    probe=[dict(q=f'Report the remainder of {a} divided by {b}.',a=str(a%b)) for a in range(1203,1235)for b in [3,7,8]]
    out={k:{r['id']:r['text'].strip()for r in records(P/f'ref{k}-teach/output.jsonl')} for k in '49'}
    teacher=[dict(q=r['q'],a=out['9'][r['id']]) for r in source]
    verified=[i for i,r in enumerate(source)if grade(r,teacher[i]['a'])and grade(r,out['4'][r['id']])]
    old=parent(2560);base=answers(old,rows,12)
    filtered=[i for i in verified if base[i]!=rows[i]['a']]
    summary=[]
    for kind in ['untuned','gold','teacher','errors','shuffle']:
        torch.manual_seed(seed);rng=random.Random(seed);m=parent(2560)
        opt=torch.optim.AdamW(m.parameters(),lr=.0003)
        chosen=teacher if kind in ('teacher','errors')else [dict(r)for r in rows]
        if kind=='shuffle':
            tags=[r['a']for r in chosen];rng.shuffle(tags)
            for v,y in zip(chosen,tags):v['a']=y
        data=[prepare(m,chosen[i])for i in (filtered if kind=='errors'else verified if kind=='teacher'else range(len(chosen)))]
        t=clock();seen=0
        for _ in range(0 if kind=='untuned'else 96):
            x,y=batch(rng.choices(data,k=12));seen+=int((y!=-100).sum())
            l,_=objective(m,x,y)
            opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        elapsed=clock()-t
        if seen:torch.save(dict(weights=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),sampler=rng.getstate(),step=96,config=m.config,tokenizer=sha(V/'corpus/tok.json')),job.path/(kind+'.pt'))
        m.eval();flags=[int(r['a']==z) for r,z in zip(probe,answers(m,probe,12))]
        near=read(V/'corpus/valid.json');held=[int(r['a']==z)for r,z in zip(near,answers(m,near,64))]
        summary.append(dict(arm=kind,targets=seen,source=len(data),seconds=elapsed,hits=sum(flags),n=len(flags),flags=flags,old=held,lost=sum(x>y for x,y in zip(read(P/'measure/parent.json'),held))))
    job.finish(rows=summary,verified=len(verified),errors=len(filtered))
def route():
    job=Run('dispatch','pilot',1701)
    from rx_v15_core import route as calc
    bank=read(P/'pilot.json');ds=read(P/'measure/original/pilot.json')
    alltext=[ds['out']]
    for k in '49':
        trace={v['id']:v['text']for v in records(P/f'ref{k}-pilot/output.jsonl')}
        alltext.append([trace[r['id']]for r in bank])
    tools=[calc(r['q'])for r in bank]
    alltext.append([v['text']if v else '' for v in tools])
    m=parent(2560)
    with torch.no_grad():
        z=torch.stack([m.final(m.states(torch.tensor([m.prefix(r['q'])])))[0,-1]for r in bank]).numpy()
    scores=np.array([[grade(r,a[i]) for a in alltext]for i,r in enumerate(bank)])
    # Group-wise leave-one-family-out. These fitted results are descriptive only.
    order=np.array([v['family'] for v in bank])
    preds=np.zeros_like(scores,dtype=float);t=clock()
    for key in sorted(set(order)):
        train=order!=key
        W=np.linalg.solve(z[train].T@z[train]+12*np.eye(z.shape[1]),z[train].T@scores[train])
        preds[~train]=z[~train]@W
    cost=clock()-t
    arms=[]
    for arm in ('prime','4','9','tool','linear','bounded','serial'):
        flags=[];calls=collections.Counter();indices=[]
        for i,r in enumerate(bank):
            v=preds[i].copy()
            if tools[i]is None:v[3]=-1e6
            idx={'prime':0,'4':1,'9':2,'tool':3 if tools[i]else 0,'linear':int(v.argmax()),'bounded':int((v-[0,.18,.24,0]).argmax()),'serial':0 if alltext[0][i]==alltext[1][i]else 2}[arm]
            if arm=='serial':calls[0]+=1;calls[1]+=1
            if arm!='serial'or idx==2:calls[idx]+=1
            flags.append(int(scores[i,idx]));indices.append(idx)
        arms.append(dict(arm=arm,hits=sum(flags),closed=sum(v for v,r in zip(flags,bank)if r['mode']!='open'),flags=flags,ref=sum(int(i in (1,2))for i in indices)if arm!='serial'else len(bank),calls=dict(calls),answers=sum(bool(alltext[idx][i].strip())for i,idx in enumerate(indices))))
    job.finish(rows=arms,regression_s=cost)
if __name__=='__main__':
    route()
    for i in seeds:teach(i)
