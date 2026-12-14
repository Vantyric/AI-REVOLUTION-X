"""Non-deployment evaluation of independent outputs, with explicit replay counterfactuals."""
from rx_v16_prime import *
from rx_v16_probes import grade,judge,repeated
from rx_v15_core import route
from rx_v14_core import features
def table(m,items,rounds=None):
    t=clock();a=[];ids=[]
    for j in range(0,len(items),16):
        y,z=m.greedy([r['q']for r in items[j:j+16]],64,rounds)
        a+=y;ids+=z
    return dict(time=clock()-t,text=a,ids=ids)
def select():
    candidates=[]
    for d in sorted(P.glob('lm-*')):
        if not d.name.startswith('lm-prime-') or 'byte' in d.name:continue
        for r in records(d/'curve.jsonl'):
            candidates.append((r['valid']['nll'],r['params'],d.name,r))
    _,n,name,r=min(candidates)
    f=P/name/(str(r['step'])+'.pt')
    assert sha(f)==r['sha256']
    return dict(path=str(f),hash=r['sha256'],tokenizer=sha(C/'tok.json'),params=n,step=r['step'],name=name,nll=r['valid']['nll'])
def allcurves():
    job=Run('evaluation','open-eval',1601)
    chosen=select();save(P/'candidate.json',chosen);print('selected',chosen['name'],chosen['step'])
    valid=read(C/'valid.json');bank=read(P/'bank.json');ret=[]
    for d in sorted(P.glob('lm-*')):
        curves=records(d/'curve.jsonl')
        for r in curves:
            if r['step']not in {0,512,1024,2560,chosen['step']}:continue
            f=d/f"{r['step']}.pt";assert sha(f)==r['sha256']
            m=load_prime(f);g=table(m,valid)
            ok=[int(row['a']==t)for row,t in zip(valid,g['text'])]
            obs=dict(name=d.name,step=r['step'],n=len(valid),exact=sum(ok),lang={k:[sum(z for z,r0 in zip(ok,valid)if r0['lang']==k),sum(v['lang']==k for v in valid)]for k in ['ar','iq','en']},unique=len(set(g['text'])),empty=g['text'].count(''),elapsed=g['time'])
            save(job.path/f"{d.name}-{r['step']}.json",dict(**g,hits=ok))
            ret.append(obs);print(d.name,r['step'],sum(ok),obs['unique']);limits()
    job.finish(selected=chosen,rows=ret)
def chat():
    chosen=read(P/'candidate.json');job=Run('chat','chat',1601)
    t=clock();m=load_prime(chosen['path']);load=clock()-t
    bank=read(P/'bank.json')
    @torch.inference_mode()
    def generate(q):
        t=clock();seq=m.prefix(q);v=[];first=0;conf=[]
        for j in range(48):
            p=m(torch.tensor([seq[-L:]]))[0,-1].softmax(-1)
            x=int(p.argmax());conf.append(float(p[x]))
            if not j:first=clock()-t
            if x>=m.eos:break
            seq.append(x);v.append(x)
        return dict(out=m.text(v),n=len(v),elapsed=clock()-t,ttft=first,confidence=mean(conf))
    out=[generate(r['q']) for r in bank];save(job.path/'prime.json',out)
    q4,q9=[records(P/('ref-'+k)/'chat.jsonl')for k in '49']
    assert [v['id']for v in bank]==[v['id']for v in q4]==[v['id']for v in q9]
    # Predicted correctness from calibration only. Both weights and features are logged.
    opts=[out,q4,q9];train=np.array([v['split']=='calibrate' for v in bank])
    X=np.stack([np.r_[1.,features(v['q'])]for v in bank])
    truth=np.array([[judge(v,o[i]['out'])for o in opts]for i,v in enumerate(bank)])
    W=np.linalg.solve(X[train].T@X[train]+.5*np.eye(X.shape[1]),X[train].T@truth[train])
    np.save(job.path/'router.npy',W);results=[]
    for arm in ('prime','selective','q4','q9','tools','fixed','learned','serial'):
        rows=[]
        for i,r in enumerate(bank):
            if train[i]:continue
            t=clock();k={'q4':1,'q9':2,'fixed':1,'serial':2}.get(arm,0)
            if arm=='learned':k=int((X[i]@W).argmax())
            tool=route(r['q'])if arm in ('tools','fixed','serial')else None
            if arm=='serial' and q4[i]['out']==out[i]['out']:k=0
            dt=clock()-t;v=opts[k][i]
            text=tool['text'] if tool else v['out']
            if arm=='selective' and (v['confidence']<.83 or repeated(text) or '�'in text):text=''
            accounts=[] if tool else ([0,1,2] if arm=='serial'and k==2 else [0,1]if arm=='serial' else [k])
            rows.append(dict(id=r['id'],family=r['family'],lang=r['lang'],hit=judge(r,text),answered=bool(text),repeat=repeated(text),invalid='�' in text,external=any(j>0 for j in accounts),
                tool=bool(tool),seconds=dt+sum(opts[j][i]['elapsed']for j in accounts),ttft=dt+(sum(opts[j][i]['elapsed']for j in accounts[:-1])+opts[accounts[-1]][i]['ttft']if accounts else 0),engine=k))
        results.append(dict(arm=arm,rows=rows))
    job.finish(load=load,arms=results)
def policy():
    job=Run('adaptive','depth',1601);m=load_prime(read(P/'candidate.json')['path'])
    vs=read(C/'valid.json');rows=[]
    for shift in ('clean','typo','held'):
        q=[r['q'] for r in vs]
        ans=[r['a'] for r in vs]
        if shift=='typo':q=[s[:3]+s[4:] for s in q]
        if shift=='held':
            a=read(C/'concept.json');q=[r['q']for r in a];ans=[r['a']for r in a]
        for k in ('one','two','stable','confidence'):
            t=clock();gate=0.;decisions=[];pred=[]
            with torch.no_grad():
                for s in q:
                    p=torch.tensor([m.prefix(s)])
                    if k in ('one','two'):steps=1 if k=='one'else 2
                    else:
                        tick=clock();p1=m(p,1)[0,-1].softmax(-1)
                        if k=='stable':steps=1 if p1.argmax()==m(p,2)[0,-1].argmax()else 2
                        else:steps=1 if float(p1.max())>.9 else 2
                        gate+=clock()-tick
                    decisions.append(steps);pred+=m.greedy([s],64,steps)[0]
            rows.append(dict(shift=shift,arm=k,seconds=clock()-t,gate=gate,depth=mean(decisions),hits=sum(v==y for v,y in zip(pred,ans)),n=len(q)))
    job.finish(rows=rows)
if __name__=='__main__':
    for key in sys.argv[1:]:{'all':allcurves,'chat':chat,'policy':policy}[key]()
