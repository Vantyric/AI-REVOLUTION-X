"""Off-policy evaluation. Only text and model confidence are visible to the policy."""
from rx_v12_data import *
import numpy as np
def bounds(a,b,groups,seed=1201):
    d=np.asarray(b,dtype=float)-np.asarray(a,dtype=float)
    g=np.array(groups);means=np.array([d[g==k].mean() for k in sorted(set(groups))])
    if np.ptp(means)==0:return None
    return (np.quantile(np.random.default_rng(seed).choice(means,(10000,len(means))).mean(1),[.025,.975])*100).tolist()
def featurize(r):
    s=r['prompt'].lower()
    return [1,len(s)/100,len(re.findall(r'\d+',s))/8,len(re.findall('[ء-ي]',s))/40,
            *[float(w in s) for w in ['minute','print','integer','only','python','return','true','only the','between','رقم','كم','شكد','*','cost','sum','%','[','just','fix']]]
def traces(split):
    rows=read(P/(split+'.json'));arms=['direct','short','long']
    logs=[[json.loads(x) for x in (P/f'base-{split}-{a}.jsonl').read_text().splitlines()] for a in arms]
    g=[read(P/f'base-{split}-{a}.json')['grades'] for a in arms]
    for a in range(3):assert [x['id'] for x in rows]==[x['id'] for x in logs[a]]==[x['id'] for x in g[a]]
    def col(src,k):return np.array([[r[k] for r in x] for x in src]).T
    p=np.array([math.exp(min(x['logp'],default=-20)) for x in logs[0]])
    return rows,np.array([featurize(r) for r in rows]),col(g,'primary'),col(g,'semantic'),col(logs,'n'),col(logs,'seconds'),p,logs
def main():
    rows,x,y,s,n,t,p,logs=traces('cal')
    def fit(x,target):return np.linalg.solve(x.T@x+.4*np.eye(x.shape[1]),x.T@target)
    w=fit(x,y-.002*n)
    # Second policy observes the initial response and pays for it before retrying.
    w2=fit(np.c_[x,p,n[:,0]/64],y-.002*np.c_[np.zeros(len(x)),n[:,1:]])
    rows,x,y,s,n,t,p,logs=traces('dev')
    ix=np.arange(len(x));groups=[r['family'] for r in rows]
    domains=np.array([r['domain'] for r in rows])
    res={};actions={}
    def policy(name,arm,retry=False,abstain=None):
        pay=np.where((arm>0)&retry,1,0)
        abstain=np.zeros(len(x),bool) if abstain is None else abstain
        c=y[ix,arm]&~abstain
        res[name]=dict(primary=int(c.sum()),semantic=int((s[ix,arm]&~abstain).sum()),tokens=int((n[ix,arm]+n[:,0]*pay).sum()),s=float((t[ix,arm]+t[:,0]*pay).sum()),
             ci=bounds(y[:,0],c,groups),routes=np.bincount(arm,minlength=3).tolist(),skip=int(abstain.sum()),
             domains={k:int(c[domains==k].sum()) for k in set(domains)})
        actions[name]=dict(arm=arm.tolist(),correct=c.astype(int).tolist(),skip=abstain.tolist())
    for a,k in enumerate(['direct','short','long']):policy(k,np.full(len(x),a))
    policy('learned',(x@w).argmax(1))
    arm=(np.c_[x,p,n[:,0]/64]@w2).argmax(1)
    policy('retry',arm,True)
    disagree=np.array([extract(logs[0][i]['text'])!=extract(logs[j][i]['text']) for i,j in enumerate(arm)])
    policy('abstain',arm,True,(arm>0)&disagree&(p<.3))
    policy('verify',np.array([int(not re.fullmatch(r'-?\d+',r['text'].strip()) and 'expression' not in rows[i]['prompt']) for i,r in enumerate(logs[0])]),True)
    save(P/'routing.json',dict(arms=res,actions=actions,weights=w.tolist(),retry=w2.tolist(),confidence_brier=float(((p-y[:,0])**2).mean())))
    for k,v in res.items():print(k,v['primary'],v['semantic'],v['tokens'],round(v['s'],2),v['domains']['planning'],v['ci'])
if __name__=='__main__':main()
