"""Additional disjoint language exposures after stage-A dev improvement."""
from rx_v17_lm import *
def prepare():
    import rx_v17_data as d
    d.P=P/'extension';d.C=d.P/'corpus'
    assert len(list((d.P/'raw').glob('*.json')))==11
    d.build()
    old=read(C/'manifest.json')['articles']
    titles={norm(r['title'])for r in old}
    old_hashes={r['hash'] for r in old}
    rows=[r for r in read(d.C/'train.json')if r['hash']not in old_hashes and norm(r['title'])not in titles]
    # Block previously seen or evaluation spans without consuming pilot outcomes.
    def grams(s):
        w=norm(s).split()
        return {hash(tuple(w[j:j+12])) for j in range(len(w)-11)}
    keys=set()
    for src in [C,d.C]:
        for k in ['held','dev']+(['train']if src==C else []):
            for r in read(src/(k+'.json')):keys.update(grams(r['text']))
    sub=[r for r in rows if not grams(r['text'])&keys]
    save(d.C/'distinct.json',sub)
    sizes=collections.Counter()
    for r in sub:sizes[r['lang']]+=len(encode(r['text']))
    save(d.C/'account.json',dict(original=len(rows),n=len(sub),sizes=sizes,sha=sha(d.C/'distinct.json')))
    print('filtered',len(sub),sizes)
def continue_run(seed,n):
    parent=read(P/'prose.json');p=Path(parent['path']);assert sha(p)==parent['sha']
    job=Run(f'tier2-{seed}','natural expansion',seed,parent=parent['sha'],steps=n)
    m=load_prime(p);o=opt(m)
    corpus=read(P/'extension/corpus/distinct.json')
    stream=[]
    for r in corpus:stream.extend([m.bos]+encode(r['text'])+[m.eos])
    r=random.Random(seed)
    starts=list(range(0,len(stream)-128,128));r.shuffle(starts)
    torch.manual_seed(seed)
    results=[]
    for j in range(1,n+1):
        if (j-1)*16%len(starts)+16>len(starts):r.shuffle(starts)
        indices=[starts[i%len(starts)]for i in range((j-1)*16,j*16)]
        x=torch.tensor([stream[i:i+129]for i in indices])
        tr=update(m,o,x,j,'flat',None);log(job.path/'train.jsonl',tr)
        if j in [32,128,256,512,1024,1536,2048] or j==n:
            result=dict(step=j,targets=2048*j,dev=loss(m,768),wall=clock()-job.start,**limits())
            results.append(result);log(job.path/'curve.jsonl',result)
            torch.save(dict(weights=m.state_dict(),opt=o.state_dict(),rng=torch.get_rng_state(),config=m.config,tokenizer=sha(V/'corpus/tok.json'),step=j,order=starts,sampler=r.getstate()),job.path/f'{j}.pt')
            print(j,result['dev']['bpb'],result['wall'])
            if result['dev']['bpb']>parent['dev']['bpb']+.05 or (j>=512 and result['dev']['bpb']>=min(v['dev']['bpb']for v in results[:-1])):break
    best=min(results,key=lambda x:x['dev']['bpb'])
    m=load_prime(job.path/f"{best['step']}.pt")
    from rx_v17_measure import exam
    job.finish(best=best,final=results[-1],tokens_once=len(stream),held=loss(m,768,'held'),metrics=exam(m,job.path))
if __name__=='__main__':
    if sys.argv[1]=='data':prepare()
    else:continue_run(int(sys.argv[1]),int(sys.argv[2]))
