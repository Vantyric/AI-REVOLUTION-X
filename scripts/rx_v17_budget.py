"""Training wall budget for equal parameter arms. Excludes validation and checkpoint I/O."""
from rx_v17_lm import *
def run(seed):
    base=records(P/f'lm-fresh-init-{seed}/curve.jsonl')[-1]
    job=Run(f'wall-{seed}','time matched',seed,limit=base['train_s'])
    rows=[]
    for kind in ('fresh','shared'):
        rounds=1 if kind=='shared'else 2
        torch.manual_seed(seed);m,size=build(kind);o=opt(m);g=stream(size,seed,'init')
        t=clock();history=[]
        while clock()-t<base['train_s'] and len(history)<600:
            r=update(m,o,next(g),len(history)+1,'init',rounds);history.append(r)
        elapsed=clock()-t
        save(job.path/(kind+'.json'),history)
        torch.save(dict(weights=m.state_dict(),opt=o.state_dict(),config=m.config,rng=torch.get_rng_state(),step=len(history),rounds=rounds,tokenizer=sha(V/'corpus/tok.json')),job.path/(kind+'.pt'))
        rows.append(dict(kind=kind,steps=len(history),seconds=elapsed,dev=loss(m,size,'dev',rounds),held=loss(m,size,'held',rounds)))
    job.finish(rows=rows)
if __name__=='__main__':
    for s in seeds:run(s)
