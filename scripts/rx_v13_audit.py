from rx_v12_registry import *
import contextlib,io
if __name__=='__main__':
    record=read(D/'RX-CORE-EXPERIMENT-REGISTRY.json')
    assert all(sha(k)==h for k,h in record['files'].items())
    with contextlib.redirect_stdout(io.StringIO()):
        cpu();qwen()
    assert len(episodes)==113 and len(rows)==1062
    for k,e in episodes.items():
        for i in ['primary','semantic','domains','scores','matrix','correct','transitions','delta','params']:
            if i in e:assert e[i]==record['runs'][k][i],(k,i)
    def avg(k,fn):return st.mean(fn(v) for tag,v in episodes.items() if tag.startswith(k+'-'))
    arms=[v['training'] for v in episodes.values() if 'training' in v]
    out=dict(files=len(record['files']),cpu=sum('params' in v for v in episodes.values()),lora=len(arms),
             updates=sum(v['recipe']['steps'] for v in arms),chosen=sum(v['targets'] for v in arms),
             direct={k:episodes[k]['primary'] for k in ['base-dev-direct','v11-full','replay-full','base-dev-short']},
             routed=sum(read(P/'routing.json')['actions']['learned']['correct']),
             clipped=arms[0]['clipped'],gains={k:v-episodes['base-dev-direct']['domains'][k] for k,v in episodes['replay-full']['domains'].items()},
             pooled=avg('lang-pooled',lambda r:r['correct']['4097']),transitions=avg('lang-pooled',lambda r:r['transitions']),
             fusion=avg('fusion-routed',lambda r:r['scores']['16']),core=avg('core-01',lambda r:r['scores']['0']['acc']),
             combined=avg('core-11',lambda r:r['scores']['0']['acc']),
             core_ms=[1000*avg('core-11',lambda r:r['scores'][i]['seconds']) for i in ['0','1']],
             pad_saving=st.mean(1-x['medians'][1]/x['medians'][0] for x in diagnostic['padding'].values()),
             dual=[avg(k,lambda r:r['accuracy']) for k in ['dual-routed','dual-dual','views-dual-dual']],
             failures=diagnostic['fingerprint'],shield_uphill=episodes['shield-1212']['training']['uphill'])
    assert (out['lora'],out['cpu'],out['updates'],out['chosen'])==(15,83,341,3604)
    save(Path('runtime/v13/parent.json'),out);print(out)
