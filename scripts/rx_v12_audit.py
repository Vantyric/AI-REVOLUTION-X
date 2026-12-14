"""Check pre-v12 history against local evidence without reading sealed cases."""
from rx_v12_data import *
from rx_v11_analysis import train,measures
from rx_v11_sensitivity import expanded
import csv
if __name__=='__main__':
    v=Path('runtime/v11'); h=v/'HANDOVER'; s=v/'screen'
    record=read(next(h.glob('*REGISTRY.json')))
    for line in (h/'SHA256SUMS.txt').read_text().splitlines():
        expected,name=line.split()
        assert sha(h/name)==expected
    counts=[]
    for bank in [record['history']['sources_sha256'],record['v11']['sha256']]:
        assert all(sha(k)==a for k,a in bank.items());counts.append(len(bank))
    cfg=read('configs/v10/foundation-mlx.json')
    assert all(sha(Path(read(v/'model-paths.json')['base'])/k)==a['sha256'] for k,a in cfg['files'].items())
    raw=[json.loads(l) for l in (v/'factory/train.jsonl').read_text().splitlines()]
    assert (len(raw),len({r['domain'] for r in raw}),len({r['family'] for r in raw}))==(5000,10,30)
    runs=[train(s,'all-1111'),train(s,'attention-1111'),train(s/'marker','all-1111')]
    assert sum(r['clipped_updates'] for r in runs)==119
    for path in [s,s/'marker']:
        vis=read(path/'data-1111/visits.json')
        assert [(len(g),sum(r['target'] for r in g)) for t in ['new','old'] for g in [[r for r in vis if r['source_domain'].startswith(t)]]]==[(40,200),(40,1159)]
    def records(k):
        a=read(v/(k+'.json'))['items']
        assert a==[json.loads(l) for l in (v/(k+'.progress.jsonl')).read_text().splitlines()]
        return a
    def totals(prefix,names):
        return [sum(r['correct'] for r in records(prefix+'/'+i)) for i in names.split()]
    dev=totals('screen','base all-1111-40 attention-1111-40 marker/all-1111-40')
    public=totals('public','base A B C')
    assert dev==[18]*4 and public==[34,31,33,31]
    fmt=read(s/'format-audit.json')
    assert sum(x['recovered'] for a in fmt.values() for x in a)==8
    transfer=[]
    for k in ['budget','deliberate']:
        rows=records('screen/transfer/'+k)
        transfer.append([sum(measures(r)['content'] for r in rows),sum(expanded(r) for r in rows),sum(measures(r)['content'] for r in rows if r['domain']=='planning')])
    assert transfer==[[16,26,5],[35,36,3]],transfer
    stress=read(v/'scratch/stress.json')['rows']
    for seed in [1101,1102]:
        for arm in ['table','mlp']:
            assert sum(r['correct'] for r in read(v/f'scratch/{arm}-{seed}.json')['mixed32']['items'])==512
        assert any(t['seed']==seed and t['arm']=='table' and t['hard'] and t['exact']['4097']==32 for t in stress)
    save(P/'audit.json',dict(checks=counts,csv=len(list(csv.DictReader(open(next(h.glob('*.csv')))))),dev=dev,public=public,transfer=transfer,
         ci=read(s/'sensitivity.json')['transfer']['deliberate']['grouped_ci95'],parity=read(s/'cache.json')['parity'],smaller=1-32/226,
         xor=collections.Counter(r['answer'] for r in raw if r['family']=='xor_div')))
    print(read(P/'audit.json'))
