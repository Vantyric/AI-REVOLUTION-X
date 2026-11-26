"""Freeze a development candidate before running the grouped confirmation."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare(base, tuned):
    keys = ('model_revision','dataset_sha256','prompt_sha256','native_template','batch','greedy')
    if any(base[k]!=tuned[k] for k in keys):
        raise ValueError('Incompatible paired evaluation')
    items=[]
    for x,y in zip(base['items'],tuned['items'],strict=True):
        fields=('id','group','domain','answer')
        if any(x[k]!=y[k] for k in fields):
            raise ValueError('Mismatched evaluation cases')
        items.append((x,y))
    deltas=defaultdict(list)
    outcomes={}
    for x,y in items:
        expected_domain=x['domain']
        outcome=outcomes.setdefault(expected_domain,dict(base=0,tuned=0,n=0,wins=0,losses=0))
        change=int(y['correct'])-int(x['correct'])
        deltas[x['group']].append(change)
        outcome['base']+=x['correct']
        outcome['tuned']+=y['correct']
        outcome['wins']+=change>0
        outcome['losses']+=change<0
        outcome['n']+=1
    groups=list(deltas.values())
    rng=random.Random(707)
    draws=[]
    for _ in range(4000):
        picked=rng.choices(groups,k=len(groups))
        draws.append(sum(map(sum,picked))/sum(map(len,picked)))
    draws.sort()
    gain=sum(sum(g) for g in groups)/len(items)
    no_regressions=all(v['tuned']>=v['base'] for v in outcomes.values()) and outcomes.get('direct',{}).get('losses',0)==0
    return dict(groups=len(groups),n=len(items),gain=gain,domains=outcomes,
                grouped_ci95=[draws[100],draws[3899]],no_domain_regressions=no_regressions,
                passes_dev=gain>=0.05 and no_regressions,
                passes_confirm=gain>=0.05 and no_regressions and draws[100]>0)


def select(base_file,candidates,test,out):
    base=json.loads(base_file.read_text())
    reports=[]
    for spec in candidates:
        report_path, checkpoint=map(Path,spec.split('=',1))
        report=json.loads(report_path.read_text())
        sha=digest(checkpoint)
        if report['checkpoint_sha256']!=sha:
            raise ValueError('Checkpoint digest differs from development report')
        reports.append(dict(checkpoint=str(checkpoint), checkpoint_sha256=sha,
                            development=compare(base,report)))
    winners=[r for r in reports if r['development']['passes_dev']]
    selected=max(winners,key=lambda x:x['development']['gain'],default=None)
    result={'candidates':reports,'chosen':selected,'test_sha256':digest(test),
            'checkpoint_sha256':selected['checkpoint_sha256'] if selected else None}
    with out.open('x') as file:
        json.dump(result,file,indent=2)
    print('Chosen',selected['checkpoint'] if selected else 'none',flush=True)


def confirm(base_file,tuned_file,selection,out):
    base,tuned,frozen=[json.loads(path.read_text()) for path in (base_file,tuned_file,selection)]
    if tuned['checkpoint_sha256']!=frozen['checkpoint_sha256'] or tuned['dataset_sha256']!=frozen['test_sha256']:
        raise ValueError('Confirmation does not match frozen selection')
    result=compare(base,tuned)
    with out.open('x') as file:
        json.dump(result,file,indent=2)
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    commands=p.add_subparsers(dest='action',required=True)
    choose=commands.add_parser('select')
    choose.add_argument('--candidate',action='append',required=True)
    choose.add_argument('--test',type=Path,required=True)
    decide=commands.add_parser('confirm')
    decide.add_argument('--tuned',type=Path,required=True)
    decide.add_argument('--selection',type=Path,required=True)
    for command in (choose,decide):
        command.add_argument('--base',type=Path,required=True)
        command.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='select':
        select(a.base,a.candidate,a.test,a.output)
    else:
        confirm(a.base,a.tuned,a.selection,a.output)
