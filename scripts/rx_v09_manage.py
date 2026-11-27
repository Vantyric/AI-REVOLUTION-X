"""v0.9 controlled pilots and immutable selection, retaining v0.8 regression gates."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import subprocess
import sys
from revolution_x.research import file_sha256, paired_comparison, write_json

REPORTS=Path('reports/v09')
ROOT=Path('runtime/v09')
DATA=ROOT/'data-v2'
TRAINING=ROOT/'context-data-v2'


def call(args):subprocess.run([sys.executable,'-u',*map(str,args)],check=True)


def evaluate(model,data,output,checkpoint=None,selection=None):
    if output.exists():return
    regression='regression' in output.name
    args=['scripts/rx_v08_eval.py' if regression else 'scripts/rx_v09_eval.py','--model',model,'--data',data,'--output',output,'--max-tokens',1024 if regression else 512]
    if checkpoint:args+=['--checkpoint',checkpoint]
    if selection:args+=['--selection',selection]
    call(args)


def prepare():
    rows=json.loads((DATA/'development.json').read_text())
    groups=defaultdict(lambda:defaultdict(list))
    for item in rows:groups[item['domain']][item['group']].append(item)
    picked=[]
    for domain,buckets in sorted(groups.items()):
        pool=[buckets[key][:] for key in sorted(buckets)]
        selected=[]
        for _ in range(16):
            active=[bucket for bucket in pool if bucket]
            if not active:break
            selected.append(active[len(selected)%len(active)].pop(0))
        picked+=selected
    write_json(ROOT/'development-pilot.json',picked)
    write_json(REPORTS/'data-contract.json',{'data_manifest_sha256':file_sha256(DATA/'manifest.json'),
        'pilot_sha256':file_sha256(ROOT/'development-pilot.json'),'pilot_cases':len(picked),
        'domain_counts':{domain:sum(row['domain']==domain for row in picked) for domain in groups},
        'regression_dataset_sha256':file_sha256(Path('runtime/v08/data-v3/development.json')),
        'sealed_confirmation_sha256':file_sha256(DATA/'confirmation.json'),
        'sealed_final_sha256':file_sha256(DATA/'final_locked.json')})


def trials():
    if not (ROOT/'development-pilot.json').exists():prepare()
    model=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    evaluate(model,ROOT/'development-pilot.json',REPORTS/'base-development-scored.json')
    for seed in (909,910):
        output=Path(f'runtime/adapters/v09-sft-{seed}')
        if not (output/'experiment-through-000160.json').exists():
            call(['scripts/rx_v09_train.py','--model',model,'--data',TRAINING,'--output',output,
                '--seed',seed,'--updates',160,'--save-every',80,'--targets','all'])
        for step in (80,160):
            checkpoint=output/f'step-{step:06}.safetensors'
            evaluate(model,ROOT/'development-pilot.json',REPORTS/f'sft-{seed}-{step:06}-development.json',checkpoint)
            evaluate(model,Path('runtime/v08/data-v3/development.json'),REPORTS/f'sft-{seed}-{step:06}-regression.json',checkpoint)


def compare(result,regression):
    baseline=json.loads((REPORTS/'base-development-scored.json').read_text())
    old=json.loads(Path('reports/v08/base-development.json').read_text())
    new=json.loads(result.read_text());retention=json.loads(regression.read_text())
    primary=paired_comparison(baseline,new,seed=909)
    guard=paired_comparison(old,retention,seed=909)
    direct={row['id'] for row in old['items'] if row['domain']=='direct'}
    passed=(primary['gain']>=.05 and all(row['candidate']>=row['base'] for row in primary['domains'].values())
        and all(row['candidate']>=row['base'] for row in guard['domains'].values()) and not direct.intersection(guard['lost_cases']))
    return {'report':str(result),'checkpoint_sha256':new['checkpoint_sha256'],'primary':primary,'regression':guard,'passes_development':passed}


def select():
    comparisons=[]
    for result in sorted(REPORTS.glob('*-development.json')):
        if result.name.startswith('base-development'):continue
        regression=result.with_name(result.name.replace('-development.json','-regression.json'))
        if regression.exists():comparisons.append(compare(result,regression))
    eligible=[r for r in comparisons if r['passes_development']]
    chosen=max(eligible,key=lambda r:r['primary']['gain']) if eligible else None
    manifest=json.loads((DATA/'manifest.json').read_text())
    write_json(REPORTS/'selection.json',{'comparisons':comparisons,'chosen':chosen,
        'checkpoint_sha256':chosen['checkpoint_sha256'] if chosen else None,
        'confirmation_sha256':manifest['files']['confirmation.json'],
        'final_locked_sha256':manifest['files']['final_locked.json'],'promoted':False})
    print('Development selection:',chosen['report'] if chosen else None,flush=True)


def confirm():
    """Consume fresh confirmation only for the frozen eligible checkpoint."""
    selection_path=REPORTS/'selection.json'
    selection=json.loads(selection_path.read_text())
    if not selection.get('chosen'):
        print('No eligible candidate. Both independent splits remain unconsumed.',flush=True)
        return
    if not selection['chosen']['passes_development']:
        raise ValueError('Development gate did not pass')
    candidates=[p for p in Path('runtime/adapters').glob('v09-*/step-*.safetensors')
                if '.optimizer.' not in p.name and '.random.' not in p.name]
    checkpoint=next(p for p in candidates if file_sha256(p)==selection['checkpoint_sha256'])
    model=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    for label,weights in [('base',None),('selected',checkpoint)]:
        evaluate(model,DATA/'confirmation.json',REPORTS/f'{label}-confirmation.json',weights,selection_path)
    delta=paired_comparison(json.loads((REPORTS/'base-confirmation.json').read_text()),
        json.loads((REPORTS/'selected-confirmation.json').read_text()),seed=909)
    passed=(delta['gain']>=.05 and delta['grouped_ci95'][0]>0
        and all(row['candidate']>=row['base'] for row in delta['domains'].values()))
    write_json(REPORTS/'confirmation-decision.json',delta|{'passes_confirmation':passed,
        'checkpoint_sha256':selection['checkpoint_sha256'],'promoted':False})
    if not passed:return
    final_path=REPORTS/'final-selection.json'
    write_json(final_path,selection|{'passes_confirmation':True})
    for label,weights in [('base',None),('selected',checkpoint)]:
        evaluate(model,DATA/'final_locked.json',REPORTS/f'{label}-final.json',weights,final_path)
    final=paired_comparison(json.loads((REPORTS/'base-final.json').read_text()),
        json.loads((REPORTS/'selected-final.json').read_text()),seed=909)
    acceptable=(final['gain']>=.05 and final['grouped_ci95'][0]>0
        and all(row['candidate']>=row['base'] for row in final['domains'].values()))
    write_json(REPORTS/'final-decision.json',final|{'passes_final':acceptable,
        'checkpoint_sha256':selection['checkpoint_sha256'],'promoted':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('operation',choices=('prepare','trials','select','confirm'))
    {'prepare':prepare,'trials':trials,'select':select,'confirm':confirm}[parser.parse_args().operation]()
