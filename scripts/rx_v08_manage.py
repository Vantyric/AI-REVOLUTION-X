"""Budget-bounded local experiment runner with immutable outputs and explicit gates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from revolution_x.research import file_sha256,paired_comparison,write_json

ROOT=Path('runtime/v08')
REPORTS=Path('reports/v08')
ARMS=[
    {'id':'sft-808','seed':808,'updates':80,'preserve':0.2},
    {'id':'sft-809','seed':809,'updates':80,'preserve':0.2},
    {'id':'no-kl-808','seed':808,'updates':80,'preserve':0.0},
    {'id':'curriculum-808','seed':808,'updates':80,'preserve':0.2,'curriculum':True},
]


def command(arguments):
    subprocess.run([sys.executable,'-u',*arguments],check=True)


def evaluate(base,data,output,checkpoint=None,selection=None):
    if output.exists():return
    args=['scripts/rx_v08_eval.py','--model',base,'--data',str(data),'--output',str(output),'--max-tokens','1024']
    if checkpoint:args+=['--checkpoint',str(checkpoint)]
    if selection:args+=['--selection',str(selection)]
    command(args)


def run():
    control=json.loads((REPORTS/'resume-verification.json').read_text())
    if not control['bitwise_equal']:raise RuntimeError('Resume control failed')
    base=json.loads((ROOT/'paths.json').read_text())['base']
    data=ROOT/'data-v3'
    evaluate(base,data/'development.json',REPORTS/'base-development.json')
    paths=json.loads((ROOT/'paths.json').read_text())
    evaluate(paths['nine'],data/'development.json',REPORTS/'nine-development.json')
    if len(ARMS)>4 or sum(arm['updates'] for arm in ARMS)>320:
        raise ValueError('Pilot budget exceeded')
    for arm in ARMS:
        output=Path('runtime/adapters')/('v08-'+arm['id'])
        end=output/f"experiment-through-{arm['updates']:06}.json"
        if not end.exists():
            training_data=ROOT/'curriculum-v3-data' if arm.get('curriculum') else data
            args=['scripts/rx_v08_train.py','--model',base,'--data',str(training_data),'--output',str(output),
                  '--seed',str(arm['seed']),'--updates',str(arm['updates']),'--save-every','40',
                  '--preserve',str(arm['preserve'])]
            if arm.get('curriculum'):args+=['--curriculum']
            if output.exists():
                states=sorted(output.glob('step-*.state.json'))
                if not states:raise RuntimeError(f'Incomplete run without a checkpoint: {output}')
                args+=['--resume',str(states[-1])]
            command(args)
        for step in (40,80):
            checkpoint=output/f'step-{step:06}.safetensors'
            if checkpoint.exists():
                evaluate(base,data/'development.json',REPORTS/f"{arm['id']}-{step:06}-development.json",checkpoint)


def select():
    baseline=json.loads((REPORTS/'base-development.json').read_text())
    comparisons=[]
    for path in sorted(REPORTS.glob('*-development.json')):
        if path.name=='base-development.json':continue
        result=json.loads(path.read_text())
        delta=paired_comparison(baseline,result)
        direct_ids={row['id'] for row in baseline['items'] if row['domain']=='direct'}
        passed=(delta['gain']>=0.05 and all(row['candidate']>=row['base'] for row in delta['domains'].values())
            and not direct_ids.intersection(delta['lost_cases']))
        comparisons.append({'report':str(path),'checkpoint_sha256':result['checkpoint_sha256'],
                            'model_revision':result['model_revision'],'passes_development':passed,**delta})
    eligible=[row for row in comparisons if row['passes_development']]
    chosen=max(eligible,key=lambda row:row['gain']) if eligible else None
    manifest=json.loads((ROOT/'data-v3/manifest.json').read_text())
    selection={'all_candidates':comparisons,'chosen':chosen,
               'confirmation_sha256':manifest['files']['confirmation.json'],
               'final_locked_sha256':manifest['files']['final_locked.json'],
               'checkpoint_sha256':chosen['checkpoint_sha256'] if chosen else None,
               'promoted':False}
    write_json(REPORTS/'selection.json',selection)
    print('development choice',chosen['report'] if chosen else None,flush=True)


def confirm():
    selection_path=REPORTS/'selection.json'
    selection=json.loads(selection_path.read_text())
    if not selection['chosen']:
        print('No development candidate passed. Confirmation and final tests stay locked.');return
    paths=json.loads((ROOT/'paths.json').read_text())
    base=paths['base']
    checkpoint=None
    selected_model=next(path for path in paths.values() if Path(path).resolve().name==selection['chosen']['model_revision'])
    if selection['checkpoint_sha256']:
        checkpoints=list(Path('runtime/adapters').glob('v08-*/step-*.safetensors'))
        checkpoints+=list(Path('runtime/adapters').glob('v08-*/adapters.safetensors'))
        checkpoints=[path for path in checkpoints if '.optimizer.' not in path.name and '.random.' not in path.name]
        checkpoint=next(path for path in checkpoints if file_sha256(path)==selection['checkpoint_sha256'])
    for name,model,weights in [('base',base,None),('selected',selected_model,checkpoint)]:
        evaluate(model,ROOT/'data-v3/confirmation.json',REPORTS/f'{name}-confirmation.json',weights,selection_path)
    delta=paired_comparison(json.loads((REPORTS/'base-confirmation.json').read_text()),
                            json.loads((REPORTS/'selected-confirmation.json').read_text()))
    passed=(delta['gain']>=0.05 and delta['grouped_ci95'][0]>0
            and all(row['candidate']>=row['base'] for row in delta['domains'].values())
            and not {row['id'] for row in json.loads((REPORTS/'base-confirmation.json').read_text())['items'] if row['domain']=='direct'}.intersection(delta['lost_cases']))
    write_json(REPORTS/'confirmation-decision.json',delta|{'passes_confirmation':passed,'checkpoint_sha256':selection['checkpoint_sha256'],'promoted':False})
    print('confirmation',passed,'gain',delta['gain'],flush=True)
    if passed:
        final_selection=selection|{'passes_confirmation':True}
        final_path=REPORTS/'final-selection.json'
        write_json(final_path,final_selection)
        for name,model,weights in [('base',base,None),('selected',selected_model,checkpoint)]:
            evaluate(model,ROOT/'data-v3/final_locked.json',REPORTS/f'{name}-final.json',weights,final_path)
        final_delta=paired_comparison(json.loads((REPORTS/'base-final.json').read_text()),json.loads((REPORTS/'selected-final.json').read_text()))
        write_json(REPORTS/'final-decision.json',final_delta|{'promoted':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=('run','select','confirm'))
    operation=p.parse_args().operation
    {'run':run,'select':select,'confirm':confirm}[operation]()
