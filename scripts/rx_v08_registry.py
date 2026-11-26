"""Collect local evidence into a portable JSON/CSV experiment registry."""
from __future__ import annotations

import csv
import importlib.metadata
import json
from pathlib import Path
from revolution_x.research import file_sha256,git_commit,write_json


def portable(value):
    if isinstance(value,dict):return {key:portable(item) for key,item in value.items()}
    if isinstance(value,list):return [portable(item) for item in value]
    if isinstance(value,str) and value.startswith('/'):
        return '<local>/'+Path(value).name
    return value


def main(output):
    experiments=[]
    outcomes=list(Path('runtime/adapters').glob('v08-*/experiment-through-*.json'))
    outcomes+=list(Path('runtime/adapters').glob('qwen3-4b-v08-*/checked-run/experiment-through-*.json'))
    for path in sorted(outcomes):
        report=json.loads(path.read_text())
        job=path.parent.parent.name if path.parent.name=='checked-run' else path.parent.name
        evaluations=[]
        for evaluation in sorted(Path('reports/v08').glob('*-development.json')):
            data=json.loads(evaluation.read_text())
            checkpoint=data.get('checkpoint_sha256')
            if checkpoint and checkpoint in report.get('checkpoint_sha256',{}).values():
                matched_name=next(name for name,digest in report['checkpoint_sha256'].items() if digest==checkpoint)
                step=int(matched_name.split('-')[1].split('.')[0])
                events=[json.loads(line) for line in (path.parent/'events.jsonl').read_text().splitlines()]
                event=next(item for item in events if item['step']==step)
                evaluations.append({'report':str(evaluation),'sha256':file_sha256(evaluation),
                    'optimizer_step':step,'training_seconds_at_checkpoint':event['seconds'],
                    'training_sequence_tokens_at_checkpoint':event['tokens_consumed'],
                    'domains':data['domains'],'budget_exhausted':data['budget_exhausted']})
        config=report['config']
        if path.parent.name=='checked-run':hypothesis='The familiar shell entry must preserve its artifact contract while using audited supervision.'
        elif config['mode']=='dpo':hypothesis='Verified preference pairs may improve correct-answer preference without generation regressions.'
        elif config.get('anchor_mode')=='correct-tokens':hypothesis='Anchoring verified tokens already predicted correctly by the base may reduce forgetting at a fixed high learning rate.'
        elif config.get('targets')=='all':hypothesis='Expanding the same four layers from Q/V to all supported linear targets may improve instruction learning without regressions.'
        elif 'early' in job:hypothesis='An earlier checkpoint on the same high-rate trajectory may improve the balance before forgetting.'
        elif config.get('curriculum'):hypothesis='A syntax/length difficulty schedule may change sample efficiency at the same optimizer budget.'
        elif 'distilled' in job:hypothesis='Verified local teacher responses may improve development generation at a matched 40-update budget.'
        elif config['preserve']==0:hypothesis='A matched zero-preservation arm isolates the coarsened KL term.'
        else:hypothesis='Balanced verified SFT with base-distribution anchors may improve strict instruction following while preserving skills.'
        experiments.append({'experiment_id':job+'-through-'+str(report['last_optimizer_step']),
            'hypothesis':hypothesis,'report':str(path),'report_sha256':file_sha256(path),
            'model_revision':Path(config['model']).name,'dataset_sha256':config['data_sha256'],
            'git_commit':report['git_commit_at_start'],'training_configuration':portable(config),
            'seed':config['seed'],'training_tokens':report['consumed_training_tokens'],
            'trainable_parameters':report['trainable_parameters'],
            'anchor_count':report.get('preservation_anchor_count'),
            'anchor_domain_counts':report.get('preservation_anchor_domains'),
            'checkpoints':report['checkpoint_sha256'],'resources':{
                key:report[key] for key in ('peak_mlx_bytes','wall_seconds','resources_initial','resources_final','resource_peaks','min_host_available_bytes')},
            'weight_delta_l2':report['adapter_delta_l2'],
            'induced_weight_delta_frobenius':report['induced_weight_delta_frobenius'],
            'validation_nll_before':report['base_validation_nll'],'validation_nll_after':report['final_validation_nll'],
            'status':report['status'],'error':report['error'],'evaluation':evaluations,'promoted':False})
    derived=[]
    for path in sorted(Path('runtime/adapters').glob('v08-*/derivation.json')):
        record=json.loads(path.read_text())
        derived.append({'experiment_id':path.parent.name,'kind':'additive-adapter-scaling',
            'report':str(path),'report_sha256':file_sha256(path),'training_tokens':0,**record})
    measured={}
    for path in sorted(Path('reports/v08').glob('*.json')):
        if path.name.endswith('.config.json') or path.name.startswith(('registry','posthoc')):continue
        data=json.loads(path.read_text())
        measured[path.name]={'sha256':file_sha256(path)}
        for key in ('domains','budget_exhausted','n','greedy_hidden','selected_hidden','first_sample_hidden',
                    'groups','peak_mlx_bytes','this_session_seconds','passes_confirmation','gain','grouped_ci95'):
            if key in data:measured[path.name][key]=data[key]
    hardware=json.loads(Path('runtime/v08/hardware.json').read_text())
    data_manifest=json.loads(Path('runtime/v08/data-v3/manifest.json').read_text())
    output.mkdir(parents=True,exist_ok=True)
    registry={'schema':1,'git_commit_at_collection':git_commit(),'hardware':hardware,
        'versions':{name:importlib.metadata.version(name) for name in ('mlx','mlx-lm','torch','transformers','numpy','tokenizers','sentencepiece','matplotlib')},
        'dataset':data_manifest,'experiments':experiments,'derived_artifacts':derived,'measurements':measured,
        'rollback':'safety/pre-v08-8dbc90c','operational_foundation':'Qwen3-4B-Instruct-2507-4bit',
        'publication_status':'local review artifacts; external release not authorized',
        'limitations':['Strict format-sensitive local slices.','Iraqi human review pending.','Full Linux/CUDA acceptance deferred.','Energy and temperature unavailable.']}
    write_json(output/'registry.json',portable(registry))
    with (output/'registry.csv').open('x',newline='') as file:
        keys=['experiment_id','seed','training_tokens','trainable_parameters','weight_delta_l2',
              'validation_nll_before','validation_nll_after','peak_mlx_gb','wall_seconds','status']
        writer=csv.DictWriter(file,fieldnames=keys);writer.writeheader()
        for entry in experiments:
            row={key:entry[key] for key in keys if key in entry}
            row['peak_mlx_gb']=entry['resources']['peak_mlx_bytes']/1e9
            row['wall_seconds']=entry['resources']['wall_seconds'];writer.writerow(row)
    print('Registered',len(experiments),'training outcomes and',len(measured),'measurements',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
