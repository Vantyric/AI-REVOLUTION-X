"""Portable v0.9 experiment ledger from immutable local evidence."""
import csv
import json
from pathlib import Path
import re
from revolution_x.research import file_sha256,git_commit,read_jsonl,write_json

def portable(value):
    if isinstance(value,dict):return {k:portable(v) for k,v in value.items()}
    if isinstance(value,list):return [portable(v) for v in value]
    if isinstance(value,str):
        return re.sub(r'/(?:Users|home)/[^/\s\"\']+/', '<local>/',value)
    return value

def main(output):
    output.mkdir(parents=True,exist_ok=True)
    evaluations={}
    for path in sorted(Path('reports/v09').glob('*-development.json')):
        guard=path.with_name(path.name.replace('-development.json','-regression.json'))
        data=json.loads(path.read_text())
        if not guard.exists() or not data.get('checkpoint_sha256'):continue
        evaluations[data['checkpoint_sha256']]=(path,data,json.loads(guard.read_text()))
    runs=[]
    directories=list(Path('runtime/adapters').glob('v09-*'))
    directories+=list(Path('runtime/adapters').glob('qwen3-4b-v09-*/checked-run'))
    for directory in sorted(directories):
        paths=sorted(directory.glob('experiment-through-*.json'))
        if not paths:continue
        path=paths[-1];report=json.loads(path.read_text());events=read_jsonl(directory/'events.jsonl')
        checkpoints=[]
        for weight in sorted(directory.glob('step-*.safetensors')):
            if '.optimizer.' in weight.name or '.random.' in weight.name:continue
            digest=file_sha256(weight);step=int(weight.stem.split('-')[1]);event=next(r for r in events if r['step']==step)
            item={'file':str(weight),'sha256':digest,'step':step,'training_seconds':event['seconds'],'training_sequence_tokens':event['tokens_consumed']}
            if digest in evaluations:
                result,data,guard=evaluations[digest]
                item.update(primary_domains=data['domains'],retained_domains=guard['domains'],
                    primary_correct=sum(r['correct'] for r in data['items']),primary_n=len(data['items']),
                    retained_correct=sum(r['correct'] for r in guard['items']),retained_n=len(guard['items']),
                    primary_report=str(result),primary_report_sha256=file_sha256(result),
                    primary_budget_exhausted=data['budget_exhausted'])
            checkpoints.append(item)
        runs.append({'id':directory.parent.name if directory.name=='checked-run' else directory.name,
            'training_report':str(path),'training_report_sha256':file_sha256(path),
            **{k:report[k] for k in ('config','git_commit_at_start','last_optimizer_step','consumed_training_tokens',
                'trainable_parameters','adapter_delta_l2','induced_weight_delta_frobenius','weights_actually_changed',
                'base_validation_nll','final_validation_nll','status','error','peak_mlx_bytes','wall_seconds',
                'min_host_available_bytes','resource_peaks','versions')},'checkpoints':checkpoints,'promoted':False})
    measurements={}
    for path in sorted(Path('reports/v09').glob('*.json')):
        if path.name.endswith('.config.json'):continue
        measurements[path.name]={'sha256':file_sha256(path)}
    report={'schema':1,'source_commit_at_collection':git_commit(),'runs':runs,'measurements':measurements,
        'selected_data':json.loads(Path('runtime/v09/data-v2/manifest.json').read_text()),
        'selection':json.loads(Path('reports/v09/selection.json').read_text()),
        'rollback':'safety/pre-v09-caf7fee','operational_foundation':'Qwen3-4B-Instruct-2507-4bit',
        'total_optimizer_updates':sum(r['last_optimizer_step'] for r in runs),
        'limits':['Adaptive development results do not prove general gains.','No accepted Qwen adapter unless independent gates pass.',
            'Iraqi native-speaker review pending.','No full Linux/CUDA execution.','No public deployment.']}
    write_json(output/'registry.json',portable(report))
    columns=['run','seed','step','primary_correct','primary_n','retained_correct','retained_n','parameters','training_seconds','training_sequence_tokens','peak_mlx_gb','weight_delta_l2','validation_before','validation_after','promoted']
    with (output/'registry.csv').open('x',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=columns);writer.writeheader()
        for run in runs:
            for checkpoint in run['checkpoints']:
                row={key:checkpoint.get(key) for key in ('step','primary_correct','primary_n','retained_correct','retained_n','training_seconds','training_sequence_tokens')}
                row.update(run=run['id'],seed=run['config']['seed'],parameters=run['trainable_parameters'],
                    peak_mlx_gb=run['peak_mlx_bytes']/1e9,weight_delta_l2=run['adapter_delta_l2'],
                    validation_before=run['base_validation_nll'],validation_after=run['final_validation_nll'],promoted=False)
                writer.writerow(row)
    print('Registered',len(runs),'runs and',sum(len(r['checkpoints']) for r in runs),'checkpoints',flush=True)

if __name__=='__main__':main(Path('docs/measurements/v09'))
