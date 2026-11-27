"""Soft replay KL against the sign-balanced hard-replay control."""
import json
from pathlib import Path
from revolution_x.research import write_json
from rx_v09_manage import call,evaluate,compare,ROOT,REPORTS


def main():
    if not (REPORTS/'sign-decision.json').exists():raise RuntimeError('Complete sign ablation first')
    results=[]
    for path in REPORTS.glob('*-development.json'):
        guard=path.with_name(path.name.replace('-development.json','-regression.json'))
        if guard.exists() and compare(path,guard)['passes_development']:
            write_json(REPORTS/'soft-decision.json',{'executed':False,'reason':'An earlier candidate passed development.'});return
    model=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    for seed in (909,910):
        output=Path(f'runtime/adapters/v09-soft-{seed}')
        args=['scripts/rx_v09_soft_train.py','--model',model,'--data',ROOT/'sign-balanced-data','--output',output,
            '--seed',seed,'--updates',160,'--save-every',80,'--targets','all','--replay-data',ROOT/'replay.jsonl']
        call(args+['--stop-after',80])
        for step in (80,160):
            checkpoint=output/f'step-{step:06}.safetensors'
            result=REPORTS/f'soft-{seed}-{step:06}-development.json'
            guard=REPORTS/f'soft-{seed}-{step:06}-regression.json'
            evaluate(model,ROOT/'development-pilot.json',result,checkpoint)
            evaluate(model,Path('runtime/v08/data-v3/development.json'),guard,checkpoint)
            decision=compare(result,guard);results.append(decision)
            if step==80:
                safe=(decision['primary']['gain']>=-.02 and all((r['base']-r['candidate'])/r['n']<=.1
                    for part in ('primary','regression') for r in decision[part]['domains'].values()))
                if not safe:break
                call(args+['--resume',output/'step-000080.state.json'])
        if seed==909 and not any(r['passes_development'] for r in results):break
    write_json(REPORTS/'soft-decision.json',{'executed':True,'results':results,'promoted':False,
        'change':'Token-level coarsened KL replaces hard rehearsal cross-entropy; the sign-balanced control data, hyperparameters and replay pool are unchanged.'})


if __name__=='__main__':main()
