"""Conditional target-set ablation of the corrected-data replay arm."""
import json
from pathlib import Path
from revolution_x.research import write_json
from rx_v09_manage import call,evaluate,compare,ROOT,REPORTS


def main():
    if not (REPORTS/'replay-decision.json').exists():raise RuntimeError('Complete replay control first')
    all_results=[]
    for path in REPORTS.glob('*-development.json'):
        guard=path.with_name(path.name.replace('-development.json','-regression.json'))
        if not guard.exists():continue
        if compare(path,guard)['passes_development']:
            write_json(REPORTS/'attention-decision.json',{'executed':False,'reason':'An earlier candidate passed development.'});return
    model=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    for seed in (909,910):
        output=Path(f'runtime/adapters/v09-attention-{seed}')
        args=['scripts/rx_v09_replay_train.py','--model',model,'--data',ROOT/'reasoning-data','--output',output,
            '--seed',seed,'--updates',160,'--save-every',80,'--targets','attention','--replay-data',ROOT/'replay.jsonl']
        call(args+['--stop-after',80])
        for step in (80,160):
            checkpoint=output/f'step-{step:06}.safetensors'
            result=REPORTS/f'attention-{seed}-{step:06}-development.json'
            guard=REPORTS/f'attention-{seed}-{step:06}-regression.json'
            evaluate(model,ROOT/'development-pilot.json',result,checkpoint)
            evaluate(model,Path('runtime/v08/data-v3/development.json'),guard,checkpoint)
            decision=compare(result,guard);all_results.append(decision)
            if step==80:
                safe=(decision['primary']['gain']>=-.02 and all((r['base']-r['candidate'])/r['n']<=.1
                    for part in ('primary','regression') for r in decision[part]['domains'].values()))
                if not safe:break
                call(args+['--resume',output/'step-000080.state.json'])
        if seed==909 and not any(r['passes_development'] for r in all_results):break
    write_json(REPORTS/'attention-decision.json',{'executed':True,'results':all_results,'promoted':False,
        'change':'Only the LoRA target set changes relative to the replay control; the same data, ratio and hyperparameters apply.'})


if __name__=='__main__':main()
