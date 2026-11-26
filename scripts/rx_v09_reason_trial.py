"""Bounded data-quality repair with the original training hyperparameters."""
import json
from pathlib import Path
from revolution_x.research import write_json
from rx_v09_manage import call,evaluate,compare,ROOT,REPORTS


def main():
    model=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    results=[]
    for seed in (909,910):
        output=Path(f'runtime/adapters/v09-reason-{seed}')
        call(['scripts/rx_v09_train.py','--model',model,'--data',ROOT/'reasoning-data','--output',output,
            '--seed',seed,'--updates',160,'--save-every',80,'--targets','all'])
        for step in (80,160):
            checkpoint=output/f'step-{step:06}.safetensors'
            result=REPORTS/f'reason-{seed}-{step:06}-development.json'
            regression=REPORTS/f'reason-{seed}-{step:06}-regression.json'
            evaluate(model,ROOT/'development-pilot.json',result,checkpoint)
            evaluate(model,Path('runtime/v08/data-v3/development.json'),regression,checkpoint)
            results.append(compare(result,regression))
        if seed==909 and not any(row['passes_development'] for row in results):break
    write_json(REPORTS/'reasoning-decision.json',{'results':results,'promoted':False,
        'criterion':'Replicate only a setting that passed the unchanged development and retention gates.'})


if __name__=='__main__':main()
