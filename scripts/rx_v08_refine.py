"""One conditional learning-rate refinement, driven only by development results."""
import json
from pathlib import Path
import subprocess
import sys
from revolution_x.research import paired_comparison,write_json
from rx_v08_manage import evaluate

REPORTS=Path('reports/v08')
DATA=Path('runtime/v08/data-v3')


def gain_and_gate(base,path):
    candidate=json.loads(path.read_text())
    comparison=paired_comparison(base,candidate)
    direct={row['id'] for row in base['items'] if row['domain']=='direct'}
    passed=(comparison['gain']>=0.05
        and all(row['candidate']>=row['base'] for row in comparison['domains'].values())
        and not direct.intersection(comparison['lost_cases']))
    return comparison,passed


def main():
    baseline=json.loads((REPORTS/'base-development.json').read_text())
    existing=[path for path in REPORTS.glob('*-development.json') if path.name!='base-development.json']
    if any(gain_and_gate(baseline,path)[1] for path in existing):
        write_json(REPORTS/'refinement-decision.json',{'executed':False,'reason':'A phase-one candidate already passed development.'})
        return
    base=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    all_trials=[]
    for seed in (808,809):
        output=Path(f'runtime/adapters/v08-lr3e5-{seed}')
        subprocess.run([sys.executable,'-u','scripts/rx_v08_train.py','--model',base,'--data',str(DATA),
            '--output',str(output),'--lr','0.00003','--seed',str(seed),'--updates','80','--save-every','40'],check=True)
        scored=[]
        for step in (40,80):
            path=REPORTS/f'lr3e5-{seed}-{step:06}-development.json'
            evaluate(base,DATA/'development.json',path,output/f'step-{step:06}.safetensors')
            result,passed=gain_and_gate(baseline,path)
            scored.append((step,result,passed))
            all_trials.append({'seed':seed,'step':step,'comparison':result,'passes_development':passed})
        if seed==808 and not any(passed for _,_,passed in scored):
            best=max(scored,key=lambda row:row[1]['gain'])
            if best[1]['gain']>=0.05:
                for factor in (0.25,0.5):
                    scaled=Path(f'runtime/adapters/v08-scaled-lr808-{str(factor).replace(".","")}')
                    import fcntl
                    with Path('runtime/v08/metal.lock').open('a') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        subprocess.run([sys.executable,'scripts/rx_v071_scale.py',str(output/f'step-{best[0]:06}.safetensors'),
                            str(scaled),'--factor',str(factor)],check=True)
                    path=REPORTS/f'scaled-lr808-{factor}-development.json'
                    evaluate(base,DATA/'development.json',path,scaled/'adapters.safetensors')
                    result,passed=gain_and_gate(baseline,path)
                    all_trials.append({'seed':seed,'factor':factor,'comparison':result,'passes_development':passed})
            break
    write_json(REPORTS/'refinement-decision.json',{'executed':True,'configuration':'configs/v08/refinement-budget.json','trials':all_trials,'promoted':False})


if __name__=='__main__':main()
