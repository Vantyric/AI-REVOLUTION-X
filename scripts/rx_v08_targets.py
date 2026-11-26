"""Conditional same-layer LoRA target-set ablation after failed development gates."""
import json
from pathlib import Path
import subprocess
import sys
from revolution_x.research import write_json
from rx_v08_refine import gain_and_gate
from rx_v08_manage import evaluate


def main():
    reports=Path('reports/v08')
    baseline=json.loads((reports/'base-development.json').read_text())
    existing=[path for path in reports.glob('*-development.json') if path.name!='base-development.json']
    if any(gain_and_gate(baseline,path)[1] for path in existing):
        write_json(reports/'target-ablation-decision.json',{'executed':False,'reason':'An earlier candidate passed development.'})
        return
    base=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    data=Path('runtime/v08/data-v3')
    smoke=Path('runtime/adapters/v08-targets-smoke')
    subprocess.run([sys.executable,'-u','scripts/rx_v08_train.py','--model',base,'--data',str(data),
        '--output',str(smoke),'--targets','all','--updates','2','--save-every','2','--accumulate','1'],check=True)
    probe=json.loads((smoke/'experiment-through-000002.json').read_text())
    if probe['status']!='completed' or probe['trainable_parameters']<=327680:
        raise RuntimeError('All-target feasibility check did not qualify')
    trials=[]
    for seed in (808,809):
        output=Path(f'runtime/adapters/v08-all-targets-{seed}')
        subprocess.run([sys.executable,'-u','scripts/rx_v08_train.py','--model',base,'--data',str(data),
            '--output',str(output),'--targets','all','--seed',str(seed),'--updates','80','--save-every','40'],check=True)
        values=[]
        for step in (40,80):
            report=reports/f'all-targets-{seed}-{step:06}-development.json'
            evaluate(base,data/'development.json',report,output/f'step-{step:06}.safetensors')
            comparison,passed=gain_and_gate(baseline,report)
            values.append((step,comparison,passed))
            trials.append({'seed':seed,'step':step,'comparison':comparison,'passes_development':passed})
        if seed==808 and not any(passed for _,_,passed in values):
            best=max(values,key=lambda row:row[1]['gain'])
            if best[1]['gain']>=0.05:
                for factor in (0.25,0.5):
                    scaled=Path(f'runtime/adapters/v08-scaled-all808-{str(factor).replace(".","")}')
                    import fcntl
                    with Path('runtime/v08/metal.lock').open('a') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        subprocess.run([sys.executable,'scripts/rx_v071_scale.py',str(output/f'step-{best[0]:06}.safetensors'),
                            str(scaled),'--factor',str(factor)],check=True)
                    report=reports/f'scaled-all808-{factor}-development.json'
                    evaluate(base,data/'development.json',report,scaled/'adapters.safetensors')
                    comparison,passed=gain_and_gate(baseline,report)
                    trials.append({'seed':seed,'factor':factor,'comparison':comparison,'passes_development':passed})
            break
    write_json(reports/'target-ablation-decision.json',{'executed':True,'configuration':'configs/v08/target-ablation-budget.json',
        'feasibility_trainable_parameters':probe['trainable_parameters'],'trials':trials,'promoted':False})


if __name__=='__main__':main()
