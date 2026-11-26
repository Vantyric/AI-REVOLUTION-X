"""Test a specific forgetting hypothesis using development data only."""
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
        write_json(reports/'preservation-refinement-decision.json',{'executed':False,'reason':'A development candidate already passed.'})
        return
    base=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    data=Path('runtime/v08/data-v3')
    trials=[]
    for seed in (808,809):
        output=Path(f'runtime/adapters/v08-correct-anchors-{seed}')
        subprocess.run([sys.executable,'-u','scripts/rx_v08_train.py','--model',base,'--data',str(data),
            '--output',str(output),'--seed',str(seed),'--lr','0.00003','--updates','80','--save-every','40',
            '--anchor-mode','correct-tokens'],check=True)
        passed_seed=False
        for step in (40,80):
            report=reports/f'correct-anchors-{seed}-{step:06}-development.json'
            evaluate(base,data/'development.json',report,output/f'step-{step:06}.safetensors')
            comparison,passed=gain_and_gate(baseline,report)
            trials.append({'seed':seed,'step':step,'comparison':comparison,'passes_development':passed})
            passed_seed=passed_seed or passed
        if seed==808 and not passed_seed:break
    write_json(reports/'preservation-refinement-decision.json',{'executed':True,
        'configuration':'configs/v08/preservation-refinement-budget.json','trials':trials,'promoted':False})


if __name__=='__main__':main()
