"""Recover an earlier point on the fixed high-rate trajectory without test access."""
import json
from pathlib import Path
import subprocess
import sys
from revolution_x.research import file_sha256,write_json
from rx_v08_refine import gain_and_gate
from rx_v08_manage import evaluate


def main():
    reports=Path('reports/v08')
    baseline=json.loads((reports/'base-development.json').read_text())
    candidates=[path for path in reports.glob('*-development.json') if path.name!='base-development.json']
    if any(gain_and_gate(baseline,path)[1] for path in candidates):
        write_json(reports/'early-checkpoint-decision.json',{'executed':False,'reason':'An earlier candidate passed development.'})
        return
    base=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    data=Path('runtime/v08/data-v3')
    output=Path('runtime/adapters/v08-early-808')
    subprocess.run([sys.executable,'-u','scripts/rx_v08_train.py','--model',base,'--data',str(data),
        '--output',str(output),'--seed','808','--lr','0.00003','--updates','80','--save-every','20','--stop-after','40'],check=True)
    reference=Path('runtime/adapters/v08-lr3e5-808/step-000040.safetensors')
    identical=file_sha256(reference)==file_sha256(output/'step-000040.safetensors')
    report=reports/'early-808-000020-development.json'
    evaluate(base,data/'development.json',report,output/'step-000020.safetensors')
    comparison,passed=gain_and_gate(baseline,report)
    if not identical:
        evaluate(base,data/'development.json',reports/'early-808-000040-development.json',output/'step-000040.safetensors')
    write_json(reports/'early-checkpoint-decision.json',{'executed':True,'step40_bitwise_reproduction':identical,
        'original_step40_sha256':file_sha256(reference),'recovered_step40_sha256':file_sha256(output/'step-000040.safetensors'),
        'step20_comparison':comparison,'passes_development':passed,'promoted':False})


if __name__=='__main__':main()
