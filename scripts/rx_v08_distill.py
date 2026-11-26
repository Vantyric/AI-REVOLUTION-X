"""Local teacher qualification, rejection sampling, and verified preference pairs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import subprocess
import sys

from revolution_x.research import file_sha256, write_json
from rx_v08_eval import grade
from rx_v07_code import score as code_score


def prepare(data, output):
    rows=json.loads((data/'train.json').read_text())
    rng=random.Random(808)
    chosen=[]
    for domain,number in [('arabic-math',12),('python-code',12),('iraqi-comprehension',8),('arabic-instruction',12)]:
        candidates=[row for row in rows if row['domain']==domain]
        chosen.extend(rng.sample(candidates,min(number,len(candidates))))
    write_json(output/'teacher-tasks.json',chosen)
    pairs=[]
    for row in rows:
        if row['domain']=='arabic-math':
            chosen=f"Final: {row['answer']}"
            rejected=f"Final: {int(row['answer'])+1}"
            if not grade(row,chosen) or grade(row,rejected): raise ValueError('Preference oracle failed')
            pairs.append({'id':row['id'],'messages':row['messages'],'chosen':chosen,'rejected':rejected,
                          'reason':'The independent arithmetic oracle accepts only the chosen result.'})
        elif row['domain']=='python-code' and len(pairs)<60:
            chosen=row['training_answer']
            rejected=f"def {row['answer']}(*args):\n    return 0"
            # Positional arguments are required by the restricted executor.
            import ast
            function=ast.parse(chosen).body[0]
            signature=', '.join(arg.arg for arg in function.args.args)
            rejected=f"def {row['answer']}({signature}):\n    return 0"
            if code_score(chosen,row['answer'],row['tests']) and not code_score(rejected,row['answer'],row['tests']):
                pairs.append({'id':row['id'],'messages':row['messages'],'chosen':chosen,'rejected':rejected,
                              'reason':'The isolated reference assertions pass chosen and fail the negative control.'})
    write_json(data/'preferences.json',pairs)
    write_json(output/'preferences-manifest.json',{'pairs':len(pairs),'sha256':file_sha256(data/'preferences.json'),
        'source_split':'train','verification':'arithmetic result or restricted executable reference assertions',
        'reward_limits':'No length or answer-format reward. This is a preference feasibility set.'})


def collect(data, output, model):
    tasks=output/'teacher-tasks.json'
    result=output/'teacher-results.json'
    if not result.exists():
        subprocess.run([sys.executable,'-u','scripts/rx_v08_eval.py','--model',str(model),
            '--data',str(tasks),'--output',str(result),'--max-tokens','512'],check=True)
    predictions=json.loads(result.read_text())
    accepted={item['id']:item['prediction'] for item in predictions['items']
              if item['correct'] and not item['budget_exhausted']}
    original=[json.loads(line) for line in (data/'train.jsonl').read_text().splitlines()]
    student=output/'student-data'
    student.mkdir(exist_ok=False)
    with (student/'train.jsonl').open('x') as file:
        for row in original:
            if row['id'] in accepted:
                row['messages'][-1]['content']=accepted[row['id']]
                row['teacher_revision']=model.resolve().name
            file.write(json.dumps(row,ensure_ascii=False)+'\n')
    (student/'valid.jsonl').write_bytes((data/'valid.jsonl').read_bytes())
    report={'teacher_revision':model.resolve().name,'teacher_upstream':'Qwen/Qwen3.5-9B',
        'license_source':'https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/LICENSE',
        'upstream_weight_license':'Apache-2.0','generation':'local greedy non-thinking, 512 new tokens',
        'tasks':len(predictions['items']),'accepted':len(accepted),'rejected':len(predictions['items'])-len(accepted),
        'domains':predictions['domains'],'teacher_results_sha256':file_sha256(result),
        'training_sha256':file_sha256(student/'train.jsonl'),'replaced_training_ids':sorted(accepted),
        'verification_limits':'Final result and code assertions verified. Natural-language reasoning lacks independent human review.',
        'promoted':False}
    write_json(output/'distillation-manifest.json',report)
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('operation',choices=('prepare','collect'))
    p.add_argument('--data',type=Path,default=Path('runtime/v08/data-v3'))
    p.add_argument('--output',type=Path,default=Path('runtime/v08/distillation-v3'))
    p.add_argument('--model',type=Path)
    a=p.parse_args()
    if a.operation=='prepare': prepare(a.data,a.output)
    else: collect(a.data,a.output,a.model)
