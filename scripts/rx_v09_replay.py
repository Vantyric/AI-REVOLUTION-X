"""Conditional, verified full-response replay after failed preservation pilots."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
from revolution_x.research import file_sha256,read_jsonl,write_json
from revolution_x.sft import encode_chat
from rx_v09_manage import REPORTS,ROOT,TRAINING,evaluate,compare
TRAINING=ROOT/'reasoning-data'


def call(args):subprocess.run([sys.executable,'-u',*map(str,args)],check=True)


def main():
    existing=[]
    for path in sorted(REPORTS.glob('sft-*-development.json')):
        existing.append(compare(path,path.with_name(path.name.replace('-development.json','-regression.json'))))
    if len(existing)!=4:raise RuntimeError('Finish both initial seeds before the conditional arm')
    write_json(REPORTS/'first-sft-decision.json',{'comparisons':existing,'promoted':False})
    if any(item['passes_development'] for item in existing):
        write_json(REPORTS/'replay-decision.json',{'executed':False,'reason':'Initial SFT passed development; no preservation rescue required.'});return
    for path in REPORTS.glob('reason-*-development.json'):
        guard=path.with_name(path.name.replace('-development.json','-regression.json'))
        if guard.exists() and compare(path,guard)['passes_development']:
            write_json(REPORTS/'replay-decision.json',{'executed':False,'reason':'The corrected-data arm passed development.'});return
    paths=json.loads(Path('runtime/v08/paths.json').read_text())
    groups=defaultdict(list)
    for row in json.loads(Path('runtime/v08/data-v3/train.json').read_text()):groups[row['domain']].append(row)
    tasks=[]
    for domain,rows in sorted(groups.items()):tasks+=rows[:8 if domain=='iraqi-comprehension' else (2 if domain in {'calc','direct'} else 4)]
    write_json(ROOT/'replay-qualification.json',tasks)
    for label,model in [('base',paths['base']),('teacher',paths['nine'])]:
        call(['scripts/rx_v08_eval.py','--model',model,'--data',ROOT/'replay-qualification.json',
            '--output',REPORTS/f'replay-{label}-qualification.json','--max-tokens',512])
    base=json.loads((REPORTS/'replay-base-qualification.json').read_text())
    teacher=json.loads((REPORTS/'replay-teacher-qualification.json').read_text())
    lookup={row['id']:row for row in tasks}
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(paths['base'],local_files_only=True,trust_remote_code=False)
    accepted=[];rejections=[]
    for result in base['items']:
        if not result['correct']:
            rejections.append({'id':result['id'],'reason':'base_response_failed_verifier'});continue
        original=lookup[result['id']]
        messages=original['messages']+[{'role':'assistant','content':result['prediction']}]
        try:encode_chat(tok,messages)
        except ValueError:
            rejections.append({'id':result['id'],'reason':'response_token_budget'});continue
        accepted.append({'id':'replay-'+result['id'],'domain':result['domain'],'messages':messages,'difficulty':2})
    replay=ROOT/'replay.jsonl'
    with replay.open('x') as file:
        for row in accepted:file.write(json.dumps(row,ensure_ascii=False)+'\n')
    write_json(REPORTS/'replay-qualification-decision.json',{'training_only':True,'n':len(tasks),
        'base_correct':sum(row['correct'] for row in base['items']),'teacher_correct':sum(row['correct'] for row in teacher['items']),
        'accepted_full_base_responses':len(accepted),'rejected':rejections,'replay_sha256':file_sha256(replay),
        'distillation_decision':'Teacher qualification is descriptive. The replay arm uses only verified base responses, isolating replay from teacher substitution.',
        'limits':'Final answer/code assertions checked; explanatory prose and dialect glosses lack independent human certification.'})
    if len(accepted)<12:raise RuntimeError('Insufficient verified replay coverage')
    outcomes=[]
    for seed in (909,910):
        output=Path(f'runtime/adapters/v09-replay-{seed}')
        training_args=['scripts/rx_v09_replay_train.py','--model',paths['base'],'--data',TRAINING,'--output',output,
            '--seed',seed,'--updates',160,'--save-every',80,'--targets','all','--replay-data',replay]
        call(training_args+['--stop-after',80])
        for step in (80,160):
            checkpoint=output/f'step-{step:06}.safetensors'
            result=REPORTS/f'replay-{seed}-{step:06}-development.json'
            regression=REPORTS/f'replay-{seed}-{step:06}-regression.json'
            evaluate(paths['base'],ROOT/'development-pilot.json',result,checkpoint)
            evaluate(paths['base'],Path('runtime/v08/data-v3/development.json'),regression,checkpoint)
            decision=compare(result,regression);outcomes.append(decision)
            if step==80:
                safe=(decision['primary']['gain']>=-.02 and all(
                    (row['base']-row['candidate'])/row['n']<=.1
                    for part in ('primary','regression') for row in decision[part]['domains'].values()))
                if not safe:break
                call(training_args+['--resume',output/'step-000080.state.json'])
        if seed==909 and not any(row['passes_development'] for row in outcomes):break
    write_json(REPORTS/'replay-decision.json',{'executed':True,'outcomes':outcomes,'promoted':False,
        'change':'Half of corrected reasoning-data sequences replaced by verified full-response replay at equal optimizer and microbatch count. The matched no-replay control is v09-reason-909.'})


if __name__=='__main__':main()
