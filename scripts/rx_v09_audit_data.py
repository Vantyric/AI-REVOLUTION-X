"""Independent training-only numeric/program checks and actual sampling accounting."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
from transformers import AutoTokenizer
from revolution_x.research import file_sha256,read_jsonl,write_json
from revolution_x.sft import encode_chat
from rx_v09_code import score
from rx_v08_data import gsm_verified


def program_oracle(kind,xs,limit):
    if kind==0:return sum(value for value in xs if value>limit)
    if kind==1:return sum(value*value for value in xs)
    if kind==2:return len([value for value in xs if value%2==0])
    if kind==3:return sorted(set(xs))
    if kind==4:return xs[::-1]
    if kind==5:return sum(value for index,value in enumerate(xs) if index%2==1)
    if kind==6:return sum(xs)+limit*len(xs)
    if kind==7:return len([value for value in xs if value<0])
    raise ValueError(kind)


def main():
    rows=json.loads(Path('runtime/v09/data-v2/train.json').read_text())
    counts=Counter();failures=[]
    for row in rows:
        valid=True
        if row['domain']=='math-en':valid=gsm_verified(row);counts['gsm8k_rational_annotations']+=1
        elif row['domain']=='arabic-math':
            _,shift,kind,a,b,c=row['semantic_key']
            expected=[a*b-c,a*(b-c),a,a+c][kind]
            valid=str(expected)==row['answer'];counts['authored_math_independent_formulas']+=1
        elif row['domain']=='python-code':
            _,shift,kind,limit,subtask=row['semantic_key']
            tests=[]
            for xs in ([],[-limit,-1,0,limit,limit+1,limit+1],[2*limit,-4,7,2*limit]):
                expected=program_oracle(kind,xs,limit)
                tests.append(f"assert {row['answer']}({xs}) == {expected!r}")
            valid=score(row['training_answer'],row['answer'],tests);counts['code_with_independent_boundary_oracles']+=1
        if not valid:failures.append(row['id'])
    model=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False)
    training=read_jsonl('runtime/v09/context-data-v2/train.jsonl')
    lengths=[len(encode_chat(tok,row['messages'])[0]) for row in training]
    by_domain=defaultdict(list)
    for index,row in enumerate(training):by_domain[row['domain']].append(index)
    domains=sorted(by_domain);plans=[]
    for seed in (909,910):
        rng=random.Random(seed)
        plan=[rng.choice(by_domain[domains[i%len(domains)]]) for i in range(320)]
        tokens=sum(lengths[index] for index in plan)
        report=Path(f'runtime/adapters/v09-sft-{seed}/experiment-through-000160.json')
        measured=json.loads(report.read_text())['consumed_training_tokens'] if report.exists() else None
        if measured is not None:assert measured==tokens
        plans.append({'seed':seed,'planned_sequence_tokens':tokens,'reported_sequence_tokens':measured,
            'unique_training_examples':len(set(plan)),'microbatches':len(plan),
            'domain_visits':dict(Counter(training[index]['domain'] for index in plan))})
    write_json('reports/v09/training-data-audit.json',{'checks':dict(counts),'failures':failures,
        'training_rows':len(training),'maximum_sequence_tokens':max(lengths),'dataset_sequence_tokens':sum(lengths),
        'sampling_plans':plans,'train_sha256':file_sha256(Path('runtime/v09/context-data-v2/train.jsonl')),
        'limits':'Independent executable/numeric targets checked; natural-language explanations, context appropriateness and general semantic deduplication remain incompletely verified.'})
    print(dict(counts),'failures',len(failures),'max tokens',max(lengths),flush=True)
    if failures:raise RuntimeError('Training reference audit failed')


if __name__=='__main__':main()
