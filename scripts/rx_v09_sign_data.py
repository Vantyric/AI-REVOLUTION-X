"""Training-only sign counterexamples address a measured retention distribution shift."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
from transformers import AutoTokenizer
from revolution_x.research import file_sha256,read_jsonl,write_json
from revolution_x.sft import encode_chat
from rx_v09_reasoning import witness
from rx_v09_code import score


def program_hash(text):
    if 'values =' not in text:return None
    try:tree=ast.parse(text[text.index('values ='):])
    except SyntaxError:return None
    return hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()


def main():
    source=Path('runtime/v09/reasoning-data');output=Path('runtime/v09/sign-balanced-data')
    output.mkdir(exist_ok=False)
    lookup={r['id']:r for r in json.loads(Path('runtime/v09/data-v2/train.json').read_text())}
    protected=set()
    for directory in ('runtime/v08/data-v3','runtime/v09/data-v2'):
        for name in ('validation','development','confirmation','final_locked'):
            for row in json.loads((Path(directory)/(name+'.json')).read_text()):
                key=program_hash(row.get('question',''))
                if key:protected.add(key)
    tok=AutoTokenizer.from_pretrained(json.loads(Path('runtime/v08/paths.json').read_text())['base'],local_files_only=True,trust_remote_code=False)
    rows=[];proofs=[];collisions=0
    expressions=['sum(x*x for x in values if x > 0)','sum(sorted(values)[1:-1])',
        'sum(i*x for i,x in enumerate(values))','max(set(values))-min(set(values))']
    for row in read_jsonl(source/'train.jsonl'):
        if row['domain']=='code-trace' and int(row['id'].rsplit('-',1)[-1])%2==0:
            raw=copy.deepcopy(lookup[row['id']]);_,shift,kind,a,b,c=raw['semantic_key']
            values=[a,b,c,a]
            new_question=row['messages'][1]['content'].replace(str([a,-b,c,a]),str(values))
            if program_hash(new_question) in protected:collisions+=1
            else:
                expected=(sum(v*v for v in values if v>0),sum(sorted(values)[1:-1]),
                    sum(index*v for index,v in enumerate(values)),max(values)-min(values))[kind]
                reference=f'def trace():\n    values = {values}\n    return {expressions[kind]}'
                assert score(reference,'trace',[f'assert trace() == {expected}'])
                raw['semantic_key'][4]=-b;raw['answer']=str(expected);raw['id']+='-positive'
                answer,proof=witness(raw)
                row['id']=raw['id'];row['messages'][1]['content']=new_question;row['messages'][-1]['content']=answer
                proofs.append(proof)
        encode_chat(tok,row['messages']);rows.append(row)
    with (output/'train.jsonl').open('x') as file:
        for row in rows:file.write(json.dumps(row,ensure_ascii=False)+'\n')
    shutil.copy2(source/'valid.jsonl',output/'valid.jsonl')
    write_json(output/'positive-trace-witnesses.json',proofs)
    write_json(output/'manifest.json',{'source_sha256':file_sha256(source/'train.jsonl'),
        'train_sha256':file_sha256(output/'train.jsonl'),'rows':len(rows),'positive_counterexamples':len(proofs),
        'protected_program_collisions_avoided':collisions,
        'change':'Only half of training trace inputs switch the second value from negative to positive, with reverified intermediate values and answers. Validation and every evaluation payload remain unchanged.',
        'decontamination':'AST program fingerprints from held-out prompts used only for denial, never their answers.'})
    print('Verified positive-sign counterexamples:',len(proofs),'protected collisions:',collisions,flush=True)


if __name__=='__main__':main()
