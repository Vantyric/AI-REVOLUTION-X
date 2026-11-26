"""Replace unsupported generic rationale with executable trace witnesses and task contracts."""
import json
from pathlib import Path
import shutil
from transformers import AutoTokenizer
from revolution_x.research import read_jsonl,file_sha256,write_json
from revolution_x.sft import encode_chat

CONTRACTS={
 'python-code':'Return only the requested complete Python function. Do not add explanations, examples or Final markers.',
 'code-trace':'Trace the supplied Python program. Show its actual intermediate values, then end with Final: and the printed result.',
 'arabic-math':'Solve the stated mathematics. Show the calculations, then end with Final: and the numeric answer.',
 'math-en':'Solve the mathematics problem. Show the calculations and end with Final: and the numeric answer.',
 'arabic-instruction':'Follow the exact user format. For JSON output only JSON, without markdown, explanations or Final markers.',
 'logic':'Solve the ordering constraints. Return only the answer requested by the user.',
 'iraqi-comprehension':'Interpret the expression in context. Explain briefly and finish with Final: and the option letter.'}


def witness(raw):
    _,shift,kind,a,b,c=raw['semantic_key']
    assert shift==0
    values=[a,-b,c,a]
    if kind==0:
        selected=[v for v in values if v>0];intermediate=[v*v for v in selected]
        explanation=f'القيم الموجبة هي {selected}. مربعاتها {intermediate} ومجموعها {sum(intermediate)}.'
        answer=sum(intermediate)
    elif kind==1:
        ordered=sorted(values);intermediate=ordered[1:-1];answer=sum(intermediate)
        explanation=f'بعد الترتيب: {ordered}. نحذف الأول والأخير فتبقى {intermediate}. مجموعها {answer}.'
    elif kind==2:
        intermediate=[index*value for index,value in enumerate(values)];answer=sum(intermediate)
        explanation=f'نضرب كل قيمة في فهرسها بدءاً من الصفر: {intermediate}. المجموع {answer}.'
    else:
        intermediate=sorted(set(values));answer=max(intermediate)-min(intermediate)
        explanation=f'القيم الفريدة هي {intermediate}. الأكبر {max(intermediate)} ناقص الأصغر {min(intermediate)} يساوي {answer}.'
    assert str(answer)==raw['answer']
    return explanation+'\nFinal: '+str(answer),{'id':raw['id'],'input':values,'kind':kind,'intermediates':intermediate,'answer':answer}


def main():
    source=Path('runtime/v09/context-data-v2');output=Path('runtime/v09/reasoning-data')
    output.mkdir(exist_ok=False)
    lookup={row['id']:row for row in json.loads(Path('runtime/v09/data-v2/train.json').read_text())}
    tok=AutoTokenizer.from_pretrained(json.loads(Path('runtime/v08/paths.json').read_text())['base'],local_files_only=True,trust_remote_code=False)
    proofs=[];rows=[]
    for row in read_jsonl(source/'train.jsonl'):
        if row['domain'] in CONTRACTS:row['messages'][0]['content']=CONTRACTS[row['domain']]
        if row['domain']=='code-trace':
            row['messages'][-1]['content'],proof=witness(lookup[row['id']]);proofs.append(proof)
        encode_chat(tok,row['messages']);rows.append(row)
    with (output/'train.jsonl').open('x') as file:
        for row in rows:file.write(json.dumps(row,ensure_ascii=False)+'\n')
    # Validation is deliberately unchanged, so NLL remains comparable to the first arms.
    shutil.copy2(source/'valid.jsonl',output/'valid.jsonl')
    write_json(output/'trace-witnesses.json',proofs)
    write_json(output/'manifest.json',{'source_train_sha256':file_sha256(source/'train.jsonl'),
        'train_sha256':file_sha256(output/'train.jsonl'),'valid_sha256':file_sha256(output/'valid.jsonl'),
        'rows':len(rows),'verified_trace_witnesses':len(proofs),'contracts':CONTRACTS,
        'intervention':'Composite data-quality repair: task-specific system instructions plus actual arithmetic trace intermediates. This does not isolate those two components.',
        'held_out_payloads_modified':False,'human_review':False})
    print('Reasoning data:',len(rows),'rows,',len(proofs),'verified trace witnesses',flush=True)


if __name__=='__main__':main()
