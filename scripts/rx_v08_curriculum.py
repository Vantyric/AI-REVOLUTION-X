"""Prepare a transparent length/structure curriculum without changing examples."""
import ast
import json
from pathlib import Path
from collections import Counter
from revolution_x.research import file_sha256,write_json


def main():
    source=Path('runtime/v08/data-v3')
    output=Path('runtime/v08/curriculum-v3-data')
    output.mkdir(exist_ok=False)
    rows=[json.loads(line) for line in (source/'train.jsonl').read_text().splitlines()]
    counts=Counter()
    for row in rows:
        target=row['messages'][-1]['content']
        if row['domain'] in {'direct','calc','iraqi-comprehension'}:
            stage=1
        elif row['domain']=='python-code':
            nodes=len(list(ast.walk(ast.parse(target))))
            stage=min(4,2+nodes//40)
        elif row['domain']=='math-en':
            stage=min(4,1+target.count('=')//2+len(target)//500)
        else:
            stage=2 if len(target)<100 else 3
        row['difficulty']=stage
        counts[stage]+=1
    with (output/'train.jsonl').open('x') as file:
        for row in rows:file.write(json.dumps(row,ensure_ascii=False)+'\n')
    (output/'valid.jsonl').write_bytes((source/'valid.jsonl').read_bytes())
    write_json(output/'manifest.json',{'source_sha256':file_sha256(source/'train.jsonl'),
        'training_sha256':file_sha256(output/'train.jsonl'),'stage_counts':dict(counts),
        'content_changes':0,'stages':{'1':'Foundation','2':'Intermediate','3':'Advanced','4':'Expert-proxy','5':'Research-level-empty'},
        'limits':'Difficulty is an explicit syntax and length heuristic. The expert proxy does not establish human expert difficulty. No research-level examples are claimed.'})
    print('Curriculum stage counts',dict(counts))


if __name__=='__main__':main()
