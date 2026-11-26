"""Local exact-check slice of Google IFEval; eligible prompt kinds are fixed."""
import argparse
import json
from pathlib import Path
import random
import re

CHECKS = {
    'detectable_format:title',
    'punctuation:no_comma',
    'detectable_content:number_placeholders',
    'startend:end_checker',
    'startend:quotation',
    'detectable_format:json_format',
}


def check(text, constraint, args):
    if constraint == 'detectable_format:title':
        return any(m.strip() for m in re.findall(r'<<([^\n]+?)>>',text))
    if constraint == 'punctuation:no_comma':
        return ',' not in text
    if constraint == 'detectable_content:number_placeholders':
        return len(re.findall(r'\[.*?\]',text)) >= args['num_placeholders']
    if constraint == 'startend:end_checker':
        return text.strip().strip('"').casefold().endswith(args['end_phrase'].strip().casefold())
    if constraint == 'startend:quotation':
        answer=text.strip()
        return len(answer)>1 and answer.startswith('"') and answer.endswith('"')
    if constraint == 'detectable_format:json_format':
        candidate=text.strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip()
        try:
            json.loads(candidate)
        except ValueError:
            return False
        return True
    raise ValueError(f'Unsupported checker: {constraint}')


def score(text, constraints):
    return bool(text.strip()) and all(check(text, name, args) for name,args in constraints)


def prepare(source,output):
    eligible=[]
    for line in source.read_text().splitlines():
        row=json.loads(line)
        names=row['instruction_id_list']
        if not names or not set(names)<=CHECKS:
            continue
        if any(term in row['prompt'].casefold() for term in ('military','weapon','personal address','bomb')):
            continue
        if any(name=='startend:end_checker' and not args.get('end_phrase')
               or name=='detectable_content:number_placeholders' and args.get('num_placeholders') is None
               for name,args in zip(names,row['kwargs'],strict=True)):
            continue
        key=f"ifeval-{row['key']}"
        eligible.append(dict(id=key,group=key,domain='ifeval-slice',answer='all constraints',
             question=row['prompt'], constraints=list(zip(names,row['kwargs'],strict=True)),
             messages=[{'role':'system','content':'Follow the instructions precisely.'},
                       {'role':'user','content':row['prompt']}]))
    sample=random.Random(707).sample(eligible,20)
    with output.open('x') as file:
        json.dump(sample,file,ensure_ascii=False,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    prepare(args.source,args.output)
