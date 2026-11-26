"""Freeze the descriptive public suite using the preserved v0.7 IDs."""
import argparse
import json
from pathlib import Path
from revolution_x.research import file_sha256,write_json


def main(output):
    source=Path('runtime/v07-data')
    rows=json.loads((source/'public_qa.json').read_text())
    for row in rows:
        if row['domain']=='gsm8k':row['scorer']='number'
        elif row['domain']=='bbh-logic':
            row['domain']='bbh-explained';row['scorer']='choice'
            row['messages'][0]['content']='Solve the ordering problem. Give the final option letter after Final: on a separate line.'
        elif row['domain']=='mmmlu-ar':row['scorer']='choice'
    for name in ('mbpp_qa.json','ifeval_qa.json'):
        rows.extend(json.loads((source/name).read_text()))
    write_json(output,rows)
    print(output,file_sha256(output),len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
