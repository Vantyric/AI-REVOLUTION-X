"""Post-hoc format/content diagnosis. Never used for checkpoint selection."""
import json
from pathlib import Path
import re
from collections import defaultdict
from revolution_x.research import write_json


def same_json(left,right):
    return json.dumps(left,sort_keys=True,ensure_ascii=False,allow_nan=False)==json.dumps(right,sort_keys=True,ensure_ascii=False,allow_nan=False)


def content_correct(row,item):
    if item['correct']:return True
    prediction=item['prediction'].strip()
    marked=re.findall(r'(?im)^\s*(?:Final(?: answer)?|Answer|الجواب|النتيجة)\s*[:：]\s*(.+?)\s*$',prediction)
    if row.get('scorer') in {'exact','choice'} and marked:
        return marked[-1].strip(' *.')==row['answer']
    if row.get('scorer')=='json':
        candidates=[]
        decoder=json.JSONDecoder()
        for index,ch in enumerate(prediction):
            if ch not in '{[':continue
            try:
                value,end=decoder.raw_decode(prediction[index:])
                candidates.append((index+end,value))
            except ValueError:continue
        if candidates:
            last=max(candidates,key=lambda candidate:candidate[0])[1]
            try:return same_json(last,row['answer'])
            except (ValueError,TypeError):return False
    return False


def main():
    data=json.loads(Path('runtime/v08/data-v3/development.json').read_text())
    lookup={row['id']:row for row in data}
    outcomes=[]
    for path in sorted(Path('reports/v08').glob('*-development.json')):
        report=json.loads(path.read_text())
        domains=defaultdict(lambda:{'n':0,'primary_correct':0,'content_diagnostic_correct':0})
        for item in report['items']:
            domain=domains[item['domain']]
            domain['n']+=1;domain['primary_correct']+=int(item['correct'])
            domain['content_diagnostic_correct']+=int(content_correct(lookup[item['id']],item))
        outcomes.append({'report':path.name,'domains':dict(domains)})
    write_json('reports/v08/posthoc-content-audit.json',{'posthoc':True,'used_for_selection':False,
        'method':'Extract a terminal answer marker or the last complete JSON value. The primary pass/fail reports stay intact.',
        'limitations':'This diagnoses formatting errors for deterministic tasks. It is not a human semantic assessment.',
        'reports':outcomes})


if __name__=='__main__':main()
