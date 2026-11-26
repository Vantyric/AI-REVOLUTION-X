"""Preserve generated outputs and report an explicit stricter grading audit."""
from collections import Counter
import json
from pathlib import Path
from rx_v08_eval import grade
from revolution_x.research import file_sha256,write_json


def main():
    rows={row['id']:row for row in json.loads(Path('runtime/v08/public-fair.json').read_text())}
    for source in sorted(Path('reports/v08').glob('public-*.json')):
        if source.stem.endswith(('-rescore','.config')):continue
        original=json.loads(source.read_text())
        if 'items' not in original:continue
        changed=[]
        for item in original['items']:
            passed=grade(rows[item['id']],item['prediction'])
            if passed!=item['correct']:changed.append(item['id'])
            item['original_correct']=item['correct'];item['correct']=passed
        totals=Counter(item['domain'] for item in original['items'])
        hits=Counter(item['domain'] for item in original['items'] if item['correct'])
        original.update(source_report=source.name,source_report_sha256=file_sha256(source),
            grader_sha256=file_sha256('scripts/rx_v08_eval.py'),grading_changes=changed,
            grading_audit='Numeric Final lines must be unambiguous; JSON boolean and numeric types differ.',
            domains={domain:{'correct':hits[domain],'n':n} for domain,n in totals.items()})
        write_json(source.with_name(source.stem+'-rescore.json'),original)
        print(source.name,'grading_changes',changed,original['domains'])


if __name__=='__main__':main()
