"""Independent arithmetic-witness and executable-reference audit of training data."""
import json
from pathlib import Path
import re
from fractions import Fraction
from revolution_x.research import file_sha256,write_json
from rx_v08_data import arithmetic,gsm_verified
from rx_v07_code import score
from rx_v08_eval import grade


def main():
    source=Path('runtime/v08/data-v3/train.json')
    rows=json.loads(source.read_text())
    counts={};failures=[]
    for row in rows:
        domain=row['domain']
        passed=True
        method='authored deterministic target; human semantic review pending'
        if domain=='math-en':
            passed=gsm_verified(row);method='Fraction arithmetic over all GSM8K annotations and final result'
        elif domain=='arabic-math':
            proof=row['training_answer'].replace('×','*').replace('÷','/').replace('−','-')
            equations=re.findall(r'([0-9][0-9 ()+*/.\-]*?)\s*=\s*([-+]?\d+(?:\.\d+)?)',proof)
            passed=bool(equations)
            for expression,result in equations:
                passed=passed and arithmetic(expression.strip())==Fraction(result)
            passed=passed and equations[-1][1]==row['answer']
            method='Independent Fraction parser over displayed arithmetic equations'
        elif domain=='python-code':
            passed=score(row['training_answer'],row['answer'],row['tests'])
            method='Isolated restricted Python assertions'
        answer=row.get('training_answer',row['answer'])
        if not isinstance(answer,str):answer=json.dumps(answer,ensure_ascii=False,separators=(',',':'))
        if domain!='math-en' and not grade(row,answer):passed=False
        if not passed:failures.append(row['id'])
        entry=counts.setdefault(domain,{'n':0,'passed':0,'method':method})
        entry['n']+=1;entry['passed']+=int(passed)
    write_json('reports/v08/training-data-verification.json',{'data_sha256':file_sha256(source),
        'domains':counts,'failures':failures,'test_answers_opened':False,
        'limits':'Natural-language question semantics and dialect labels lack external human review. The audit covers training data only.'})
    print(counts,'failures',failures,flush=True)
    if failures:raise SystemExit(3)


if __name__=='__main__':main()
