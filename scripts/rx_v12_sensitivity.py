"""Exploratory sensitivity only, always separate from the registered scorer."""
from rx_v12_data import *
def parse(line):
    # One final numeric claim with no second choice. No answer-dependent extraction.
    line=line.strip().splitlines()[-1] if line.strip() else ''
    s=line.replace('*','').strip().lstrip('✅ ').strip().rstrip('.!')
    m=re.fullmatch(r'(?:answer|result|final answer|end minute|finish minute|latest start minute|total minutes|net cost|الإجابة|الجواب)\s*:\s*(-?\d+)',s,re.I)
    if m:return m[1]
    m=re.fullmatch(r'[-+*/×÷()\d\s]+?=\s*(-?\d+)',s)
    if m:return m[1]
    m=re.fullmatch(r'(?:\$|\\\[)?\s*\\boxed\{(-?\d+)\}\s*(?:\$|\\\])?',s)
    if m:return m[1]
    return extract(s)
if __name__=='__main__':
    x={r['id']:r for r in read(P/'budget.json')};out={}
    for tag in ['base-dev-direct','base-dev-short','base-dev-long','budget-direct','budget-short','placed-direct','v11-full','replay-full']:
        raw=[json.loads(line) for line in (P/(tag+'.jsonl')).read_text().splitlines()]
        rows=[dict(id=r['id'],readout=parse(r['text']),correct=parse(r['text'])==x[r['id']]['answer'],n=r['n']) for r in raw if r['id'] in x]
        assert len(rows)==60
        grades=[r for r in read(P/(tag+'.json'))['grades'] if r['id'] in x]
        out[tag]=dict(n=60,primary=sum(r['primary'] for r in grades),semantic=sum(r['semantic'] for r in grades),wide=sum(r['correct'] for r in rows),tokens=sum(r['n'] for r in rows),raw=rows)
        print(tag,list(out[tag].values())[:5])
    save(P/'budget-sensitivity.json',out)
