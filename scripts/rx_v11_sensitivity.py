"""Post-hoc last-line sensitivity. Preserve primary results and raw texts."""
from rx_v11_analysis import P, re, sys, json, measures, DIGITS, write_json, paired_comparison
def expanded(r):
    if measures(r)['content']:return True
    lines=r['prediction'].translate(DIGITS).strip().splitlines()
    if not lines:return False
    line=lines[-1].replace('*','').strip().lstrip('✅ ').strip().rstrip('.!')
    m=re.fullmatch(r'(?:(?:Final(?: answer)?|Answer|إذًا|إذن|الجواب|الإجابة|النتيجة)\s*[:：]\s*)?([+-]?\d+|\d\d:\d\d|[A-Za-z]+|[ء-ي]+)(?:\s*\([ء-ي]+\))?',line,re.I)
    return bool(m and m[1].casefold()==str(r['answer']).casefold())
def analyze(work,names):
    results={}
    for name in names:
        b=json.loads((work/(name+'.json')).read_text())
        restored=[]
        for r in b['items']:
            old=measures(r)['content']
            r['correct']=expanded(r)
            if not old and r['correct']:restored.append(r['id'])
        if name==names[0]:a=b
        assert [(r['id'],r['question'],r['answer']) for r in a['items']]==[(r['id'],r['question'],r['answer']) for r in b['items']]
        p=paired_comparison(a,dict(b,dataset_sha256=a['dataset_sha256']),seed=1112)
        results[name]=dict(p,extra=restored,correct=sum(r['correct'] for r in b['items']))
        print(name,results[name]['correct'],p['grouped_ci95'])
    return results
if __name__=='__main__':
    work=P(sys.argv[1])
    results=dict(development=analyze(work,['base','budget','deliberate']),
        transfer=analyze(work/'transfer',['budget','deliberate','marker-only']))
    write_json(work/'sensitivity.json',results)
