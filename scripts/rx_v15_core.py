"""Strict, deterministic dispatch with per-request state and independent checks."""
from rx_v14_core import clean,extract,safe_calc,Router
from rx_v15_common import *
from concurrent.futures import ThreadPoolExecutor
from rx_v15_skills import apply,skills
CANDIDATE='97267515773bb0596adc7709af0942b46f84dad4aad11a35e29a0c725b17a65f'
def candidate(text):
    parts=clean(text).split()
    if len(parts)!=3 or parts[0] not in skills or not all(re.fullmatch('[0-9]{1,2}',v) and int(v)<32 for v in parts[1:]):raise ValueError()
    f=P/'skill-isolated-1301/heads.npy'
    if sha(f)!=CANDIDATE:raise ValueError()
    a=np.load(f,allow_pickle=False)
    return str(apply(a,parts[0],int(parts[1]),int(parts[2])))
def arithmetic(text):
    s=clean(text)
    g=re.fullmatch(r'(gcd|lcm|greatest common divisor|least common multiple|القاسم المشترك الأكبر|المضاعف المشترك الأصغر)(?: of| للعددين)?\s+([0-9]{1,6})(?:\s*(?:و|and|,|،)\s*|\s+)([0-9]{1,6})',s)
    if g:
        name,x,y=g.groups();a,b=int(x),int(y);u,v=a,b
        while v:u,v=v,u%v
        l=name.startswith(('l','المضاعف'))
        ref=math.lcm(a,b) if l else math.gcd(a,b)
        if ref!=((a*b//u if u else 0) if l else u):raise ValueError()
        return 'LCM' if l else 'GCD',str(ref)
    k,arg=extract(text)
    if k==1:return 'Calculator',safe_calc(arg)
def typed(s):
    t=clean(s);pair=arithmetic(s)
    if pair:return pair[1]
    g=re.fullmatch(r'(sum|min|max|median|unique|sort|range|sum-even|count|reverse) ((?:-?[0-9]{1,6} ){0,49}-?[0-9]{1,6})',t)
    if not g:raise ValueError()
    a=list(map(int,g[2].split()))
    return str({'sum':sum,'min':min,'max':max,'median':statistics.median,'unique':lambda x:len(set(x)),
        'sort':lambda x:sorted(x),'range':lambda x:max(x)-min(x),'sum-even':lambda x:sum(i for i in x if i%2==0),
        'count':len,'reverse':lambda x:x[::-1]}[g[1]](a))
def mixed(lines):
    if len(lines)!=10:raise ValueError()
    with ThreadPoolExecutor(max_workers=4) as pool:return list(pool.map(typed,lines))
def evidence(text):
    docs=text.strip().splitlines()
    if not 1<=len(docs)<=100:raise ValueError()
    items=[]
    for i,s in enumerate(docs,1):
        m=re.fullmatch(r'(?:rev|نسخة)\s+([0-9]{1,6})\s*[:=]\s*(.{1,180})',s.strip())
        if not m:raise ValueError()
        items.append((int(m[1]),m[2].strip(),str(i)))
    latest=max(a[0] for a in items);matches=[a for a in items if a[0]==latest]
    vals=set(a[1] for a in matches)
    value=matches[0][1] if len(vals)==1 else 'تعارض، لا يمكن الحسم'
    return f'النسخة {latest} · {value}\nالأسطر المؤيدة أو المتعارضة '+', '.join(a[2] for a in matches)
def route(text):
    try:
        t=clock();v=arithmetic(text)
        if v:return dict(engine='RX '+v[0],params=0,text=v[1],systems=['قواعد محددة','تحقق مزدوج'],verify_s=clock()-t)
        if clean(text) in ('سجل المشروع version','project record version','سجل version'):
            return dict(engine='RX Project Record',params=0,text='1.5',systems=['سجل النسخة البحثية'])
    except (ValueError,KeyError,TypeError,ArithmeticError,RecursionError,SyntaxError):pass
def calibrate():
    job=Run('gate','calibration',1501)
    rows=[]
    for j in range(10):
        a,b=j*3+85,j+12
        for q,y in [(f'gcd {a} {b}',math.gcd(a,b)),(f'المضاعف المشترك الأصغر للعددين {b} و{a}',math.lcm(a,b)),
                    (f'calculate {a} * ({b} - 1)',a*(b-1)),(f'شكد {a} - {b}',a-b),
                    (f'why gcd {a} {b}',None),(f'اكتب شلون اضرب {a} * {b}',None),
                    (f'print({a}+{b})',None),(f'give two estimates of {a} - {b}',None)]:
            v=route(q);out=v and v['text'];rows.append(dict(q=q,wanted=None if y is None else str(y),got=out))
    save(job.path/'calls.json',rows);assert all(r['got']==r['wanted'] for r in rows)
    job.finish(checked=len(rows),supported=40,wrong=0)
if __name__=='__main__':calibrate()
def inventory(s):
    f=P/'digits-1301/weights.json'
    if sha(f)!='e603c71f9dffbe185c924f023eca2b92b8396adeca0db8ce9505e4190a69f7b6':raise ValueError()
    weights=read(f);terms=clean(s).split()
    if terms[:1]==['i']:terms=terms[1:]
    if len(terms)%2 or not 4<=len(terms)<=18 or terms[0] not in ('have','عندي'):raise ValueError()
    gold=val=0
    for j in range(0,len(terms),2):
        op,n=terms[j:j+2]
        if op not in weights or j and op in ('have','عندي') or not re.fullmatch('[0-9]{1,3}',n):raise ValueError()
        gold+=int(n)*(1 if op in ('have','عندي','received','أخذت','استلمت') else -1)
        val+=float(weights[op])*int(n)
    if round(val)!=gold:raise ValueError()
    return str(gold)
