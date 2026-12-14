"""Omega typed local operations. No string dispatch to a shell or general expression interpreter."""
from rx_v14_common import *
from rx_v12_data import expr
from concurrent.futures import ThreadPoolExecutor
import hashlib
RECORD={'version':'1.4','release':'1.0.0-rc.1','ram':'24','deadline':'2026-12-20','start':'2026-12-25'}
def clean(s):
    return ' '.join(s.lower().translate(str.maketrans('٠١٢٣٤٥٦٧٨٩×÷−','0123456789*/-')).strip().rstrip('؟?').split())
def features(s):
    t=' '+clean(s)+' ';v=np.zeros(512)
    for a in re.findall(r'[a-z]+|[\u0621-\u064a]+|\d+|[-+*/%()]',t):
        if a.isdigit():a='NUM'
        i=int.from_bytes(hashlib.sha256(a.encode()).digest()[:2],'big')%512;v[i]+=1
    return v/max(1.,np.linalg.norm(v))
def route_train():
    rows=[]
    for a in range(9,34):
        rows.extend([(s,1) for s in [f'احسب {a} + 6',f'كم يساوي {a} * 3',f'شكد {a} - 2',f'compute ({a}+2)*5',f'{a}%4',f'what is {a} + 3']])
        rows.extend([(s,0) for s in [f'اكتب لي قصة من {a} سطر',f'why is {a} a number',f'وضح لي شلون احسب {a}',f'print({a} + 2) in python']])
    for k in RECORD:
        rows.extend([(s,2) for s in [f'سجل المشروع {k}',f'project record {k}',f'سجل {k}']])
    for s in ['hello','شكرا','شلونك','what is your name','هل يمكن ان تكتب','اشرح لي','اكتب كود','شكد الساعة','compute something interesting']:rows.append((s,0))
    X=np.stack([features(s) for s,_ in rows]);y=np.eye(3)[[y for _,y in rows]]
    return np.linalg.solve(X.T@X+.3*np.eye(X.shape[1]),X.T@y)
def extract(s):
    t=clean(s)
    match=re.fullmatch(r'(?:احسب|شكد|كم يساوي|compute|what is|calculate)?\s*([0-9 +*%()/-]{1,90})',t)
    if match and not re.search(r'(?<!/)/(?!/)',match[1]):return 1,match[1].strip()
    match=re.fullmatch(r'(?:سجل المشروع|سجل|project record)\s+([a-z]+)',t)
    if match and match[1] in RECORD:return 2,match[1]
    return 0,None
def safe_calc(t):
    if not re.fullmatch(r'[0-9 +%*/()-]{1,90}',t):raise ValueError()
    # Independent precedence-reduction cross-check against the closed AST evaluator.
    gold=expr(t,0)
    toks=re.findall(r'\d+|//|.',t.replace(' ',''));i=0
    def parse(p=0):
        nonlocal i
        if i>=len(toks):raise ValueError()
        a=toks[i];i+=1
        if a=='(':
            v=parse()
            if i>=len(toks) or toks[i]!=')':raise ValueError()
            i+=1
        elif a=='-':v=-parse(3)
        else:v=int(a)
        while i<len(toks):
            op=toks[i];q={'+':1,'-':1,'*':2,'//':2,'%':2}.get(op,-1)
            if q<p:break
            i+=1;rhs=parse(q+1)
            if op=='+':v+=rhs
            if op=='-':v-=rhs
            if op=='*':v*=rhs
            if op=='//':v//=rhs
            if op=='%':v%=rhs
        return v
    y=parse()
    if i!=len(toks) or y!=gold:raise ValueError()
    return str(y)
class Router:
    def __init__(self):self.W=route_train()
    def answer(self,s,learned=True,allowed=(1,2)):
        t=clock();k,arg=extract(s);guess=int(np.argmax(features(s)@self.W)) if learned else k
        routed=clock()-t;now=clock()
        if k and k==guess and k in allowed:
            try:
                if k==1:y=safe_calc(arg)
                else:y=RECORD[arg]
            except (ValueError,ArithmeticError,KeyError,TypeError,SyntaxError,RecursionError):return None
            return dict(text=y,engine='verified-math' if k==1 else 'project-record',route_s=routed,verify_s=(clock()-now if k==1 else 0.),retrieval_s=(clock()-now if k==2 else 0.))
        return None
def choose(line):
    # One operator prompt with user-supplied integer alternatives.
    parts=line.split('|')
    if len(parts)!=2:return 'استخدم تعبيراً حسابياً ثم | ثم أعداداً تفصلها مسافات'
    k,t=extract(parts[0]);options=parts[1].split()
    if k!=1 or not 1<=len(options)<=1000 or any(re.fullmatch('-?[0-9]{1,14}',s) is None for s in options):return 'المدخل خارج نطاق المقارنة'
    ans=int(safe_calc(t));a=np.array(list(map(int,options)),dtype=np.int64);idx=np.flatnonzero(a==ans)
    return f'الجواب المتحقق {ans}، عدد البدائل المطابقة {len(idx)}، أول موقع {idx[0]+1 if len(idx) else "غير موجود"}'
def ten(inputs):
    if len(inputs)!=10:raise ValueError('تتطلب الدفعة عشرة تعبيرات')
    items=[extract(t) for t in inputs]
    if any(k!=1 for k,_ in items):raise ValueError('الدفعة تدعم الحساب الصحيح فقط')
    # Independent verification workers. Actual arithmetic vectorization measured separately.
    with ThreadPoolExecutor(max_workers=4) as ex:return list(ex.map(safe_calc,[v for k,v in items]))
def benchmark():
    root=P/'routing';root.mkdir()
    box=Router();np.save(root/'weights.npy',box.W)
    rows=[]
    for j in range(10):
        a,b=127+j,11+j
        for p,y in [(f'احسب ({a} + {b}) * 9',9*(a+b)),(f'شكد {a} * {b}',a*b),(f'compute {a} // {b}',a//b),(f'{a} - {b} + 7',a-b+7)]:
            rows.append((p,str(y)))
        rows.append((f'اشرح معنى {a}+{b}',None));rows.append((f'Explain this expression {a} * {b}',None))
    for k,y in RECORD.items():
        for p in ['سجل ','project record ']:rows.append((p+k,y))
    scores={}
    for method in ('fixed','learned'):
        t=clock();r=[box.answer(s,method=='learned') for s,y in rows];spent=clock()-t
        scores[method]=dict(n=len(rows),hits=sum((v and v['text'])==y for v,(_,y) in zip(r,rows)),seconds=spent,wrong=sum(bool(v and v['text']!=y) for v,(_,y) in zip(r,rows)))
    save(root/'result.json',scores);print(scores)
if __name__=='__main__':benchmark()
