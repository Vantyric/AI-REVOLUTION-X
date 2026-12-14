"""RX12 synthetic development generator and bounded evaluator. Never eval model text."""
from pathlib import Path
import math,json,re,random,ast,operator,hashlib,collections
P=Path('runtime/v12')
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    with Path(p).open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def expr(s,x):
    if not 0<len(s)<=100:raise ValueError()
    def walk(t):
        if type(t)==ast.Name and t.id=='x':return x
        if type(t)==ast.Constant and type(t.value)==int and abs(t.value)<10000:return t.value
        if type(t)==ast.UnaryOp and type(t.op)==ast.USub:return -walk(t.operand)
        if type(t)==ast.BinOp:
            v={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Mod:operator.mod,ast.FloorDiv:operator.floordiv}[type(t.op)](walk(t.left),walk(t.right))
            if abs(v)<10**12:return v
        raise ValueError()
    return walk(ast.parse(s,mode='eval').body)
def extract(t):
    line=t.strip().splitlines()[-1] if t.strip() else ''
    return re.sub(r'^(?:result|answer|final|النتيجة|الإجابة)\s*[:=]\s*','',line.strip().strip('\x60*'),flags=re.I).strip().strip('\x60*')
def judge(r,t,route='direct'):
    v=extract(t)
    code=r['domain']=='code'
    def valid(z):
        if code:
            try:return [expr(z,x) for x in r['xs']]
            except (SyntaxError,ArithmeticError,ValueError,TypeError,KeyError,RecursionError):return None
        return z if re.fullmatch(r'-?\d+',z) else None
    raw=t.strip()
    y=valid(v)
    expected=r['ys'] if code else r['answer']
    sem=y==expected
    fmt=(valid(raw)!=None if route=='direct' else bool(re.fullmatch(r'RESULT: .+',raw.splitlines()[-1] if raw else '')) and y!=None)
    return dict(extracted=v,semantic=sem,format=fmt,primary=bool(sem and fmt),execution=sem if code else None,reasoning=None)
def messages(r,route='direct'):
    role={'direct':'Output only the requested value. No prose or labels.',
          'short':'Think in one short line. End with a separate line RESULT: value',
          'long':'Work step by step. Verify the calculation. Within 45 tokens finish on a separate line RESULT: value'}[route]
    return [{'role':'system','content':role},{'role':'user','content':r['prompt']}]
def build(split,n,seed,training=False):
    rng=random.Random(seed); rows=[]
    for i in range(n):
        a,b,c=rng.sample(range(12,99),3); k=rng.randint(3,9)
        z=rng.sample(range(2,98),7)
        def add(d,f,p,u,v):
            assert u==v,(d,f,u,v)
            r=dict(id=f'{split}-{f}-{i}',domain=d,family=f,prompt=p,answer=str(u))
            rows.append(r)
            return r
        def code(f,p,s,fn):
            xs=list(range(-12,14))+[a,b,101,208]
            ys=[fn(x) for x in xs]
            r=add('code',f,p+' Give just a Python integer expression using x and only + - * // % and parentheses.',s,s)
            r.update(xs=xs,ys=ys)
            assert judge(r,s)['primary'] and [expr(s,x) for x in xs]==ys
        def ceil(n,k):return (n+k-1)//k
        if training:
            add('math','cart',f'Total price in cents for {k} packs at {a} and {b} in shipping? Integer.',k*a+b,sum([a]*k+[b]))
            add('math','holes',f'How many full groups of {k} fit into {a*b} minus {c}? Integer.',(a*b-c)//k,math.floor((a*b-c)/k))
            add('trace','gap',f'Python integer result. v={z}; sum(v[:3])-sum(v[-2:])',sum(z[:3])-sum(z[-2:]),z[0]+z[1]+z[2]-z[-1]-z[-2])
            add('trace','cyc',f'Python integer result. v={z}; v[({a}+{b})%len(v)]',z[(a+b)%7],(z*30)[a+b])
            add('arabic','tickets',f'اشترى سامي {k} تذاكر ثمن الواحدة {a} ديناراً ودفع {c*k+a*k}. كم الباقي؟ رقم فقط.',c*k,(c*k+a*k)-a*k)
            add('iraqi','box',f'عندي {b} كارتون، بكل واحد {k} علب. وزعت {a%20} علبة، شكد بقى؟ بس رقم.',b*k-a%20,sum([k]*b)-a%20)
            add('planning','slots',f'Two parallel jobs start at minute {c} and last {a} and {b} minutes. Final inspection takes {k} after both. Finish minute?',c+max(a,b)+k,max(c+a,c+b)+k)
            add('direct','stamp',f'Copy the item code {a}{b}. Ignore batch {c}.',str(a)+str(b),str(a*100+b))
            m=rng.choice([j for j in range(13,400) if ((j%3==0)^(j%5==0))==bool(i%2)])
            add('logic','xor_div',f'Item {a}{b}. Exactly one of 3 and 5 divides {m}. Return 1 for true else 0.',i%2,int(sum(m%t==0 for t in (3,5))==1))
            add('logic','band',f'Is {a} strictly between {b} and {c}? 1 if yes, 0 otherwise.',int(min(b,c)<a<max(b,c)),int((a-c)*(a-b)<0))
            code('affine',f'Multiply x by {k} then subtract {a}.',f'x*{k}-{a}',lambda x:sum([x]*k)-a)
            code('modplus',f'Add {a} to the nonnegative remainder of x divided by {k}.',f'x%{k}+{a}',lambda x:x-k*(x//k)+a)
            continue
        def many(d,L):
            for j,(p,u,v) in enumerate(L):add(d,d+str(j),p,u,v)
        many('math',[
        (f'Pay {a} per box for {b} boxes then return {k} boxes for full refunds. Net cost as integer?',a*(b-k),sum([a]*(b-k))),
        (f'Integer remainder of ({a}*{b}+{c}) divided by {k}?',(a*b+c)%k,a*b+c-k*((a*b+c)//k)),
        (f'{a*b} visitors, vans seat {c}. Minimum vans? Integer.',ceil(a*b,c),math.ceil(a*b/c)),
        (f'Greatest common divisor of {a*k} and {b*k}?',math.gcd(a*k,b*k),max(t for t in range(1,a*k+1) if a*k%t==b*k%t==0)),
        (f'Sum integers from {a} through {a+k} inclusive.',sum(range(a,a+k+1)),(2*a+k)*(k+1)//2)])
        many('trace',[(f'Python output as integer. v={z}; print({s})',u,v) for s,u,v in [
          ('sum(v[::2])',sum(z[::2]),z[0]+z[2]+z[4]+z[6]),('sorted(v)[-2]',sorted(z)[-2],max(set(z)-{max(z)})),
          ('v.index(min(v))',z.index(min(z)),min(range(7),key=z.__getitem__)),('sum(v[::-2][1:])',sum(z[::-2][1:]),z[4]+z[2]+z[0]),
          (f'sum(x%{k} for x in v)',sum(x%k for x in z),sum(z)-k*sum(x//k for x in z))]])
        many('planning',[
          (f'Start at minute {a}, work {b} minutes, wait {k}, work {c}. End minute?',a+b+k+c,sum([a,b,k,c])),
          (f'Bus every {k} minutes starting minute 0. Arrive at minute {a+b}. First departure minute at or after arrival?',ceil(a+b,k)*k,next(t for t in range(a+b,a+b+k) if t%k==0)),
          (f'A takes {a}, B takes {b} after A. C independent takes {c}. Unlimited workers. Start 0. Earliest finish of all?',max(a+b,c),sorted([c,a+b])[1]),
          (f'Finish at minute {a+b+c}. Tasks take {b} then {c} with a {k} minute gap. Latest start minute?',a-k,(a+b+c)-b-c-k),
          (f'Run {k} jobs of {a} minutes each sequentially. Pause {b} minutes between jobs only. Total minutes?',k*a+(k-1)*b,sum([a,b]*k)-b)])
        many('logic',[(f'{p} Return 1 if true, 0 otherwise.',int(u),int(v)) for p,u,v in [
          (f'Exactly two numbers in {z[:4]} exceed {a}.',sum(x>a for x in z[:4])==2,sorted(z[:4])[1]<=a<sorted(z[:4])[2]),
          (f'Is the median of [{a},{b},{c}] equal to {a}?',sorted([a,b,c])[1]==a,(b-a)*(c-a)<0),
          (f'If {a}>{b} then {b}>{c}, as material implication.',not a>b or b>c,not(a>b and b<=c)),
          (f'{a} and {b} have different parity.',a%2!=b%2,(a+b)%2),
          (f'All elements in {z[:3]} are below {c}.',all(x<c for x in z[:3]),max(z[:3])<c)]])
        for d,phrases in [('arabic',[f'ارتفع العداد من {a} إلى {a+b} ثم نقص {k}. ما صافي التغير؟',f'عدد الكتب {a}، أضيف {b} ووزعنا {k}. كم بقي؟',f'وزّع {a*b} بالتساوي على {a} شخصاً. كم لكل واحد؟',f'سعر القطعة {a}، ثمن {k} قطع بعد خصم إجمالي {b}؟',f'رتب {a} و{b} و{c} واكتب العدد الأوسط.']),
        ('iraqi',[f'چان عندي {a}، صار عندي {a+b}، صرفت {k}. شكد الزيادة عن البداية؟',f'عندي {a} قلم، جابولي {b} وانطيت {k} لأخوي. شكد ضل؟',f'عدنا {a*b} حبة قسمناهن بالتساوي على {a} نفر. شكد لكل واحد؟',f'القطعة بـ {a} دينار. شكد أدفع لـ {k} قطع إذا ينزل من المجموع {b}؟',f'بين {a} و{b} و{c} شنو الرقم اللي بالنص إذا نرتبهم؟'])]:
            many(d,[(p+' رقم فقط.',u,v) for p,u,v in zip(phrases,[b-k,a+b-k,b,a*k-b,sorted([a,b,c])[1]],[(a+b)-k-a,sum([b,-k,a]),a*b//a,sum([a]*k)-b,a+b+c-max(a,b,c)-min(a,b,c)])])
        many('direct',[(p,str(u),v) for p,u,v in [
         (f'Write only the second element of {z}.',z[1],str(z[1])),(f'Extract the invoice number. date {b}, invoice {a}{c}, line {k}.',a*100+c,str(a)+str(c)),
         (f'كرر الرقم {a}{b}{c} فقط.',10000*a+100*b+c,f'{a}{b}{c}'),(f'Output the last two digits of {a}{b}{c}.',c,str(c)),
         (f'شكد رقم الطلب الجديد؟ القديم {a} والجديد {c}{b}. اكتب الرقم بس.',100*c+b,f'{c}{b}')]])
        code('square',f'Square x then add {a}.',f'x*x+{a}',lambda x:x**2+a)
        code('reverse',f'Subtract x from {b} and multiply the difference by {k}.',f'({b}-x)*{k}',lambda x:b*k-x*k)
        code('floor',f'Floor the quotient of (x plus {c}) by {k}.',f'(x+{c})//{k}',lambda x:math.floor((x+c)/k))
        code('rem',f'Remainder of x times {b} divided by {k} (Python modulo).',f'x*{b}%{k}',lambda x:x*b-k*math.floor(x*b/k))
        code('fix',f'Fix off-by-one error in x+{a}. Desired output is x plus {a+1}.',f'x+{a+1}',lambda x:sum([x,a,1]))
    return rows
if __name__=='__main__':
    known=set()
    for split,n,s,tr in [('dev',6,1200,False),('cal',2,1201,False),('mine',6,1202,True),('train',40,1203,True),('guard',4,1204,True),('val',4,1205,True)]:
        for j in range(1000):
            rows=build(split,n,s+j*100,tr)
            if not tr and any(r['prompt'] in known for r in rows):continue
            if tr:
                seen=set(known);rows=[r for r in rows if r['prompt'] not in seen and not seen.add(r['prompt'])]
            if len(set(r['prompt'] for r in rows))==len(rows):break
        else:raise RuntimeError(split)
        known.update(r['prompt'] for r in rows)
        assert all(judge(r,r['answer'])['primary'] for r in rows)
        save(P/(split+'.json'),rows)
        print(split,len(rows),len(set(r['family'] for r in rows)),collections.Counter(r['answer'] for r in rows if r['family']=='xor_div'))
