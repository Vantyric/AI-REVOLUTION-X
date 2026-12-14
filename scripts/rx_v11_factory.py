"""Training-only v1.1 deterministic synthetic curriculum, generated locally under MIT."""
import argparse
import ast
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
from random import Random
from statistics import median, mean
import subprocess
import sys
from unicodedata import normalize

SEED = 11197
DOMAINS = "math trace code logic arabic iraqi planning abstention direct statistics".split()
WORDS = "البريد المعرض المخبز المتجر المسرح النادي الفندق المصنع المكتب المستشفى المطار المطعم المقهى الملعب المصرف المرآب المتحف المحل السوق البستان الميناء المعهد المختبر المركز المسبح المخزن الجسر الدكان".split()
NAMES = "سالم كريم فهد رامي علي حسين قاسم سعد فاضل حسن هاشم عمر وسيم سليم بسام نادر عمار سمير ياسر عباس زيد مهند طارق ليث رائد أمجد سيف أحمد هيثم ناصر".split()
MAX_ATTEMPTS = 50000

def check(ok):
    if not ok:
        raise ValueError("invalid generated witness")

def sample(r, domain, k):
    x, y, z = r.sample(range(2,41),3)
    a,b,c = r.sample(NAMES,3)
    f,g,h = r.sample(WORDS,3)
    arr = r.sample(range(-10,21),6)
    # Output family, task, target, canonical argument signature, difficulty, verification.
    if domain == 'math':
        if k==0:
            n = x*y+z
            check(divmod(n-z,x)==(y,0))
            return 'inverse_affine',f'Solve {x}u + {z} = {n}. Give u as an integer only.',y,(x,z,y),2,'inverse'
        if k==1:
            p=2*(x+y)
            check([i*(p//2-i) for i in range(1,p//2) if i==x]==[x*y])
            return 'rectangle',f'A rectangle has perimeter {p} and width {x}. Send its area as a number only.',x*y,sorted([x,y]),2,'inverse'
        n=x*y+z
        check(len(range(0,n,y))==(n+y-1)//y)
        return 'ceil_seats',f'A hall seats {y} per row. For {n} guests, what is the minimum number of rows? Integer only.',(n+y-1)//y,(n,y),2,'enumeration'
    if domain=='trace':
        if k==0:
            n=x%7+2
            ans=sum(v for v in arr if v%n!=0)
            check(ans==sum(arr)-sum(v for v in arr if v%n==0))
            return 'filter_mod',f'Python 3. Output only the printed integer.\nprint(sum(v for v in {arr} if v % {n}))',ans,(sorted(arr),n),2,'complement'
        if k==1:
            ans=0
            for v in arr:
                ans=ans*2+v
            check(ans==sum(v*(2**i) for i,v in enumerate(reversed(arr))))
            return 'fold',f'Python 3. Output only the integer printed.\nw = 0\nfor v in {arr}:\n    w = 2*w + v\nprint(w)',ans,arr,3,'polynomial'
        j=x%5
        value=arr.copy()
        value.insert(j,value.pop())
        check(value[j+1]==arr[j])
        return 'pop_insert',f'Python 3. Return only the printed number.\na = {arr}\na.insert({j}, a.pop())\nprint(a[{j+1}])',value[j+1],(arr,j),2,'index'
    if domain=='code':
        q=x*y
        if k==0:
            label, task, broken, good='clamp',f'Clamp integer x to [{x}, {q}] inclusive',f'min({x}, max(x, {q}))',f'max({x}, min(x, {q}))'
        elif k==1:
            label, task, broken, good='affine_order',f'First add {x} to integer x, then multiply the result by {y}',f'x + {x} * {y}',f'(x + {x}) * {y}'
        else:
            label,task,broken,good='fee',f'Charge {y} per unit of integer x above {x} units, otherwise zero',f'min(0, x - {x}) * {y}',f'max(0, x - {x}) * {y}'
        return label,f'Fix this Python expression. {task}. Return only the corrected expression.\n{broken}',good,(x,y),2,('bounded_ast',broken)
    if domain=='logic':
        if k==0:
            ans=len(set(range(1,z+1)) & (set(range(x,z+1)) | set(range(1,y+1))))
            check(ans==sum(i>=x or i<=y for i in range(1,z+1)))
            return 'inclusive_or',f'Count integers from 1 to {z} that are at least {x} OR at most {y} (inclusive OR). Integer only.',ans,(x,y,z),3,'sets'
        if k==1:
            v=x*y+z
            ans=(v%x==0) != (v%y==0)
            check(int(ans)==sum(v%i==0 for i in [x,y])%2)
            return 'xor_div',f'Is {v} divisible by exactly one of {x} and {y}? Reply YES or NO only.','YES' if ans else 'NO',(v,*sorted([x,y])),2,'parity'
        vals=r.sample(range(1,70),3)
        m=r.choice(vals)
        test=[i for i in vals if i%2==m%2 and i%3==m%3]
        if len(test)!=1:return None
        check(test==[m])
        return 'two_residues',f'Which one of {vals} has remainder {m%2} modulo 2 and {m%3} modulo 3? Integer only.',m,(sorted(vals),m%6),2,'unique'
    if domain=='arabic':
        if k==0:
            return 'recipient',f'سلّم {a} الملف إلى {b} بحضور {c}. من تسلّم الملف؟ اكتب الاسم فقط.',b,(a,b,c),1,'role'
        if k==1:
            return 'place_revision',f'كان اللقاء في {f} ثم نُقل إلى {g}. واقتُرح {h} لكن الاقتراح رُفض. أين سيُعقد اللقاء؟ اكتب المكان فقط مع أل التعريف.',g,(f,g,h),2,'role'
        return 'exception',f'تقدّم {a} و{b} و{c}. قُبل الجميع باستثناء {a}. من لم يُقبل؟ أجب بالاسم فقط.',a,(a,*sorted([b,c])),1,'role'
    if domain=='iraqi':
        if k==0:
            return 'instead',f'گلت لـ{a} يروح لـ{f}، بس راح لـ{g} بداله. وين راح فعلاً؟ اكتب اسم المكان بس ويّا أل التعريف.',g,(f,g),2,'role'
        if k==1:
            return 'negative_focus',f'مو {a} اللي جاب المفاتيح، {b} هو اللي جابهن. منو جابهن؟ جاوب بالاسم بس.',b,(a,b),1,'role'
        q=r.randrange(2,10)
        return 'shared_cost',f'إحنا {q} أشخاص، الحساب {x*q} ألف دينار. نتگاسمه بالتساوي، شگد يدفع كل واحد بالألف؟ رقم بس.',x,(q,x),2,'division'
    if domain=='planning':
        if k==0:
            ans=max(x,y)+z
            check(ans==min(t for t in range(1,100) if t>=x+z and t>=y+z))
            return 'parallel_join',f'Two jobs of {x} and {y} minutes start together. A third needs both done and takes {z} minutes. Earliest finish in minutes? Integer only.',ans,(*sorted([x,y]),z),2,'enumeration'
        if k==1:
            costs=r.sample(range(1,40),4)
            ans=sum(sorted(costs)[:2])
            check(min(map(sum,combinations(costs,2)))==ans)
            return 'pair_cost',f'Four independent jobs cost {costs}. Choose exactly two different jobs at minimum total cost. Give only the total.',ans,sorted(costs),2,'enumeration'
        ans=min(x*z,y+z)
        check(ans==sorted([x*z,y+z])[0])
        return 'tariffs',f'For {z} uses, plan A costs {x} per use. Plan B costs {y} upfront plus 1 per use. Minimum total cost? Number only.',ans,(x,y,z),2,'minimum'
    if domain=='abstention':
        known=r.choice([True,False])
        if k==0:
            fact=f' Each red box weighs {y} kg.' if known else f' Each blue box weighs {y} kg.'
            return 'missing_attribute',f'There are {x} red boxes.{fact} Total red weight in kg? Return only an integer or UNKNOWN if underdetermined.',x*y if known else 'UNKNOWN',(x,y,known),2,'identifiability'
        if k==1:
            fact=f' A is {x}.' if known else f' C is {x}.'
            return 'free_variable',f'A and B are real numbers. A+B={z}.{fact} Give B as one number or UNKNOWN if not determined.',z-x if known else 'UNKNOWN',(z,x,known),2,'identifiability'
        owner=r.choice([a,b]) if known else c
        return 'ownership',f'يملك {a} سيارة ويملك {b} دراجة. ماذا يملك {owner} حسب النص؟ أجب فقط بسيارة أو دراجة أو غير معلوم.', 'سيارة' if owner==a else 'دراجة' if known else 'غير معلوم',(a,b,owner),1,'role'
    if domain=='direct':
        if k==0:
            return 'field',f'ID={x}; zone={y}; ref={z}. Copy the zone value only.',y,(x,y,z),1,'field'
        if k==1:
            return 'echo',f'اكتب الكلمة التي بين القوسين فقط بلا تشكيل ولا أقواس. {f} ({g}) {h}',g,(f,g,h),1,'field'
        if r.choice([True,False]):
            return 'route',f'Return DIRECT if asked to copy, CALC if asked to compute. Task: evaluate {x} + {y}. Label only.', 'CALC',(x,y,1),1,'intent'
        return 'route',f'Return DIRECT if asked to copy, CALC if asked to compute. Task: copy the exact text "{x} + {y}" without evaluating it. Label only.', 'DIRECT',(x,y),1,'intent'
    if k==0:
        ans=median(arr)
        check(ans==sum(sorted(arr)[2:4])/2)
        return 'median',f'Find the median of {arr}. Number only.',f'{ans:g}',sorted(arr),2,'statistics'
    if k==1:
        nums=[x,y,z,3*x-y-z]
        if nums[-1]<=0:return None
        check(mean(nums)==x)
        return 'missing_mean',f'Four scores have mean {x}. Three are {x}, {y}, {z}. Fourth score? Number only.',nums[-1],(x,*sorted([y,z])),2,'statistics'
    counts=[x,y,z]
    check(sum(counts)==len([1]*x+[2]*y+[3]*z))
    return 'probability',f'Urn holds {x} red, {y} blue and {z} white balls. One uniform draw. Give the probability of blue as an unreduced fraction with denominator equal to total balls.',f'{y}/{x+y+z}',(y,x+z),2,'count'

def evaluate(expr, v):
    """Interpret a small scalar expression language, no Python execution."""
    if isinstance(expr,ast.Constant) and type(expr.value)==int:return expr.value
    if isinstance(expr,ast.Name) and expr.id=='x':return v
    if isinstance(expr,ast.BinOp):
        a,b=evaluate(expr.left,v),evaluate(expr.right,v)
        return {ast.Add:a+b,ast.Sub:a-b,ast.Mult:a*b}[type(expr.op)]
    if isinstance(expr,ast.Call) and isinstance(expr.func,ast.Name) and not expr.keywords and len(expr.args)==2:
        return {'max':max,'min':min}[expr.func.id](*(evaluate(i,v) for i in expr.args))
    raise ValueError('unsupported syntax')

def verify_code(tasks):
    for family,(x,y),broken,correct in tasks:
        nodes=[ast.parse(t,mode='eval').body for t in (broken,correct)]
        different=False
        for v in [-40,0,x-1,x,x+1,x*y-1,x*y,x*y+1,2000]:
            expected={'clamp':x if v<x else x*y if v>x*y else v,
                      'affine_order':v*y+x*y,'fee':0 if v<=x else y*v-y*x}[family]
            check(evaluate(nodes[1],v)==expected)
            different |= evaluate(nodes[0],v)!=expected
        check(different)
    print(len(tasks))

def norm(text):
    return ' '.join(normalize('NFKC',text).casefold().split())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def build(out):
    r=Random(SEED)
    prior=Path('runtime/v10/data/train.jsonl')
    old={norm(m['content']) for line in prior.open(encoding="utf8") for m in json.loads(line)['messages'] if m['role']=='user'}
    examples=[]; keys=set(); prompts=set(); reject=Counter(); tasks=[]
    for domain in DOMAINS:
        for k,quota in enumerate([167,167,166]):
            done=0
            for _ in range(MAX_ATTEMPTS):
                result=sample(r,domain,k)
                if result is None:
                    reject['constraints']+=1
                    continue
                family,prompt,answer,args,level,method=result
                fp=hashlib.sha256(json.dumps([family,args],ensure_ascii=False).encode()).hexdigest()
                if norm(prompt) in old or norm(prompt) in prompts:
                    reject['normalized_prompt']+=1
                    continue
                if fp in keys:
                    reject['canonical_instance']+=1
                    continue
                prompts.add(norm(prompt)); keys.add(fp)
                if domain=='code':
                    tasks.append([family,args,method[1],answer])
                    method=method[0]
                quality='rule_only' if method in ['intent','role','field','identifiability','division'] else 'cross_checked'
                examples.append(dict(id=f'v11-{domain}-{family}-{done:03d}',domain=domain,
                     family=family,prompt=prompt,answer=str(answer),difficulty=level,
                     license='MIT',source='rx_v11_factory',verification=method,quality=quality,
                     canonical_sha256=fp))
                done+=1
                if done==quota:break
            check(done==quota)
    child=subprocess.run([sys.executable,'-I','-S',str(Path(__file__).resolve()),'--verify-code'],
                  input=json.dumps(tasks),text=True,capture_output=True,timeout=15,check=True)
    check(int(child.stdout)==len(tasks)==500)
    check(len(examples)==len(keys)==len(prompts)==5000)
    r.shuffle(examples)
    out.mkdir(parents=True,exist_ok=False)
    train=out/'train.jsonl'
    with train.open('x',encoding='utf8') as f:
        for item in examples:
            f.write(json.dumps(item,ensure_ascii=False)+'\n')
    report=dict(seed=SEED,n=len(examples),license='MIT (original synthetic, see LICENSE)',
        prior_train_sha256=digest(prior),train_sha256=digest(train),generator_sha256=digest(Path(__file__)),
        code_cases=len(tasks),code_test_inputs_per_case=9,rejected=reject,overlap_prior_normalized_prompt=len(prompts & old),
        verification='Original arithmetic consistency rules and restricted expression interpreter in isolated Python mode. No general code execution or OS sandbox.',
        scope='Training only. Canonical instance dedup within families, not general paraphrase detection. Repeated schemas. Historical train prompt comparison only. No sealed split opened. No human dialect review.',
        **{field:Counter(ex[field] for ex in examples) for field in ('domain','family','quality','difficulty')})
    report['checks']=Counter(ex['verification'] for ex in examples)
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['n'],report['train_sha256'],report['quality'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-code',action='store_true')
    parser.add_argument('--out',type=Path,default=Path('runtime/v11/factory'))
    args=parser.parse_args()
    if args.verify_code:verify_code(json.load(sys.stdin))
    else:build(args.out)
