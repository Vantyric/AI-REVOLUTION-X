"""Fresh, finite and independently checked development tasks."""
from rx_v14_common import *
from rx_v12_data import expr,judge,messages
def make(split,n,seed,low):
    g=random.Random(seed);out=[];dev=split=='dev'
    for i in range(n):
        a,b,c=g.sample(range(low,low+16),3);u=2+i%4;v=2+i%3
        def add(d,j,p,y,check,e=None,code=None):
            assert y==check
            if e:assert expr(e,0)==int(y)
            row=dict(id=f'{split}-{d}-{j}-{i}',domain=d,family=f'{split}-{d}-{j}',prompt=p,answer=str(y),equation=e)
            if code:
                xs=[-41,-10,-1,0,1,2,7,11,33,120,a,b,c]
                ys=[code(x) for x in xs];assert ys==[expr(y,x) for x in xs];row.update(xs=xs,ys=ys)
            assert judge(row,row['answer'])['primary'];out.append(row)
        if dev:
            add('math',0,f'Divide {a*b+u} marbles equally among {b} kids. How many remain unassigned?',u,(a*b+u)%b)
            add('math',1,f'A notebook and pen total {2*a+u}. The notebook costs {u} more than the pen. Pen price?',a,(2*a+u-u)//2)
            add('math',2,f'Four successive odd numbers begin at {2*a+1}. What is their sum?',8*a+16,sum(range(2*a+1,2*a+8,2)))
            add('logic',0,f'An integer is at least {a} and below {a+u}. How many possible integers?',u,len(range(a,a+u)))
            add('logic',1,f'Select all values greater than {a} from [{a},{b},{c},{a+1}]. Give their sum.',sum(x for x in [b,c,a+1] if x>a),a+1+b*int(b>a)+c*int(c>a))
            add('logic',2,f'At most one of {a}>{b} and {c}>{a} is true. Give 1 if this claim holds else 0.',int(not(b<a<c)),int((a>b)+(c>a)<=1))
            add('plan',0,f'Lift starts at floor {a}. It goes up {u}, down {v}, then up {u}. Final floor?',a+2*u-v,sum([a,u,-v,u]))
            add('plan',1,f'Each of {v} buses can carry {a}. With {a*v+u} passengers how many wait?',u,a*v+u-v*a)
            add('plan',2,f'Start at minute {a}, walk {b}, rest {v} and walk {c}. Finish minute?',a+b+v+c,sum([a,b,c,v]))
            add('arabic',0,f'إذا كانت سعة العلبة {u} حبات ولدينا {a} حبة، فكم علبة كاملة نملأ؟',a//u,math.floor(a/u))
            add('arabic',1,f'لدى مريم {a} قلماً ولدى سمر {b} قلماً. ما الفرق الموجب بين العددين؟',abs(a-b),max(a,b)-min(a,b))
            add('arabic',2,f'اشترى شاب {u} كتب بسعر {c} للكتاب ودفع {u*c+b} ديناراً. ما الباقي؟',b,u*c+b-c*u)
            add('iraqi',0,f'علي عنده {a} طابة وهدى عندها {b}. هدى نطت علي {u} طابات. شكد صار عند '+('علي؟' if i%2 else 'هدى؟'),a+u if i%2 else b-u,[b-u,a+u][i%2])
            add('iraqi',1,f'بالحوش {c} دجاجة، '+('راحن' if i%2 else 'إجن')+f' {v}. هسه شكد بالحوش؟',c-v if i%2 else c+v,c+(-1)**i*v)
            add('iraqi',2,f'سعد عمره {b}، وأخوه '+('أكبر' if i%2 else 'أصغر')+f' منه بـ{u}. شكد عمر أخوه؟',b+u if i%2 else b-u,b-(-1)**i*u)
            for j,(p,e,fn) in enumerate([(f'Square x then subtract {a}',f'x*x-{a}',lambda x:x**2-a),(f'Divide x plus {b} by {u} rounding down',f'(x+{b})//{u}',lambda x:math.floor((x+b)/u)),(f'Remainder after multiplying x by {c} then dividing by {a}',f'x*{c}%{a}',lambda x:(x*c)-a*math.floor(x*c/a))]):
                add('code',j,p+'. Give only a Python expression in x using + - * // % and parentheses.',e,e,code=fn)
            for j,(p,y,z) in enumerate([(f'Copy the number after K in R{b} K{c} P{a}',c,c),(f'موعد الرحلة {a} والرصيف {b}. ما رقم الرصيف؟',b,b),(f'Ticket {a}{b} is void. Ticket {c}{b} is valid. Valid ticket digits?',100*c+b,int(str(c)+str(b)))]):add('direct',j,p,y,z)
            for j,(p,y,z) in enumerate([(f'[{a},{b},{c}][-2]',b,[a,b,c][-2]),(f'sum(range({a},{a+u}))',a*u+u*(u-1)//2,sum(range(a,a+u))),(f'({c}%{u})*{v}',(c-u*(c//u))*v,c%u*v)]):add('trace',j,'Python integer output of '+p,y,z)
        elif split=='guard':
            add('math',0,f'Add {a} and {u}.',a+u,sum([a,u]))
            add('logic',0,f'Which is larger, {a} or {b}?',max(a,b),sorted([a,b])[1])
            add('plan',0,f'The tour begins at minute {a} and lasts {v} minutes. End minute?',a+v,v+a)
            add('code',0,f'Single Python expression only for x minus {a}.',f'x-{a}',f'x-{a}',code=lambda x:x-a)
            add('direct',0,f'Return only {a}{b}.',int(f'{a}{b}'),int(str(a)+str(b)))
            add('arabic',0,f'ما العدد الذي يلي {b} مباشرة؟',b+1,1+b)
            add('iraqi',0,f'عندي {a} تفاحات ونطوني وحدة. شكد صارن؟',a+1,1+a)
            add('trace',0,f'Python print({c}+1) displays which number?',c+1,1+c)
        else:
            add('math',0,f'{v} shelves hold {a} toys each. Remove {u} toys once. Total left?',a*v-u,sum([a]*v)-u,f'{v}*{a}-{u}')
            add('logic',0,f'Is {a} at least {b}? Reply 1 for yes, 0 for no.',int(a>=b),int(b-a<=0))
            add('plan',0,f'Clock reads minute {a}. Perform {u} jobs of {v} minutes each. End minute?',a+u*v,sum([a]+[v]*u),f'{a}+{u}*{v}')
            e=f'(x-{a})*{v}' if i%2 else f'x%{a}+{v}'
            add('code',0,(f'Subtract {a} from x then multiply by {v}.' if i%2 else f'Add {v} to the remainder of x modulo {a}.')+' Python expression only.',e,e,code=lambda x:(x-a)*v if i%2 else x-a*math.floor(x/a)+v)
            add('direct',0,f'Code {c} and cost {b}. Code only.',c,int(str(c)))
            add('arabic',0,f'في {u} صناديق {b} كتاباً لكل صندوق وأضفنا {a}. ما المجموع؟',u*b+a,sum([b]*u+[a]),f'{u}*{b}+{a}')
            add('iraqi',0,f'عند زينب {c} دفتر، اشترت {v} ونطت {u} لأختها. شكد ضل؟',c+v-u,sum([c,v,-u]),f'{c}+{v}-{u}')
            add('trace',0,f'Python result: ({b}+{a})%{u}',(b+a)%u,(b+a)-u*((b+a)//u),f'({b}+{a})%{u}')
    return out
def prompt(r,role='direct'):
    return messages(dict(r,prompt=r['prompt']+(' Only the expression.' if r['domain']=='code' else ' Give an integer.')),role)
if __name__=='__main__':
    used=set()
    for split,n,seed,lo in [('dev',2,2011,22),('guard',5,2027,3),('train',25,2039,44),('validation',3,2053,71),('teach',7,2063,94)]:
        rows=[]
        for x in make(split,n,seed,lo):
            if x['prompt'] not in used:rows.append(x);used.add(x['prompt'])
        print(split,len(rows),collections.Counter(r['domain'] for r in rows))
        save(P/(split+'.json'),rows)
