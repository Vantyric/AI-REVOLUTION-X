"""Independent generated bank. No code execution, no user data, no use of historical acceptance data."""
from rx_v13_common import *
from rx_v12_data import expr

def bank(split,n,seed,offset):
    rng=random.Random(seed);out=[]
    for i in range(n):
        a,b,c=rng.sample(range(12+offset,98+offset),3)
        h=rng.randrange(2,10)
        lo,hi=sorted((a,b))
        v=[rng.randrange(10,100) for _ in range(5)]
        j=i%2
        def add(d,k,p,ans,check,solution=None):
            assert ans==check,(p,ans,check)
            if solution:
                # Evaluate a closed integer language, never Python source.
                assert expr(solution,0)==ans
            out.append(dict(id=f'{split}-{d}-{k}-{i}',domain=d,family=d+str(k),prompt=p,answer=str(ans),equation=solution))
        if split in ['dev','cal']:
            add('math',0,f'Add the digits of {a*b}.',sum(map(int,str(a*b))),sum((a*b//10**k)%10 for k in range(6)))
            add('math',1,f'{a} packs of {b} tiles. One tile in every {h} is discarded, counting from tile {h}. How many remain?',a*b-a*b//h,sum(k%h!=0 for k in range(1,a*b+1)))
            add('math',2,f'The mean of three numbers is {hi}. Two numbers are {lo} and {c}. Find the third.',3*hi-lo-c,sum([hi]*3)-sum([lo,c]))
            add('logic',0,f'How many entries of {v} are strictly between {lo} and {hi}?',sum(lo<x<hi for x in v),sum((x-hi)*(x-lo)<0 for x in v))
            val=b if j else a
            add('logic',1,f'Exactly one claim is true. A says X={a}. B says X is not {val}. X is either {a} or {b}. Return the number of possible values.',0 if j else 2,sum(((x==a)+(x!=val))==1 for x in [a,b]))
            add('logic',2,f'How many values in {v} are both even and greater than {a}?',sum(x%2==0 and x>a for x in v),len([x for x in v if not (x%2 or x<=a)]))
            add('trace',0,f'Python value of sum({v}[1::2]) - {h}',v[1]+v[3]-h,sum(v[1::2])-h)
            add('trace',1,f'Python value of len(set({v} + [{v[2]}, {h}]))',len(set(v+[v[2],h])),len(dict.fromkeys(v))+int(h not in v))
            add('trace',2,f'Integer output. x={a}. Repeat twice in Python: x=(x*{h}+1)%{b}. Give x.',((a*h+1)%b*h+1)%b,(a*h*h+h+1)%b)
            add('plan',0,f'One printer starts at minute {a}. It prints one page every {h} minutes, first page at minute {a+h}. Minute when page {b} finishes?',a+h*b,sum([a]+[h]*b))
            add('plan',1,f'Tasks A and B last {a} and {b}. If both start at zero, for how many minutes is exactly one running?',hi-lo,abs(b-a))
            add('plan',2,f'At minute {a} there are {b} units left. Each minute finishes {h}. What minute is the last unit completed?',a+(b+h-1)//h,a+math.ceil(b/h))
            add('arabic',0,f'قُسِّم مبلغ {a*h} على {h} أشخاص بالتساوي، ثم تبرع كل منهم بدينارين. كم بقي لكل شخص؟',a-2,(a*h-2*h)//h)
            add('arabic',1,f'بدأ الطابور وفيه {a} شخصاً. غادر {h} ثم انضم {b}. كم عددهم الآن؟',a-h+b,sum([b,a,-h]))
            add('arabic',2,f'عدد صفحات الجزء الأول {a}، والثاني أكثر منه بـ{h}. ما مجموع الصفحات؟',2*a+h,sum([a,a+h]))
            add('iraqi',0,f'چان بجيب حيدر {a} دينار، '+(f'وأخوه نطاه {h} زيادة.' if j else f'ونطى أخوه {h} منهن.')+' شكد بقى عند حيدر؟',a+h if j else a-h,a+(2*j-1)*h)
            add('iraqi',1,f'عمر زهراء {a} سنة، وسارة '+('أصغر' if j else 'أكبر')+f' منها بـ{h} سنين. شكد عمر سارة؟',a-h if j else a+h,a+(1-2*j)*h)
            add('iraqi',2,f'عدنا {a} دفتر، '+(f'وزعنا {h} منهن' if j else f'اشترينا {h} غيرهن')+'. شكد صار عدنا؟',a-h if j else a+h,a+(1-2*j)*h)
            add('direct',0,f'Copy the digits inside brackets only. {a}[{c}]{b}',c,int(str(c)))
            add('direct',1,f'رقم القاعة {a}، الطابق {b}، البوابة {c}. اكتب رقم الطابق وحده.',b,int(str(b)))
            add('direct',2,f'Old code {a}{b}. New code {b}{a}. Give old code.',100*a+b,int(str(a)+str(b)))
            for k,p,formula,fn in [(0,f'Floor division of x by {h} plus {a}',f'x//{h}+{a}',lambda x:math.floor(x/h)+a),
                 (1,f'Absolute difference squared between x and {a}',f'(x-{a})*(x-{a})',lambda x:abs(x-a)**2),
                 (2,f'Multiply x by {h} and add the remainder of x modulo {b}',f'x*{h}+x%{b}',lambda x:sum([x]*h)+x-b*(x//b))]:
                xs=list(range(-16,17))+[a,b,129]
                ys=list(map(fn,xs));assert all(expr(formula,x)==y for x,y in zip(xs,ys))
                add('code',k,p+'. Write a single Python expression using x and only + - * // % ( ).',formula,formula)
                out[-1].update(xs=xs,ys=ys)
            continue
        add('math',0,f'Net after paying {a} for each of {h} units with a total rebate of {b}?',a*h-b,sum([a]*h)-b,f'{a}*{h}-{b}')
        add('logic',0,f'Case {c}. Is {a} strictly smaller than {b}? Give 1 for yes and 0 otherwise.',int(a<b),int(b-a>0))
        add('trace',0,f'Python integer value of ({a}+{b})//{h}',(a+b)//h,math.floor((a+b)/h),f'({a}+{b})//{h}')
        add('plan',0,f'Train leaves at minute {a}, travels {b} minutes and stops for {h} minutes. What minute does it resume?',a+b+h,sum([a,b,h]),f'{a}+{b}+{h}')
        add('arabic',0,f'ثمن الدفتر {a} ديناراً، كم ثمن {h} دفاتر مع إضافة {b} أجرة توصيل؟',a*h+b,sum([a]*h+[b]),f'{a}*{h}+{b}')
        add('iraqi',0,f'عند ليث {a} كتاب، '+(f'سلّم {h} لصديقه' if j else f'وصله {h} من صديقه')+'. شكد صار عنده؟',a-h if j else a+h,a+(1-2*j)*h,f'{a}'+('-' if j else '+')+str(h))
        add('direct',0,f'Extract only the batch number. Batch {a}{c}, cost {b}.',str(a)+str(c),str(a*10**len(str(c))+c))
        add('code',0,f'For Python x={a}, what integer does x*{h}+{c} return?',a*h+c,sum([a]*h)+c,f'{a}*{h}+{c}')
        # Training code examples above are integer traces, never expression execution.
        out[-1]['domain']='runtime'
    return out
def unique(rows,known):
    ans=[]
    for r in rows:
        if r['prompt'] in known:continue
        known.add(r['prompt']);ans.append(r)
    return ans
def data():
    used=set()
    for split,n,seed,offset in [('dev',4,1301,0),('cal',2,1312,0),('review',24,1304,0),('monitor',3,1305,0),('train',300,1306,0),('mine',16,1308,0)]:
        rows=bank(split,n,seed,offset)
        if split=='review':
            rows=[r for r in bank('dev',n,seed,offset) if r['domain']=='iraqi']
            for r in rows:r.update(id=r['id'].replace('dev','review'),human_review=None)
        if split=='monitor':
            for j in [13,37,59,91]:
                xs=[-3,0,2,17,53,97]
                rows.append(dict(id=f'guard-code-{j}',domain='code',family='guard-expression',prompt=f'Write only a Python expression for twice x minus {j}. Use x and only + - * and parentheses.',answer=f'2*x-{j}',equation=None,xs=xs,ys=[x+x-j for x in xs]))
        rows=unique(rows,used)
        assert len(rows)=={'dev':96,'cal':48,'monitor':28}.get(split,len(rows))
        save(P/(split+'.json'),rows)
        print(split,len(rows),len(set(r['family'] for r in rows)))
if __name__=='__main__':data()
