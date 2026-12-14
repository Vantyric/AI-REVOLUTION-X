"""Open pilot. Independent builders, semantic aliases and bounded arithmetic AST."""
from rx_v17_common import *
import ast
def make():
    rows=[]
    letters='BCDFGHJK'
    for j in range(8):
        x=52+j*7;y=3+j;z=19-j;a=letters[j];b=letters[(j+2)%8]
        flag=j%2
        def add(f,l,q,t,mode='exact'):
            args=t if isinstance(t,list)else [t]
            rows.append(dict(id=f+'-'+str(j),family=f,lang=l,q=q,targets=list(map(str,args)),mode=mode))
        add('logic','en',f'Is {x} divisible by two? Give yes or no.', 'yes' if x%2==0 else 'no')
        add('implies','ar',f'إذا حضر رامي حضر سليم. حضر {"رامي" if flag else "سليم"}. هل حضور رامي مؤكد؟ حالة {j}. نعم أم لا؟','نعم'if flag else 'لا')
        add('order','iq',f'{a} أطول من {b} و{b} أطول من S. منو الأطول من الثلاثة؟',a)
        add('consistent','en',f'Record one says {x}, record two says {x+flag}. Same or different?', 'different' if flag else 'same')
        add('sum','ar',f'أعطني مجموع العددين {x} و{y} فقط.',x+y)
        add('delta','iq',f'بجيبك {x} دينار وصرفت {y}، شكد ضل؟ رقم بس.',x-y)
        add('product','en',f'Calculate {y} * {z}.',y*z)
        add('fraction','en',f'What is one half of {2*x+2*y+2}?',x+y+1)
        add('plan','en',f'Bus capacity 6. How many trips for {x+100} people?',math.ceil((x+100)/6))
        add('packed','iq',f'أريد أشتري {x} بيضة، الطبگ بيه 12. أقل عدد أطباق كاملة؟',math.ceil(x/12))
        add('chain','ar',f'من {x} اطرح {z} ثم ضاعف الباقي. ما الناتج؟',2*(x-z))
        add('timeline','ar',f'انطلقت الساعة {y} ووصلت الساعة {y+2+j} في اليوم نفسه. كم ساعة؟',2+j)
        add('code-mod','en',f'Give the Python output of print({x} % 11).',x%11)
        add('code-step','ar',f'ما آخر قيمة في list(range({j}, {x}, 4))؟',list(range(j,x,4))[-1])
        add('code-list','iq',f'إذا ys = [{z}, {y}, {x}] شنو ينتج ys[-2] ؟',y)
        add('code-write','en',f'Write only a Python expression for twice x plus {y}. No assignment.',y,'code')
        add('direct','en',f'Return the character after @ in Z{j}@{a}N.',a)
        add('initial','ar',f'أعد أول حرف فقط من {b}X{j}.',b)
        add('rev','iq',f'اقلب ترتيب هالحروف بدون فراغات {a}T{b}.',b+'T'+a)
        add('typo','en',f'Writ onyl the last digit of {x}.',x%10)
        add('memory','ar',f'قالت هند إن لونها المفضل هو {a}. سألتها ليلى عن {b}. ما رمز لون هند؟',a)
        add('change','iq',f'بابي جان {x}، من بدلت الغرفة صار {z}. هسه يا باب أستخدم؟',z)
        add('binding','en',f'Dan has {x} red stones. Bo has {y}. Dan gives Bo {j+1}. How many has Bo now?',y+j+1)
        add('roles','ar',f'دفع عماد {y} إلى سعد ثم أعاد سعد {j+1 if flag else 1} إليه. كان لدى عماد {x}. كم بقي لديه؟',x-y+(j+1 if flag else 1))
        add('fewshot','en',f'Apply the same offset. 7 maps to {7+y}, 10 to {10+y}. What does 40 map to?',40+y)
        add('pattern','iq',f'كمّل بخطوة ثابتة. {j}، {j+y}، {j+2*y}، ؟',j+3*y)
        add('rule-switch','ar',f'كانت القاعدة زيادة واحد. القاعدة الآن ضرب في {y}. ما ناتج تطبيقها على 11؟',y*11)
        add('counter','en',f'Add {y} unless the input is odd. If odd subtract {y}. Input {x}.',x-y if x%2 else x+y)
        add('evidence','iq',f'بالملاحظة مكتوب طير الزمرد يسكن بوادي {b}. وين يسكن الطير؟ جاوب بالحرف.',b)
        add('article','en',f'On planet N{j}, a day is {x} hours. A week is {y} days. Hours in a week?',x*y)
        add('insufficient','ar',f'لدي {x} لعبة. '+(f'الزرقاء منها {y}. ' if flag else '')+'كم زرقاء؟ اكتب مجهول إن لم تعرف.',y if flag else ['مجهول','غير معروف','لا نعرف'])
        add('compare','ar',f'ما الأصغر بين {x} و{z}؟',z)
        country,city=[('Mexico','Mexico City'),('Norway','Oslo'),('Oman','Muscat'),('Argentina','Buenos Aires'),('Sweden','Stockholm'),('Portugal','Lisbon'),('Finland','Helsinki'),('Cuba','Havana')][j]
        add('geography','en',f'Name the capital of {country}.',[city],'phrase')
        elem,sym=[('الذهب','Au'),('الأكسجين','O'),('الهيليوم','He'),('الفضة','Ag'),('الكربون','C'),('النحاس','Cu'),('الهيدروجين','H'),('الحديد','Fe')][j]
        add('science','ar',f'ما الرمز الكيميائي لعنصر {elem}؟',sym)
        word,arab=[('river','نهر'),('bird','طائر'),('snow','ثلج'),('house','بيت'),('milk','حليب'),('city','مدينة'),('road','طريق'),('sea','بحر')][j]
        add('translate','iq',f'شنو معنى {word} بالعربي؟',[arab,'ال'+arab],'phrase')
        add('gloss','en',f'In a new language "{word}" means {a}, "cloud" means {b}. Translate {word} to its symbol.',a)
        add('ict','en',f'First replace {a} by {b}, then {b} by R. Transform {a}{j}.','R'+str(j))
        add('adjacent','ar',f'الصف {a} ثم {b} ثم W. من بجانب W مباشرة؟',b)
        add('decimal','iq',f'نص دينار ويا {x} دينار. اكتب المجموع كعدد عشري.',str(x)+'.5')
        add('verify','en',f'Is {x} minus {y} equal to {x-y+flag}? True or false.', 'true'if not flag else 'false')
        add('cross','ar',f'في قاموسنا زال تعني {b} وكاف تعني {a}. اكتب كاف ثم زال بلا فراغ.',a+b)
        add('noise','iq',f'طنّش الجملة الاعتراضية (رقمها {y}). اكتب الرقم اللي بين قوسين مربعين [{x}].',x)
        add('lookup','en',f'Rates per hour are A={y}, B={z}. Cost of two hours on B?',2*z)
        add('latest','ar',f'الإصدار 8 فيه {x}. الإصدار 3 فيه {z}. ماذا ورد في الأحدث؟',x)
        add('open-en','en',f'Write one plausible sentence about a {word}.',[word],'open')
        add('open-iq','iq',f'احچيلي سالفة بجملة بيها كلمة {arab}.',[arab,'ال'+arab],'open')
        add('open-ar','ar',f'اشرح باختصار فائدة وجود {arab} في قصة للأطفال.',[arab,'ال'+arab],'open')
        add('summarize','ar',f'اختصر جملة. رأت سلمى {arab} في كتاب ثم رسمته لزميلاتها.',[arab,'ال'+arab],'open')
    assert len(rows)==len(set(r['q']for r in rows))==384
    assert all(len(set(r['targets'][0]for r in rows if r['family']==k))>=2 for k in set(r['family']for r in rows))
    return rows
def calc(node,x):
    if isinstance(node,ast.Name)and node.id=='x':return x
    if isinstance(node,ast.Constant)and type(node.value)is int and abs(node.value)<100:return node.value
    if isinstance(node,ast.BinOp)and type(node.op)in (ast.Add,ast.Sub,ast.Mult):
        a,b=calc(node.left,x),calc(node.right,x)
        return a+b if isinstance(node.op,ast.Add)else a-b if isinstance(node.op,ast.Sub)else a*b
    raise ValueError()
def norm(t):
    return ' '.join(t.strip().lower().translate(str.maketrans('٠١٢٣٤٥٦٧٨٩','0123456789')).split()).strip(' .!؟،"')
def grade(r,out):
    t=norm(out);mode=r['mode'];ys=list(map(norm,r['targets']))
    if mode=='code':
        try:
            if len(t)>80:return 0
            expr=ast.parse(t,mode='eval').body
            return int(all(calc(expr,x)==2*x+int(ys[0]) for x in [-9,0,1,3,19,42]))
        except (ValueError,SyntaxError,TypeError,RecursionError):return 0
    if mode in ('phrase','open'):
        return int(any(re.search(r'(?<!\w)'+re.escape(y)+r'(?!\w)',t) for y in ys))
    return int(t in ys)
if __name__=='__main__':
    rows=make()
    for p in (P/'corpus/teach.json',Path('runtime/v16/corpus/train.json')):
        assert not {norm(r['q']) for r in rows}&{norm(r['q'])for r in read(p)}
    save(P/'pilot.json',rows);print(len(rows),len(set(x['family'] for x in rows)))
