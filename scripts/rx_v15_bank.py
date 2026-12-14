"""Fresh exploratory local bank."""
from rx_v15_common import *
from rx_v12_data import expr
def row(i,d,q,y,f=None,style='direct',past=None):
    instr={'direct':'Return only the requested answer, no label or explanation. Use ASCII digits for numbers. For Python expressions use only x, integer constants, parentheses, + - * // %.','detail':'Explain the steps, then end with one line RESULT: followed by the bare answer.','natural':'Help the user. Use their language.'}
    return dict(id=i,domain=d,family=f or i,y=str(y),text=q,style=style,messages=[dict(role='system',content=instr[style]),*(past or []),dict(role='user',content=q)])
def make(j):
    a,b,c=37+7*j,6+j,2+j
    x=432+j*23;w='rose leaf stone shell'.split()[j];s='سالم ليلى ندى حيدر'.split()[j]
    def tasks():
        yield 'math',[
          (f'احسب ({x} - {a}) * ({b}+{c})',(x-a)*(b+c)),(f'compute {x} // {b} + {a}%{c}',x//b+a%c),
          (f'{x} * {x} - {a} * {a}',x*x-a*a),(f'شكد ({x}+{b})%{a}',(x+b)%a),
          (f'How many positive divisors has {x}?',sum(x%k==0 for k in range(1,x+1))),
          (f'Least common multiple of {a} and {x}?',math.lcm(a,x)),(f'Ways to choose {c} among {b} distinct books, ignoring order?',math.comb(b,c)),
          (f'Positive difference of roots of t²-{a+b}t+{a*b}=0?',a-b),(f'Binary for {a} without prefix?',bin(a)[2:]),
          (f'Area of trapezoid with bases {x},{b} and height {2*c}?',(x+b)*c),(f'1000 cents discounted {a}% then add {b} cents. Final cents?',1000-10*a+b),
          (f'Remainder of 2 raised to {x} divided by 17?',pow(2,x,17))]
        yield 'program',[
          (f'Python value of list(range({a}))[::-{c}][2]?',a-1-2*c),(f'Python value len(set("{w}"))?',len(set(w))),
          (f'Python value sum(t%{b} for t in range({a}) if t%2)?',sum(t%b for t in range(a) if t%2)),
          (f'Python result of ({a} ^ {b}) << 1?',(a^b)<<1),(f'Python value of "{w}".find("e")?',w.find('e')),
          (f'Python: u=[[1]]*{b}; u[0].append(2). What is sum(map(len,u))?',2*b),
          (f'Python result of len({{i%{b}:i for i in range({a})}})?',b),
          (f'Python value of int("{a}",16)?',int(str(a),16)),(f'Python: p=iter(range({a})); next(p). Value sum(p)?',sum(range(a))),
          (f'Python len(list(zip(range({b}),range({a}),range({c}))))?',c),
          (f'Python: t={x}; count=0. Repeat t//=3 and count+=1 while t>0. Final count?',int(math.log(x,3))+1),
          (f'What returns from Python lambda x: (x or {a}) + {b}, called on 0?',a+b)]
        yield 'code',[(f'Write one Python expression for integer x. {p}',y) for p,y in [
          (f'Ceiling of x divided by {b}.',f'-(-x//{b})'),(f'Wrap x into 1 through {a} inclusive.',f'(x-1)%{a}+1'),
          (f'Floor x to a multiple of {b}.',f'x-x%{b}'),(f'Square the distance to {a}.',f'(x-{a})*(x-{a})'),
          (f'Integer quotient of x plus {x} by {b}, rounded down.',f'(x+{x})//{b}'),
          (f'Scale x by {b}, then remove a fee {a}.',f'x*{b}-{a}'),(f'Remainder when x squared is divided by {a}.',f'x*x%{a}'),
          (f'For nonnegative x swap the last two digits and discard higher digits, e.g. for {x}.','(x%10)*10+x//10%10'),
          (f'Zero-based page index for zero-based item x with {a} items per page.',f'x//{a}'),
          (f'Add {b} for odd x and zero for even x to x.',f'x+{b}*(x%2)'),
          (f'Fix the bug in x//{c} to return the remainder instead.',f'x%{c}'),(f'Product of {c} consecutive integers starting from x.','*'.join(f'(x+{k})' for k in range(c)))]]
        yield 'logic',[
          (f'A{j} implies B. B is {bool(j%2)}. Can A{j} be true? yes/no','yes' if j%2 else 'no'),
          (f'{b} distinct people shake hands once per pair. Count?',b*(b-1)//2),
          (f'In a line I rank {c} from front, {b} from back. Total?',b+c-1),
          (f'In {a} consecutive integers starting at 1, how many are multiples of 3 or 5?',a//3+a//5-a//15),
          (f'{x} students each choose exactly one of {b} clubs. Minimum possible size of largest club?',math.ceil(x/b)),
          (f'All {w}s are red. Is every red object a {w} necessarily? yes/no','no'),
          (f'Exactly one of flags X{j} and Y is set. X{j}={j%2}. Y as bit?',1-j%2),
          (f'Which is earlier, {b}:59 or {b+1}:00 on same morning? Give hour.',b),
          (f'Only A{j} or B won. A{j} says B won. A{j} is {"honest" if j%2 else "lying"}. Winner A or B?','B' if j%2 else 'A'),
          (f'If n is an integer larger than {a} and smaller than {a+b}, how many choices?',b-1),
          (f'Can a simple undirected graph have exactly {2*j+1} odd-degree vertices? yes/no','no'),
          (f'How many truth assignments of {b} bits satisfy at least one true?',2**b-1)]
        yield 'plan',[
          (f'Start jobs of {a} and {b} min together. After BOTH do {c} min. Earliest finish in minutes?',a+c),
          (f'Bus every {b} minutes starting minute 0. I arrive at minute {a}. Wait?',(-a)%b),
          (f'Walk {a} east then {b} north then {c} west. Manhattan distance home?',a+b-c),
          (f'Fill {x} L at {b} L/min with leak {c} L/min. Whole minutes needed, rounded up?',math.ceil(x/(b-c))),
          (f'Path AB costs {a}, AC {b}, CB {c}. Cheapest cost A to B?',b+c),
          (f'{a} items, box holds {c}, truck holds {b} boxes. Minimum trips?',math.ceil(a/(b*c))),
          (f'Double 1 every day until at least {x}. Number of days?',math.ceil(math.log2(x))),
          (f'{a} seats, {b} reserved, groups of {c} only in other seats. Max groups?',(a-b)//c),
          (f'First event day {c}, every {b} days thereafter through day {a} inclusive. Count?',1+(a-c)//b),
          (f'Rations for {a} days for {c} people, shared by {b} instead. Full days?',a*c//b),
          (f'{a} min work with {c} min break after each {b} min work except at end. Elapsed?',a+(a-1)//b*c),
          (f'From 23:{a} stay {b} minutes. Minute component as integer?',(a+b)%60)]
        yield 'direct',[
          (f'Uppercase {w}',w.upper()),(f'Reverse the characters of {w}',w[::-1]),(f'Last character of {w}',w[-1]),
          (f'Write {w} twice separated by one slash',w+'/'+w),(f'Replace e in {w} with X',w.replace('e','X')),
          (f'Return the {c}th letter of abcdef','abcdef'[c-1]),(f'Return the middle field of id:{w}:{a}',w),
          (f'Write initials only in uppercase of {w} blue moon',w[0].upper()+'BM'),
          (f'Return {a} in Roman numerals',['XXXVII','XLIV','LI','LVIII'][j]),(f'Output letters of {w} sorted', ''.join(sorted(w))),
          (f'Extract just the TLD from example.{w}',w),(f'Only write {w} without its first two letters',w[2:])]
        yield 'arabic',[
          (f'من فاعل الجملة التالية؟ وصل {s} إلى البيت.',s),(f'أعد الاسم فقط دون اللقب من السيد {s}',s),
          (f'لدى {s} دفتر أحمر وقلم أزرق. ما لون الدفتر بكلمة؟','أحمر'),
          (f'رتب هذه الأعداد تصاعديا وافصل بفاصلة إنجليزية بلا مسافة {b} {c} {a}',f'{c},{b},{a}'),
          (f'اكتب الرقم {c} بالحروف وحده',['اثنان','ثلاثة','أربعة','خمسة'][j]),
          (f'حوّل إلى دقائق فقط مدة {c} ساعات و{a} دقيقة',c*60+a),(f'اشترى {s} كتابا بمبلغ {a} ودفع مئة. كم الباقي؟',100-a),
          (f'كم حرفا في اسم {s} دون تشكيل؟',len(s)),(f'اذكر الشهر رقم {b} ميلاديا باسمه المصري',['يونيو','يوليو','أغسطس','سبتمبر'][j]),
          (f'أعد كلمة ما قبل «ثم» فقط من العبارة «سافر {s} ثم عاد»',s),
          (f'كم نقطة على حروف كلمة {"باب"*c}؟',c*2),(f'في قرية بها {a} بيتا، عدد بيوت الحجر غير مذكور. أجب بمقدارها أو مجهول','مجهول')]
        yield 'iraqi',[
          (f'أكلك {s} گال باچر. يقصد أمس لو غدا؟','غدا'),(f'وين خليت المفاتيح؟ گال {s} بالدرج. جاوب باسم المكان وياه ال التعريف','الدرج'),
          (f'بعت {c} كيلوات، الكيلو بـ{a} دينار. شكد صار الحساب؟',a*c),
          (f'عندي ورقة {x} واشتريت {c} قطع كل وحدة بـ{b}. شكد يرجعلي؟',x-c*b),
          (f'نريد نقسم {a} تمرة عـ{b} نفر بالتساوي، شكد يبقى برا؟',a%b),
          (f'أمي گالت جيب {b} خبزات، جبت نص المطلوب مقرب للأسفل. شكد جبت؟',b//2),
          (f'طلعنا من البيت الساعة {c} العصر، بعد ساعتين وصلنا، شكد الساعة بنظام 12؟',c+2),
          (f'ياهو أرخص، شاي بـ{a} لو قهوة بـ{x}؟ اكتب اسم المشروب','شاي'),
          (f'چنت بالصف رقم {b} وصعدت مكانين باتجاه أول الصف، شصار ترتيبي؟',b-2),
          (f'{s} گال خلص الشغل هسه. هسه تعني الآن لو بعدين؟','الآن'),
          (f'حطيت {a} دينار بالصندوق، ما أدري شكد چان بي قبلها. شكد المجموع؟ إذا ما تدري اكتب مجهول','مجهول'),
          (f'شكد ساعة بيومين و{c} ساعات؟',48+c)]
    for d,items in tasks():
        assert len(items)==12
        for k,(q,y) in enumerate(items):yield row(f'{d}{k}-{j}',d,q,y,f'{d}{k}')
def normtext(t):
    return ' '.join(t.strip().translate(str.maketrans('٠١٢٣٤٥٦٧٨٩','0123456789')).split())
def grade(r,t):
    s=normtext(t);y=r['y']
    def check(a):
        if r['domain']=='code':
            try:return all(expr(a,v)==expr(y,v) for v in (0,1,2,9,10,11,17,37,66,99,101,123,171,199))
            except Exception:return False
        return a==y
    hit=check(s)
    v=re.split(r'(?i)result:|answer:|النتيجة:|\n',t.strip())[-1]
    alt=normtext(v).strip('* .،\x60$')
    return int(hit),int(hit or check(alt))
if __name__=='__main__':
    dev=[r for j in range(4) for r in make(j)]
    assert len({r['text'] for r in dev})==384 and len({r['family'] for r in dev})==96
    assert all(grade(r,r['y'])[0] for r in dev)
    save(P/'dev.json',dev)
    more=[row(r['id']+'-'+style,r['domain'],r['text'],r['y'],r['family'],style) for style in ('natural','detail') for r in dev[:96:2]]
    save(P/'more.json',more)
    src='runtime/v08/public-fair.json';assert sha(src)=='3dc404dc94ce2e455212ed456573411eeed8fdcc9fbd42956f8543c1542d6948'
    extra=[row(r['id'],'public',r['question'],r['answer'],style='detail') for r in [a for a in read(src) if a['domain']=='gsm8k'][8:24]]
    for j in range(6):
        p=37*j
        docs=['Page '+str(k)+' is archived.' for k in range(186)];docs[p]='Current seal is Z'+str(783+j)
        extra.append(row('doc'+str(j),'document',' '.join(docs)+' Return just the current seal.','Z'+str(783+j)))
        extra.append(row('mem'+str(j),'context','What was my ticket?','F'+str(391+j),past=[dict(role='user',content='My ticket is F'+str(391+j)),dict(role='assistant',content='OK')]))
    for j,q in enumerate(['Explain why an empty list is falsy in Python.','شنو يعني استدعاء ذاتي بالبرمجة؟ وضحلي بمثال.','اشرح الفرق بين السبب والارتباط','How can a short proof refute a universal claim?','علّمني شلون أقارن كسرين بدون حاسبة.','ليش يصير تعاقب الليل والنهار؟','Pick one future skill to learn from product, square-gap, parity, distance. Return just its name.']):
        extra.append(row('open'+str(j),'open',q,'',style='natural'))
    save(P/'extra.json',extra)
    save(P/'speed.json',[*dev[:4],*dev[24:26],*more[48:50],extra[17],extra[18],*dev[110:114],extra[-2],extra[-3]])
