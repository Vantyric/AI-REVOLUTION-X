"""Authored multilingual data. Split by generation source, lexical ranges and construction."""
from rx_v18_common import *
from rx_v16_data import encode
langs=['en','ar','iq']
ops=['add','sub','larger','smaller','mul','div']
def op(k,a,b):
    return [a+b,a-b,max(a,b),min(a,b),a*b,a//max(b,1)][k]
def native(x):return str(x).translate(str.maketrans('0123456789','٠١٢٣٤٥٦٧٨٩'))
def digits(r):
    return [int(v)for v in re.findall(r'\d+',r)]
def row(f,l,q,y,k=-1):
    return dict(family=f,lang=langs[l],q=q,a=str(y),op=k)
def verbal(k,a,b,l,g):
    x=[['Add','Subtract in order','Larger of','Smaller of','Multiply','Divide in order'],
       ['اجمع','اطرح بالترتيب','الأكبر بين','الأصغر بين','اضرب','اقسم بالترتيب'],
       ['اجمعلي','اطرحلي بالترتيب','الأكبر شنو من','الأصغر شنو من','اضربلي','اقسملي بالترتيب']][l][k]
    y=[['sum','difference','maximum','minimum','product','quotient'],['مجموع','فرق','أكبر قيمة','أصغر قيمة','حاصل ضرب','ناتج قسمة'],['مجموع','فرق','الأعلى','الأقل','حاصل ضرب','ناتج قسمة']][l][k]
    sign=['+','-','max','min','*','/'][k]
    u,v=map(native if l and g.random()<.35 else str,(a,b))
    c=['and','و','ويا'][l];z=['Compute','احسب','شكد'][l]
    return g.choice([f'{x} {u} {c} {v}.',f'{z} {u} {sign} {v}',f'{z} {y} {u} {c} {v}؟',
       f'{u} {sign} {v} = ?',f'{x} {u}, {v}',f'{y} ({u}, {v})'])
def trainset():
    g=random.Random(180000)
    for _ in range(7200):
        l=g.randrange(3);k=g.randrange(6)
        a,b=g.sample(range(2,100),2)
        if k==1:a,b=max(a,b),min(a,b)
        if k==5:a*=b
        yield row('num-'+ops[k],l,verbal(k,a,b,l,g),op(k,a,b),k)
    for _ in range(520):
        a,b,c=g.sample(range(11,93),3);name=g.choice(['ندى','هيثم','مها','هالة','سعاد','فارس'])
        yield row('coref',2,f'{name} اختار صندوق {a}. بعدين بدلّه بصندوق {b}. يا واحد بقى عنده؟',b)
        yield row('chat',0,f'User: My seat is {a}. Assistant: Noted. User: The usher moved me to {c}. Where do I sit?',c)
        yield row('code',0,f'Python. xs = [{a},{c},{b}]. What does xs.pop(1) return?',c)
        yield row('plan',1,f'يلزم نقل {b} وحدة في حاويات تسع كل منها {a}. كم حاوية تكفي بأقل عدد؟',math.ceil(b/a))
        yield row('counter',0,f'A tank gains {a} litres. Then {b} leak. What net change would occur without the leak?',a)
        yield row('algebra',1,f'إذا كان س + {a} = {a+b} فما قيمة س؟',b)
        yield row('cause',2,f'المضخة تشتغل إذا الكهربا موجودة والصمام مفتوح. الكهربا موجودة بس الصمام مسدود بخزان {a}. ليش ما تشتغل؟',f'لأن صمام الخزان {a} مسدود.')
        yield row('missing',1,f'أُرسلت {a} رسالة يوم الخميس. كم رسالة أُرسلت يوم الجمعة؟',f'لا نعرف عدد رسائل الجمعة. العدد {a} يخص الخميس.')
        yield row('conflict',2,f'وصلني سعرين لنفس القطعة بنفس الوقت، {b} و{c}. أثق بيا سعر؟',f'السعرين مختلفين، {b} و{c}. تأكد من الفاتورة.')
        yield row('compound',0,f'Triple {a}, add {b} and subtract {c}. Explain in a sentence.',f'Three times {a} gives {3*a}. Adding {b} and subtracting {c} leaves {3*a+b-c}.')
        yield row('logic',1,f'الرمز {a} يفتح كل صندوق أحمر. هذا الصندوق أحمر. اذكر الرمز والسبب.',f'الرمز {a} يفتحه لأنه أحمر.')
    facts=[('الحديد','يتمدد عند التسخين'),('الصوت','يحتاج إلى وسط للانتقال'),('البذور','تحتاج إلى الماء للإنبات'),('المحيطات','تخزن جزءاً من حرارة الأرض'),('العدسة المحدبة','تجمع الأشعة المتوازية'),('الأوراق','تلتقط الضوء للبناء الضوئي')]
    for noun,adj in facts:
        for fmt in ['معلومة عن {}','هل تعرف شيئاً عن {}؟','اذكر خاصية تخص {}.']:
            yield row('science',1,fmt.format(noun),noun+' '+adj+'.')
def pilot():
    g=random.Random(871830)
    for j in range(12):
        l=j%3
        a,b=g.sample(range(120,990),2)
        b0=g.randrange(2,10)
        for k in range(6):
            x,y=a,b
            if k==1:x,y=max(x,y),min(x,y)
            if k==5:x,y=a*b0,b0
            if k==4:x,y=a,b0
            s,t=map(native if l and g.random()<.4 else str,(x,y))
            fmt=[
              ['Please add {} and {} together','أوجد مجموع {} مع {}','شكد يطلع مجموع {} ويا {}'],
              ['Find the difference of {} and {} in that order','كم فرق {} عن {} بالترتيب؟','اطرحلي هذني بالترتيب {} و {}'],
              ['Which is larger, {} or {}?','اختر العدد الأكبر من {} أو {}','يا رقم هو الأكبر {} لو {}'],
              ['Which is smaller, {} or {}?','اختر العدد الأصغر من {} أو {}','يا رقم هو الأصغر {} لو {}'],
              ['Evaluate the product of {} and {}','أوجد حاصل ضرب {} في {}','شكد حاصل ضرب {} في {}'],
              ['Find the quotient of {} over {}','أوجد ناتج قسمة {} على {}','شكد ناتج قسمة {} على {}']][k][l]
            yield row('word-'+ops[k],l,fmt.format(s,t),op(k,x,y),k)
        for k,sign in enumerate(['+','-','max','min','*','/']):
            x,y=((a*b0,b0)if k==5 else (a,b0)if k==4 else (max(a,b),min(a,b))if k==1 else (a,b))
            u,v=map(native if l and g.random()<.5 else str,(x,y))
            yield row('symbol-'+ops[k],l,['Just the number','الجواب رقماً','بس رقم'][l]+f' → {u} {sign} {v} ?',op(k,x,y),k)
        name=['Ria','Basel','Jude','Maya','Ola','Ari','Aya','Ivy','Will','Leo','Noor','Nash'][j]
        z=g.choice(['ح','ش','ب','ن','ي','ق'])+str(a)
        x,y=max(a,b),min(a,b)
        bit=j in (0,2,5,7,8,10)
        yield row('reason',0,f'All units in bin {z} are blue. '+(f'{name} owns a unit from {z}.'if bit else f'{name} owns a blue unit.')+f' Must it come from {z}? yes/no','yes'if bit else 'no')
        yield row('fix',1,f'ناتج {a} + {b} مكتوب {a+b+int(bit)}. أجب بصحيح أو خطأ.','خطأ'if bit else 'صحيح')
        yield row('trace',2,f'إذا A=[{a},{b}] ونفذنا A.reverse()، شنو A[0]؟',b)
        yield row('python',0,f'What is printed by print(sum(range({x}, {x+3})))?',3*x+3)
        yield row('plan',1,f'يحتاج تجهيز القطار {a} دقيقة ثم نقطع خمس محطات تستغرق كل منها {b0} دقائق. كم دقيقة في المجموع؟',a+5*b0)
        yield row('story',2,f'بيد سمر {x} بطاقة. راحت منها {y} بطاقة. شكد بقى؟',x-y,1)
        yield row('compose',0,f'Double {a} after first deducting {b0}.',2*(a-b0))
        yield row('retrieve',1,f'تقرير {a}. رمز الشحنة {z}. عنوانها مبنى {b}. اكتب رمزها فقط.',z)
        yield row('latest',2,f'اسمي {name}. گلتلك دوري {a}، بس هسه اتغيّر لـ{b}. شنو دوري هسه؟',b)
        yield row('noise',0,f'Repeat teh ticket after $ only. Skip {b}. Ticket: \u0024{a}.',a)
        yield row('unknown',1,f'في المخزن {a} صندوقاً. '+(f'الفارغة {b0} منها. 'if bit else '')+'كم صندوقاً فارغاً؟ اكتب مجهول عند نقص الدليل.',b0 if bit else 'مجهول')
        yield row('eq',0,f'For x − {a} = {b}, give x.',a+b,0)
        yield row('decimal',2,f'شكد {a}.5 زائد {b}.5 ؟',a+b+1)
        yield row('fraction',1,f'ما ربع {a*4}؟',a)
        yield row('prior',0,f'Where did {name} leave the key? It was on shelf {a} before the move to shelf {b}. Give the final number.',b)
        yield row('long',l,[f'Explain why {a} samples might still give a biased estimate.',f'اقترح خطة من فقرتين لتصنيف {a} كتاباً مع تعليلها.',f'اشرحلي بثلاث جمل ليش تجربة وحدة على {a} حالة ما تكفي.'][l], '')
        yield row('open',l,[f'Write a brief dialogue set at gate {a}.',f'لخص أثر المطر في حديقة مساحتها {a} متراً.',f'احچيلي سالفة عن الباص رقم {a} بلهجتنا.'][l],'')
    for en,ar,y in [('Venus','الزهرة','2'),('Mars','المريخ','4'),('Earth','الأرض','3'),('Mercury','عطارد','1'),('Neptune','نبتون','8'),('Saturn','زحل','6'),('Uranus','أورانوس','7'),('Jupiter','المشتري','5')]:
        yield row('space',1,f'ما ترتيب {ar} من الشمس؟ اكتب رقماً.',y)
        yield row('space-en',0,f'Give the orbital order of {en} starting at 1 for Mercury.',y)
def entities():
    rng=random.Random(18879)
    for axis in ('name','verb'):
        for i in range(64):
            a,b=rng.sample(range(120,990),2)
            if axis=='name':
                n='Mira'+chr(65+i//8)+chr(97+i%8);o=n[:-1]+chr(97+(i+1)%8)
            else:n,o='Ada','Omar'
            for direction,first in itertools.product([0,1],repeat=2):
                verb=['received','spent'][direction]if axis=='name'else 'verb'+chr(65+i//8)+chr(97+i%8)
                q=(f'{verb} means '+['received','spent'][direction]+'. 'if axis=='verb'else '')+f'{n} {verb} {a}. {o} {verb} {b}. Change for '+(n if first else o)+'?'
                yield dict(axis=axis,group=i,q=q,target=(a if first else b)*(-1 if direction else 1),first=first,direction=direction)
def main():
    job=Run('data','freeze',1801)
    bank=list(pilot());ent=list(entities())
    train=list({r['q']:r for r in trainset()}.values());random.Random(1801).shuffle(train)
    old={v['q']for f in (S/'pilot.json',S/'corpus/teach.json',V/'corpus/train.json') for v in read(f)}
    assert not {r['q']for r in bank}&(old|{r['q']for r in train})
    assert len(set(r['q']for r in bank))==len(bank)
    save(job.path/'train.json',train);save(job.path/'pilot.json',bank);save(job.path/'entity.json',ent)
    job.finish(n=len(train),distinct=len(set(r['a']for r in train)),tokens=sum(len(encode(r['q']+' '+r['a']))for r in train),bytes=sum(len((r['q']+' '+r['a']).encode())for r in train),closed=sum(bool(r['a'])for r in bank),entities=len(ent),families=collections.Counter(r['family']for r in bank),languages=collections.Counter(r['lang']for r in train),hashes={p.name:sha(p)for p in job.path.glob('*.json')})
if __name__=='__main__':main()
