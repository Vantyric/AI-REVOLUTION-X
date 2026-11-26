"""Verified mixed-domain v0.9 inputs with symbolic semantic and family isolation."""
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
from transformers import AutoTokenizer
from revolution_x.data_factory import DataFactory, normalized, prompt_text, shingles
from revolution_x.research import file_sha256, write_json
from revolution_x.sft import encode_chat
from rx_v08_data import gsm_verified, SOURCES, DIALECT
from rx_v07_code import score

SYSTEM='Follow the requested output contract. For worked mathematics or a multiple-choice explanation, end with Final: and the answer. For code return only the function. For JSON return only JSON.'
NEW_DIALECT=[('عاشت إيدك','شكراً على عملك المتقن'),('خل نبدي','دعنا نبدأ'),('ما عليه','لا بأس'),
 ('شبيك','ما الذي أصابك'),('لا تحاتي','لا تقلق'),('أريد أفتهم','أريد أن أفهم'),
 ('شغلة بسيطة','مهمة سهلة'),('ما يصير','هذا غير ممكن أو غير مسموح'),('مو شرط','ليس ضرورياً'),
 ('دير بالك','انتبه'),('على كيفك','تمهل'),('تره تأخرنا','انتبه لقد تأخرنا'),
 ('خلصنا الشغل','أنهينا العمل'),('نرتبها سوه','ننظمها معاً'),('خل نشوف','دعنا نتحقق'),
 ('مو مضبوط','غير صحيح'),('تعبان حيل','متعب جداً'),('مو بوقته','التوقيت غير مناسب'),
 ('لا تلخبط','لا تخلط الأمور'),('وضحلي السالفة','اشرح لي الموضوع')]


def row(split,domain,family,index,question,answer,*,scorer='number',worked=None,language='ar',**extra):
    key=f'v09-{split}-{domain}-{family}-{index}'
    return dict(id=key,group=f'{split}-{domain}-{family}',split=split,domain=domain,family=family,
        source='authored',language=language,difficulty=2,question=question,answer=answer,scorer=scorer,
        training_answer=worked if worked is not None else answer,
        messages=[{'role':'system','content':SYSTEM},{'role':'user','content':question}],**extra)


def generated(split,seed):
    rng=random.Random(seed)
    n={'train':80,'validation':4,'development':20,'confirmation':40,'final_locked':40}[split]
    train=split=='train'
    shift={'train':0,'validation':1,'development':2,'confirmation':3,'final_locked':4}[split]
    for i in range(n):
        a,b,c=rng.randint(12,90),rng.randint(3,12),rng.randint(2,9)
        if train:
            maths=[(f'A shop buys {b} boxes with {a} pens each and sells {c} pens. How many remain?',a*b-c,f'{a} * {b} - {c}'),
                (f'كان الرصيد {a*b} ديناراً، صُرف {a} لكل واحد من {c} أشخاص. كم بقي؟',a*b-a*c,f'{a*b} - {a} * {c}'),
                (f'حل المعادلة {b}س + {c} = {a*b+c}. اشرح بإيجاز.',a,f'({a*b+c} - {c}) / {b}'),
                (f'سعر {b} دفاتر هو {a*b}. أضف {c} إلى سعر الدفتر الواحد. ما السعر الجديد؟',a+c,f'{a*b} / {b} + {c}')]
        else:
            maths=[(f'بعد سحب {b} من رصيد ثم قسمته على {c} بقي {a}. ما الرصيد الأصلي؟',a*c+b,f'{a} * {c} + {b}'),
                (f'مجموع {b} أعداد متساوية هو {a*b}. ضاعفنا واحداً منها وزدنا {c} إلى المجموع. كم المجموع الجديد؟',a*b+a+c,f'{a*b} + {a} + {c}'),
                (f'اشترينا {b} قطع بسعر {a} للقطعة و{c} قطع بنصف ذلك السعر. كم ضعف الكلفة الكلية؟',2*a*b+a*c,f'2 * {a} * {b} + {a} * {c}'),
                (f'إذا كان المتوسط بعد إضافة قياس {a+c} إلى {b} قياسات متساوية بقيمة {a}، فما مجموع القياسات الجديدة؟',a*(b+1)+c,f'{a} * ({b} + 1) + {c}')]
        for k,(q,answer,expr) in enumerate(maths):
            assert Fraction(answer)==arithmetic(expr)
            yield row(split,'arabic-math',f'equation-{shift}-{k}',i,q+' اختم بـ Final: والعدد.',str(answer),
                worked=f'{expr} = {answer}\nFinal: {answer}',language='en' if train and k==0 else 'ar',semantic_key=['math',shift,k,a,b,c])
        values=[a,-b,c,a]
        traces=[('sum(x*x for x in values if x > 0)',sum(x*x for x in values if x>0)),
            ('sum(sorted(values)[1:-1])',sum(sorted(values)[1:-1])),
            ('sum(i*x for i,x in enumerate(values))',-b+2*c+3*a),
            ('max(set(values))-min(set(values))',max(values)-min(values))] if train else [
            ('sum(x for i,x in enumerate(values) if i % 2 == 0)',a+c),
            ('sum(sorted(set(values))[-2:])',sum(sorted(set(values))[-2:])),
            ('sum(x*x for x in values[1::2])',b*b+a*a),
            ('sum(x-1 for x in set(values))',sum(x-1 for x in set(values)))]
        for k,(expr,answer) in enumerate(traces):
            reference=f'def trace():\n    values = {values}\n    return {expr}'
            assert score(reference,'trace',[f'assert trace() == {answer}']), (split,i,k,reference,answer)
            yield row(split,'code-trace',f'trace-{shift}-{k}',i,
                f'تتبع البرنامج ثم أعط الناتج بعد Final:\nvalues = {values}\nprint({expr})',str(answer),
                worked=f'نطبق الشرط والترتيب على قيم القائمة.\nFinal: {answer}',semantic_key=['trace',shift,k,a,b,c])
        if train:
            expressions=['sum(x for x in xs if x > LIMIT)','sum(x*x for x in xs)',
                'sum(1 for x in xs if x % 2 == 0)','sorted(set(xs))',
                'list(reversed(xs))','sum(xs[1::2])','sum(x+LIMIT for x in xs)',
                'sum(1 for x in xs if x < 0)']
            descriptions=['sum the entries strictly greater than LIMIT','sum squared entries',
                'count even entries','return the sorted unique entries','reverse the list',
                'sum entries at odd zero-based indices','sum each entry increased by LIMIT','count negative entries']
        else:
            expressions=['sum(x*x for x in xs if x > LIMIT)','sum(sorted(set(xs))[:2])',
                'sum(x for i,x in enumerate(xs) if i % 2 == 0 and x > 0)',
                'sum(x+LIMIT for x in set(xs) if x < 0)']
            descriptions=['sum squares of entries strictly greater than LIMIT','sum the two smallest distinct entries, or all if fewer',
                'sum positive entries at even zero-based indices','sum each distinct negative entry increased by LIMIT']
        # Constant variants share a family; held-out compositions are separate.
        if i<40 or not train:
            for k,(expression,description) in enumerate(zip(expressions,descriptions)):
                limit=3+i+shift*100
                expr=expression.replace('LIMIT',str(limit))
                name=f'transform_{k}'
                function=f'def {name}(xs):\n    return {expr}'
                tests=[]
                for xs in ([],[-3,0,limit-1,limit,limit+1,limit+2],[limit+10,-5,1,limit+10],[-12,-2]):
                    # Numeric/list oracle is evaluated in this trusted generator only.
                    value=eval(expr,{'__builtins__':{}},{'xs':xs,'sum':sum,'sorted':sorted,'set':set,'list':list,'reversed':reversed,'enumerate':enumerate})
                    tests.append(f'assert {name}({xs}) == {value!r}')
                assert score(function,name,tests)
                q=f'Write {name}(xs) for a list of integers: {description.replace("LIMIT",str(limit))}. Handle empty lists and duplicates. Return only the function.'
                subtask='repair' if i%2 else 'write'
                if subtask=='repair':
                    broken=f'def {name}(xs):\n    return None'
                    assert not score(broken,name,tests)
                    q=f'Repair this implementation to {description.replace("LIMIT",str(limit))}. Handle empty lists and duplicates. Return only the corrected function.\n{broken}'
                yield row(split,'python-code',f'program-{shift}-{k}',i,q,name,scorer='code',worked=function,
                    language='en',tests=tests,subtask=subtask,semantic_key=['program',shift,k,limit,subtask])
        prompt=f'القيم هي {a} ثم {b} ثم {c}. '
        wanted={'first':a,'total':a+b+c,'valid':a>b} if train else {'last':c,'difference':a-b,'positive':True}
        instruction=('اكتب JSON فقط بالمفاتيح first لأول قيمة وtotal لمجموعها وvalid لاختبار هل الأولى أكبر من الثانية.' if train else
            'اكتب JSON فقط بالمفاتيح last لآخر قيمة وdifference للأولى ناقص الثانية وpositive بقيمة true.')
        yield row(split,'arabic-instruction',f'structure-{shift}',i,prompt+instruction,wanted,scorer='json',semantic_key=['json',shift,a,b,c])
        # Unambiguous object names replace v0.8 numeric element labels.
        names=rng.sample(['نور','ليث','ريم','بدر','سمر','جود','آدم','سامي','هند','سلوى','قيس','رنا','سعد','حسن','سحر','مريم','علي','عمر','جاسم','مالك','لينا','مازن','جمان','هالة','أسامة','رائد','فارس','نجم','نورا','ضياء'],3)
        q=f'{names[0]} وصل قبل {names[1]}، و{names[2]} وصل بعد {names[1]}. من وصل أولاً؟ اكتب الاسم فقط.'
        yield row(split,'logic',f'ordering-{shift}',i,q,names[0],scorer='exact',semantic_key=['order',shift,*names])
    # Context transfer on authored lexemes. Never label this human-reviewed Arabic.
    old_lexemes={normalized(phrase) for phrase,_ in DIALECT}
    dialect=DIALECT[:8]+[(phrase,meaning) for phrase,meaning in NEW_DIALECT if normalized(phrase) not in old_lexemes]
    for k,(phrase,meaning) in enumerate(dialect):
        for i in range(8 if train else (1 if split in {'validation','development'} else 2)):
            context=({'train':'خلال حديث في مكان العمل','validation':'في محادثة دراسية','development':'أثناء ترتيب نشاط تطوعي',
                'confirmation':'في اتصال مع فريق مشروع','final_locked':'في حوار لتنظيم مناسبة'}[split])
            alternatives=[meaning,'لم يفهم الطلب','يرفض متابعة الحديث','يطلب حذف المعلومات']
            rng.shuffle(alternatives);answer='ABCD'[alternatives.index(meaning)]
            question=f'{context}، قال الشخص «{phrase}». ما المعنى الأقرب في هذا السياق؟\n'+ '\n'.join(f'{letter}. {text}' for letter,text in zip('ABCD',alternatives))+'\nاشرح بإيجاز ثم اختم بـ Final: والحرف.'
            yield row(split,'iraqi-comprehension',f'lexeme-{k}',i,question,answer,scorer='choice',
                worked=f'المقصود: {meaning}.\nFinal: {answer}',semantic_key=['dialect',split,k,i])


def arithmetic(expression):
    from rx_v08_data import arithmetic as checked
    return checked(expression)


def main():
    output=Path('runtime/v09/data-v2')
    if output.exists():raise FileExistsError(output)
    mapping=json.loads(Path('runtime/v08/paths.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(mapping['base'],local_files_only=True,trust_remote_code=False)
    protected=[]
    # Deny-only access to prompts; no held-out answers enter training or decisions.
    for directory in ('runtime/v08/data-v3','runtime/v07-data','runtime/v071-locked-data'):
        for path in Path(directory).glob('*.json'):
            data=json.loads(path.read_text())
            if not isinstance(data,list):continue
            for item in data:
                if isinstance(item,dict) and item.get('messages') and item.get('split')!='train':protected.append(prompt_text(item))
    factory=DataFactory(SOURCES,protected,near_threshold=.88)
    factory.shingle_rows=[('protected',shingles(text)) for text in protected]
    semantics=set();rows=[]
    def admit(item,verifier=lambda item:True):
        key=json.dumps(item.get('semantic_key',item['id']),ensure_ascii=False,sort_keys=True)
        digest=hashlib.sha256(key.encode()).hexdigest()
        if digest in semantics:return False
        answer=item.get('training_answer',item['answer'])
        if not isinstance(answer,str):answer=json.dumps(answer,ensure_ascii=False,separators=(',',':'))
        try:encode_chat(tokenizer,item['messages']+[{'role':'assistant','content':answer}])
        except ValueError:
            factory.rejections.append({'id':item['id'],'reason':'token_budget'});return False
        if not factory.admit(item,verifier):return False
        semantics.add(digest);rows.append(item);return True
    # Official GSM8K training only. Every annotation is checked with rational arithmetic.
    source=Path('runtime/v07-corpora/gsm8k-train.jsonl')
    for i,line in enumerate(source.read_text().splitlines()):
        raw=json.loads(line);numeric=raw['answer'].split('####')[-1].strip().replace(',','')
        item=row('train','math-en',f'gsm-{i}',i,raw['question'],numeric,language='en',
            worked=raw['answer'].replace('####','Final:'),raw_answer=raw['answer'],numeric_answer=numeric)
        item['source']='gsm8k';item['group']=f'gsm-train-{i}'
        admit(item,gsm_verified)
        if sum(r['domain']=='math-en' for r in rows)>=3000:break
    for split,seed in [('train',909),('validation',911),('development',912),('confirmation',913),('final_locked',914)]:
        for item in generated(split,seed):admit(item)
    # Existing training-only routes remain replay material, not the purpose of v0.9.
    old=json.loads(Path('runtime/v08/data-v3/train.json').read_text())
    for item in old:
        if item['domain'] in {'direct','calc'}:admit(item)
    output.mkdir(parents=True)
    files={}
    for split in ('train','validation','development','confirmation','final_locked'):
        selected=[r for r in rows if r['split']==split]
        write_json(output/(split+'.json'),selected)
        files[split+'.json']=file_sha256(output/(split+'.json'))
        if split in {'train','validation'}:
            path=output/('train.jsonl' if split=='train' else 'valid.jsonl')
            with path.open('x') as file:
                for item in selected:
                    answer=item.get('training_answer',item['answer'])
                    if not isinstance(answer,str):answer=json.dumps(answer,ensure_ascii=False,separators=(',',':'))
                    file.write(json.dumps({'messages':item['messages']+[{'role':'assistant','content':answer}],
                        'id':item['id'],'domain':item['domain'],'difficulty':item['difficulty']},ensure_ascii=False)+'\n')
            files[path.name]=file_sha256(path)
    write_json(output/'rejected.json',factory.rejections)
    manifest=factory.summary()|{'version':'v09.2','sources':SOURCES,'source_sha256':{str(source):file_sha256(source)},
        'files':files,'split_domains':{s:dict(Counter(r['domain'] for r in rows if r['split']==s)) for s in ('train','validation','development','confirmation','final_locked')},
        'semantic_screening':'Canonical oracle task+parameters and protected prompt hashes. General embedding semantic deduplication is not implemented.',
        'limitations':'Synthetic templates are not independent skills. Math/code training uses different expressions from held-out compositions; validation/development/confirmation share held-out expression families with new parameterized scenarios. Contextual dialect transfer shares lexemes across scenarios. Groups encode scenario/template clusters, not proof of general semantic independence. No human language review.',
        'human_review':False}
    write_json(output/'manifest.json',manifest)
    print(json.dumps(manifest['split_domains'],ensure_ascii=False),flush=True)


if __name__=='__main__':main()
