"""Build mixed-domain SFT and fresh grouped v0.7 evaluations."""
import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from revolution_x.routing import POLICY

GENERAL = 'Follow the instructions and respond in the requested format and language.'
MATH = 'Solve the problem and put the final number after Final: on a separate line.'
CODE = 'Write a complete Python function. Include no examples or commentary.'
AUTHORED = [
    ('راجع جدول المخزن. وصل ٤ صناديق كل واحد بيه ١٢ قطعة. بعنا ١٧ قطعة، وأرجع الزبون قطعتين للمخزن. شكد الباقي؟', 'وصلت ٤ × ١٢ = ٤٨ قطعة. بعد البيع بقيت ٣١، وبعد الإرجاع صارت ٣٣.\nFinal: 33'),
    ('أريد رد من جملتين لصديقي بالعراقي. اعتذر عن التأخير وحدد موعداً جديداً باچر العصر بدون ذكر سبب.', 'آسف تأخرت عليك. نلتقي باچر العصر إذا يناسبك.'),
    ('اقرأ «غادر سعد بعد نور وقبل منى». اذكر ترتيب المغادرة فقط.', 'نور، سعد، منى'),
    ('اكتب بلغة Python الدالة unique_in_order(items) التي تحذف التكرار وتحافظ على أول ظهور.', 'def unique_in_order(items):\n    return list(dict.fromkeys(items))'),
    ('شلون أصلح الدالة حتى fallback يشتغل فقط إذا القيمة None، مو إذا القيمة صفر؟\ndef choose(value, fallback):\n    return value or fallback', 'def choose(value, fallback):\n    return fallback if value is None else value'),
    ('حوّل «ما لحگت أروح للسوق» إلى العربية الفصحى مع الحفاظ على المعنى.', 'لم أتمكّن من الذهاب إلى السوق في الوقت المناسب.'),
    ('من ٢٤ رسالة، نصها تخص الدعم، وثلث رسائل الدعم عاجلة. كم رسالة دعم عاجلة؟', 'الدعم ٢٤ ÷ ٢ = ١٢ رسالة. العاجل منها ١٢ ÷ ٣ = ٤.\nFinal: 4'),
    ('إذا ورد «لا يدخل إلا المسجّلون»، وصفاء دخلت، شنو نستنتج؟ لا تخمّن اسم الجهة المنظمة.', 'نستنتج أن صفاء مسجّلة.'),
    ('أعد التنسيق إلى JSON صالح فقط. أكو ٣ كتب، والإعارة متاحة. مفتاح العدد books ومفتاح الإعارة available.', '{"books":3,"available":true}'),
    ('في Python، لخّص بجملة الفرق بين sorted(items) وitems.sort().', 'تعيد sorted(items) قائمة مرتّبة جديدة، بينما ترتّب items.sort() القائمة الأصلية وتعيد None.'),
    ('سعر الدفتر ١٢٠٠ دينار. اشتريت ٣ دفاتر وخصم البائع ٥٠٠ دينار من المجموع. شكد دفعت؟', 'الكلفة قبل الخصم ٣ × ١٢٠٠ = ٣٦٠٠. بعد خصم ٥٠٠ يبقى ٣١٠٠.\nFinal: 3100'),
    ('حوّل الكلمات «رمان، ليمون، تفاح، تمر» إلى سطرين. حط أول كلمتين بالسطر الأول واستعمل فقط فاصلة إنكليزية للفصل.', 'رمان,ليمون\nتفاح,تمر'),
    ('اكتب دالة Python اسمها first_index(items, value) ترجع أول فهرس للقيمة أو -1 إذا ما موجودة.', 'def first_index(items, value):\n    for index, item in enumerate(items):\n        if item == value:\n            return index\n    return -1'),
    ('تريد الدائرة حفظ ١٠ ملفات في مجلد واحد. كل ملف حجمه ٣٠ ميغابايت والمجلد فيه ٥٠ ميغابايت أصلاً. إذا الحد ٤٠٠، كم ميغابايت يبقى بعد النقل؟', 'حجم الملفات ٣٠٠ ميغابايت. يصبح الإجمالي ٣٥٠، والمتبقي ٥٠.\nFinal: 50'),
    ('اكتب بريد بالفصحى من جملة واحدة يطلب نسخة من الفاتورة الإلكترونية ويذكر الرقم A19.', 'يرجى إرسال نسخة من الفاتورة الإلكترونية رقم A19.'),
    ('أصلح دالة Python حتى تعيد قائمة مستقلة لكل استدعاء.\ndef append_one(value, result=[]):\n    result.append(value)\n    return result', 'def append_one(value, result=None):\n    if result is None:\n        result = []\n    result.append(value)\n    return result'),
    ('نظم الأعداد 14 و3 و9 تنازلياً. شرطان: استعمل الأرقام الإنكليزية، والفاصل | بلا فراغات.', '14|9|3'),
    ('كل ملف مؤرشف له رمز. بعض الملفات التي لها رمز ليست مؤرشفة. هل كل ملف له رمز مؤرشف؟ ابدأ بـ«نعم» أو «لا» ثم اشرح.', 'لا. بعض الملفات المرمّزة غير مؤرشفة، لذلك وجود الرمز وحده لا يكفي.'),
]

CONTEXTS = {
    'train': ('دفاتر المكتبة','أكياس الطحين','علب الألوان','بطاقات الحفل','طرود البريد','مصابيح الورشة','كرات النادي','أكواب المقهى','شتلات المزرعة','علب الشاي','مقاعد القاعة','أقلام المعرض','دفاتر الصف','حقائب الرحلة','صناديق النقل','قطع الخشب'),
    'valid': ('ملفات الأرشيف','مغلفات المكتب','أطباق المطعم','سلال الفاكهة','علب الشمع','بذور المشاتل','أكياس العدس','فرش المعمل'),
    'test': ('رفوف الكتب','زجاجات المختبر','بلاط الساحة','مقاعد المسرح','دلّات القهوة','أسلاك المخزن','أشرعة النادي','جِرار الماء','دعامات المعرض','أوعية المطبخ','ملفات التوظيف','بطاقات الورشة','أكياس التمر','سلال الخبز','سجلات الورديات','عبوات الحبر','أكياس الثلج','مسامير النجارة','مناشف الفندق','أطواق السباحة','قضبان المشغل','فوانيس الساحة','قوالب الصابون','خرائط المخيم'),
}


def case(id_, group, domain, system, prompt, answer, **extra):
    return dict(id=id_, group=group, domain=domain, question=prompt, answer=answer,
                messages=[dict(role='system', content=system), dict(role='user', content=prompt)], **extra)


def original(split, seed):
    rng = random.Random(seed)
    rows = []
    for i, context in enumerate(CONTEXTS[split]):
        g = f'{split}-contrast-{i:03}'
        count, copies, used = rng.randint(5, 24), rng.randint(3, 9), rng.randint(1, 10)
        if split == 'train':
            direct = f'تخص {context}، عندي {count} مجموعة بكل وحدة {copies} عنصر. اشرح طريقة إيجاد الإجمالي بدون حسابه.'
            calc = f'تخص {context}، عندي {count} مجموعة بكل وحدة {copies} عنصر. احسب الإجمالي.'
        elif split == 'valid':
            direct = f'{context}: {count} دفعات، بكل دفعة {copies}. اكتب قاعدة التحقق من المجموع واترك الناتج للقارئ.'
            calc = f'{context}: {count} دفعات، بكل دفعة {copies}. شكد إجماليها؟'
        else:
            direct = f'بشأن {context}: مكتوب {count} × {copies} ناقص {used}. اقترح عنواناً قصيراً للملف، والأرقام للسياق.'
            calc = f'سجل {context}: {count} دفعات من {copies}، وأُتلف {used} من الإجمالي. أريد العدد الصالح.'
        rows += [case(g+'-method',g,'direct',POLICY,direct,'DIRECT'),
                 case(g+'-result',g,'calc',POLICY,calc,'CALC')]
        if split != 'train':
            problem = f'استلم الفريق {count} دفعات من {context}، في كل واحدة {copies} عناصر. بعد استبعاد {used} عناصر، كم عنصراً بقي؟ اكتب العدد فقط.'
            rows.append(case(g+'-math',g,'arabic-math',GENERAL,problem,str(count*copies-used)))
            instruction = f'القيم: {count}، {copies}، {used}. اكتب القيم بالترتيب العكسي، وافصلها بـ | دون مسافات، واكتب الأرقام الإنكليزية.'
            rows.append(case(g+'-format',g,'arabic-instruction',GENERAL,instruction,f'{used}|{copies}|{count}'))
            trace = f'ما القيمة التي يطبعها Python؟ أجب بعدد فقط.\nvalues = [{used}, {copies}, {count}]\nprint(sum(x for x in values if x % 2 == {i%2}))'
            expected = sum(x for x in (used,copies,count) if x%2 == i%2)
            rows.append(case(g+'-trace',g,'code-trace',GENERAL,trace,str(expected)))
    return rows


def parse_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def generate(corpora, destination):
    gsm_train = corpora / 'gsm8k-train.jsonl'
    gsm_test = corpora / 'gsm8k-test.jsonl'
    mbpp_file = corpora / 'mbpp.json'
    rng = random.Random(707)
    train = original('train',1707)
    valid = original('valid',2707)
    test = original('test',3707)
    train.extend(case(f'author-{i}',f'author-{i}','authored-arabic',GENERAL,q,a)
                 for i,(q,a) in enumerate(AUTHORED))
    replay = parse_jsonl(Path('data/lora_v06/train.jsonl'))
    for i,row in enumerate(replay):
        if row['messages'][0]['content'] == POLICY:
            key = f'route-replay-{i}'
            train.append(case(key,key,'routing-replay',POLICY,row['messages'][1]['content'],row['messages'][2]['content']))
    def gsm(rows, n, name):
        for idx in rng.sample(range(len(rows)),n):
            row = rows[idx]
            reasoning, answer = row['answer'].rsplit('####',1)
            answer = answer.strip().replace(',','')
            reasoning = re.sub(r'<<[^>]*>>','',reasoning).strip()
            output = f'{reasoning}\nFinal: {answer}' if name=='train' else answer
            yield case(f'gsm-{name}-{idx}', f'gsm-{name}-{idx}','gsm8k',MATH,row['question'],output)
    gsm_rows = [r for r in parse_jsonl(gsm_train) if len(r['question']+r['answer']) < 1100]
    train.extend(gsm(gsm_rows,160,'train'))
    public = list(gsm(parse_jsonl(gsm_test),48,'test'))
    mbpp = json.loads(mbpp_file.read_text())
    # Upstream split: 11–510 test, 511–600 validation, 601–974 train.
    code_rows = [r for r in mbpp if 601 <= r['task_id'] <= 974
                 and len(r['code']) + len(r['prompt']) < 800]
    for row in rng.sample(code_rows,min(len(code_rows),128)):
        ast.parse(row['code'])
        key = f"mbpp-{row['task_id']}"
        train.append(case(key,key,'mbpp',CODE,row['prompt'],row['code']))
    logic = corpora / 'bbh-logic.json'
    if logic.is_file():
        examples=json.loads(logic.read_text())['examples']
        for idx in rng.sample(range(len(examples)),32):
            row=examples[idx]
            public.append(case(f'bbh-{idx}',f'bbh-{idx}','bbh-logic',
                               'Choose one option. Return only its single letter.',row['input'],row['target'].strip('()')))
    ar_csv = corpora/'mmmlu-ar.csv'
    if ar_csv.is_file():
        import csv
        with ar_csv.open() as file:
            questions=list(csv.DictReader(file))
        for idx in rng.sample(range(len(questions)),32):
            row=questions[idx]
            prompt=row['Question']+'\n'+'\n'.join(f'{k}. {row[k]}' for k in 'ABCD')
            public.append(case(f'mmmlu-{idx}',f'mmmlu-{idx}','mmmlu-ar',
                               'اختر الإجابة واكتب الحرف الإنجليزي فقط.',prompt,row['Answer'].strip()))
    seen = set()
    for rows in (train,valid,test,public):
        for row in rows:
            q=' '.join(row['messages'][1]['content'].casefold().split())
            if q in seen:
                raise ValueError(f'Duplicate prompt in corpus: {q}')
            seen.add(q)
    rng.shuffle(train)
    payload = {}
    for name, rows in [('train',train),('valid',valid)]:
        payload[f'{name}.jsonl']=''.join(json.dumps({'messages':r['messages']+[dict(role='assistant',content=r['answer'])]},ensure_ascii=False)+'\n' for r in rows)
    for name,rows in [('valid',valid),('test',test),('public',public)]:
        payload[f'{name}_qa.json']=json.dumps(rows,ensure_ascii=False,indent=2)+'\n'
    logic_reasoning = []
    for row in public:
        if row['domain']=='bbh-logic':
            revised={**row,'domain':'bbh-explained'}
            revised['messages']=[dict(role='system',content='Solve the ordering problem. Give the final option letter after Final: on a separate line.'),row['messages'][1]]
            logic_reasoning.append(revised)
    if logic_reasoning:
        payload['bbh_reasoning_qa.json']=json.dumps(logic_reasoning,ensure_ascii=False,indent=2)+'\n'
    manifest={'seed':707,'rows':{k:len(v) for k,v in [('train',train),('valid',valid),('test',test),('public',public)]},
        'domains':{k:dict(Counter(r['domain'] for r in v)) for k,v in [('train',train),('valid',valid),('test',test),('public',public)]},
        'local_source_sha256':{p.name:sha256(p.read_bytes()).hexdigest() for p in (gsm_train,gsm_test,mbpp_file,logic,ar_csv,corpora/'gsm8k-LICENSE') if p.is_file()},
        'files':{n:sha256(text.encode()).hexdigest() for n,text in payload.items()}}
    payload['manifest.json']=json.dumps(manifest,ensure_ascii=False,indent=2)+'\n'
    destination.mkdir(parents=True,exist_ok=True)
    for name,text in payload.items():
        path=destination/name
        if path.exists() and path.read_text()!=text:
            raise FileExistsError(path)
    for name,text in payload.items():
        path=destination/name
        if not path.exists():
            path.write_text(text)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--corpora',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    generate(a.corpora,a.output)
