"""Build Arabic worked math and verified code repairs with separate skill-level splits."""
import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import warnings

from rx_v07_code import score
from rx_v07_data import case, parse_jsonl

SYSTEM = 'حل المسألة باختصار. في سطر مستقل اكتب Final: ثم العدد النهائي.'
REPAIR = 'أعد دالة Python كاملة بعد التصحيح. اكتب الدالة فقط.'
REPAIRS = [
    ('even_total','xs','return sum(x for x in xs if x % 2 == 1)','return sum(x for x in xs if x % 2 == 0)',
     'اجمع الأعداد الزوجية فقط', ['assert even_total([1,2,4,7])==6','assert even_total([])==0']),
    ('at_least','xs, limit','return [x for x in xs if x > limit]','return [x for x in xs if x >= limit]',
     'أدرج أيضاً الأعداد المساوية للحد', ['assert at_least([1,2,3],2)==[2,3]','assert at_least([],0)==[]']),
    ('flip_pairs','pairs','return [(a,b) for a,b in pairs]','return [(b,a) for a,b in pairs]',
     'اعكس موضعي العنصرين في كل زوج', ['assert flip_pairs([(1,4),(8,0)])==[(4,1),(0,8)]','assert flip_pairs([])==[]']),
    ('mean_or_zero','xs','return sum(xs)/len(xs)','return sum(xs)/len(xs) if xs else 0',
     'أرجع الصفر إذا القائمة فارغة', ['assert mean_or_zero([])==0','assert mean_or_zero([2,5])==3.5']),
    ('tail_without_last','xs','return xs[1:]','return xs[:-1]',
     'احذف آخر عنصر وحافظ على ترتيب العناصر الباقية', ['assert tail_without_last([8,4,7])==[8,4]','assert tail_without_last([2])==[]']),
    ('count_negative','xs','return sum(x <= 0 for x in xs)','return sum(x < 0 for x in xs)',
     'عد الأعداد السالبة دون الصفر', ['assert count_negative([-2,0,4,-3])==2','assert count_negative([0])==0']),
    ('wrap_index','i, n','return i // n','return i % n',
     'لف الفهرس إلى المجال من صفر إلى أقل من n عندما n موجب', ['assert wrap_index(7,5)==2','assert wrap_index(-1,5)==4']),
    ('upper_middle','xs','return sorted(xs)[(len(xs)-1)//2]','return sorted(xs)[len(xs)//2]',
     'للقائمة مرتبة خذ العنصر الأوسط الأعلى عند زوجية طولها', ['assert upper_middle([8,1,2,7])==7','assert upper_middle([2])==2']),
    ('drop_empty','xs','return [x for x in xs if len(x)==0]','return [x for x in xs if len(x)>0]',
     'احذف السلاسل النصية الفارغة فقط', ['assert drop_empty(["","a"," "])==["a"," "]','assert drop_empty([])==[]']),
    ('clip_values','xs, low, high','return [min(low,max(high,x)) for x in xs]','return [min(high,max(low,x)) for x in xs]',
     'اقطع كل قيمة ضمن الحدين الشاملين', ['assert clip_values([-4,2,8],0,5)==[0,2,5]','assert clip_values([],0,1)==[]']),
    ('adjacent_gaps','xs','return [a-b for a,b in zip(xs,xs[1:])]','return [b-a for a,b in zip(xs,xs[1:])]',
     'احسب الفرق باتجاه القائمة من كل عنصر إلى التالي', ['assert adjacent_gaps([2,7,3])==[5,-4]','assert adjacent_gaps([1])==[]']),
    ('rows_with_value','rows, target','return [row for row in rows if target not in row]','return [row for row in rows if target in row]',
     'أرجع الصفوف التي تحتوي القيمة فقط', ['assert rows_with_value([[3],[1,2],[]],2)==[[1,2]]','assert rows_with_value([[1]],9)==[]']),
]

# Different algebraic operation trees are assigned to each partition.
FAMILIES = {
 'train': [
    ('دفعت {a} ديناراً في كل واحد من {b} أيام ثم استرددت {c} ديناراً. شكد بقي من الكلفة؟', lambda a,b,c:(f'{a} × {b} = {a*b}. نطرح المبلغ المسترد {c}.',a*b-c)),
    ('في كل ساعة تشتغل {a} أجهزة. الشغل استمر {b} ساعات، وزاد العدد {c} جهازاً مرة واحدة. احسب المجموع.', lambda a,b,c:(f'المجموع المعتاد {a*b} ثم نضيف {c}.',a*b+c)),
    ('كان بالمعرض {a} كتب صباحاً، ووصل {b} كتاباً. بعدين تبرعوا بـ{c} كتب. كم كتاب بقي؟', lambda a,b,c:(f'بعد الاستلام {a+b} كتب. نطرح {c}.',a+b-c)),
    ('سيارة قطعت {a} كم ثم {b} كم. كرّرت نفس المسار {c} مرات. شكد المسافة؟', lambda a,b,c:(f'المسار الواحد {a+b} كم. نضربه في {c}.',(a+b)*c)),
    ('المخزن به {a} صناديق تحتوي {b} وحدات لكل صندوق. تلفت {c} وحدات من كل صندوق. كم وحدة صالحة؟', lambda a,b,c:(f'الصالح في الصندوق {b-c}. نضربه في {a}.',a*(b-c))),
    ('دفع التاجر {a} للصندوق واشترى {b} صناديق. دفع رسمين إضافيين كل واحد بمقدار {c}. احسب مجموع التكلفة.', lambda a,b,c:(f'الصناديق {a*b}. الرسمان {2*c}.',a*b+2*c)),
 ],
 'valid': [
    ('عدنا {a} حقيبة وفي كل حقيبة {b} كتاباً. أضيف {c} كتب إلى كل حقيبة. شكد المجموع؟', lambda a,b,c:(f'بكل حقيبة {b+c} بعد الإضافة. نضرب في {a}.',a*(b+c))),
    ('توزّع {a} قطعة على {c} مجموعات بالتساوي قدر الإمكان. أضف {b} إلى عدد القطع المتبقية خارج المجموعات. ما الناتج؟', lambda a,b,c:(f'الباقي من قسمة {a} على {c} هو {a%c}. نضيف {b}.',a%c+b)),
 ],
 'test': [
    ('يتكرر تسليم {a} حزمة من {b} قطع في كل يوم لمدة {c} أيام. اعتبر أن بكل يوم تُعاد قطعتان من مجموع ذلك اليوم. كم قطعة احتُفظ بها؟', lambda a,b,c:(f'صافي اليوم {a*b-2}. نضرب في {c}.',(a*b-2)*c)),
    ('إذا بدأ اليوم بـ{a} طرداً وأرسلنا {b} في أول فترة، ثم أرسلنا نصف ما تبقّى مقرباً للأسفل، كم بقي قبل وصول {c} طرود جديدة؟', lambda a,b,c:(f'قبل الإرسال الثاني {a-b}، والإرسال الثاني {(a-b)//2}. الطرود الجديدة لا تدخل في المطلوب.',a-b-(a-b)//2)),
    ('لإيصال {a} منتج نحتاج حاويات سعة كل واحدة {c}. كم حاوية نحتاج بعد إضافة {b} منتجاً حتى لو بقي فراغ في الأخيرة؟', lambda a,b,c:(f'العدد الكلي {a+b}. نقسم على {c} ونقرّب للأعلى.',(a+b+c-1)//c)),
    ('عمل فريقان. الأول أنجز {a} ملفات يومياً لمدة {c} أيام. الثاني أنجز {b} ملفات يومياً لمدة يومين، وأعاد العمل على ملف واحد لا يُحسب مرتين. كم ملفاً مختلفاً؟', lambda a,b,c:(f'الأول {a*c} والثاني {2*b-1}. نجمع الإنجازين.',a*c+2*b-1)),
 ],
}


def math_rows(split):
    rng=random.Random({'train':17071,'valid':27071,'test':37071}[split])
    count={'train':22,'valid':8,'test':8}[split]
    for group,(query,solve) in enumerate(FAMILIES[split]):
        values=rng.sample([(x,y,z) for x in range(24,58) for y in range(5,21) for z in range(2,5)],count)
        for index,(a,b,c) in enumerate(values):
            why,result=solve(a,b,c)
            key=f'v071-{split}-arithmetic-{group}-{index}'
            output=f'{why}\nFinal: {result}' if split=='train' else str(result)
            yield case(key,f'v071-{split}-arithmetic-{group}-{index}','arabic-math-explained',SYSTEM,
                       query.format(a=a,b=b,c=c),output)


def code_cases(mbpp, split, excluded, n):
    bounds=(511,600) if split=='valid' else (11,510)
    candidates=[r for r in mbpp if bounds[0]<=r['task_id']<=bounds[1] and not r['test_imports']
                                and f"mbpp-pure-{r['task_id']}" not in excluded]
    random.Random(170718 if split=='test' else 170719).shuffle(candidates)
    rows=[]
    for row in candidates:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',SyntaxWarning)
            node=ast.parse(row['code']).body[0]
        if not isinstance(node,ast.FunctionDef) or not score(row['code'],node.name,row['test_list']):
            continue
        key=f"v071-{split}-mbpp-{row['task_id']}"
        rows.append(case(key,key,'mbpp-pure','Return only a complete Python function.',
                         f"{row['prompt']} Use the function name {node.name}.",node.name,tests=row['test_list']))
        if len(rows)==n:
            break
    if len(rows)!=n:
        raise ValueError(f'Only {len(rows)} supported {split} task references')
    return rows


def make(source, mbpp_file, out):
    rng=random.Random(17071)
    previous=parse_jsonl(source/'train.jsonl')
    train=rng.sample(previous,132)
    for row in math_rows('train'):
        train.append({'messages':row['messages']+[{'role':'assistant','content':row['answer']}]})
    for name,args,bug,fix,instruction,tests in REPAIRS:
        broken=f'def {name}({args}):\n    {bug}'
        correction=f'def {name}({args}):\n    {fix}'
        if not score(correction,name,tests) or score(broken,name,tests):
            raise ValueError(f'Invalid reference or negative control: {name}')
        turn=case(name,name,'code-repair',REPAIR,f'{instruction}. أصلح الدالة المرفقة:\n{broken}',correction)
        train.append({'messages':turn['messages']+[{'role':'assistant','content':correction}]})
    rng.shuffle(train)
    excluded={r['id'] for r in json.loads((source/'mbpp_qa.json').read_text())}
    rows=json.loads(mbpp_file.read_text())
    valid=list(math_rows('valid'))+code_cases(rows,'valid',excluded,12)
    test=list(math_rows('test'))+code_cases(rows,'test',excluded,24)
    heldout={r['question'] for r in valid+test}
    if heldout & {r['messages'][1]['content'] for r in train}:
        raise ValueError('Train overlap')
    out.mkdir(parents=True,exist_ok=False)
    files={
      'train.jsonl':''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in train),
      # Training validation uses math rows only; code cases are judged by assertions.
      'valid.jsonl':''.join(json.dumps({'messages':r['messages']+[{'role':'assistant','content':f"Final: {r['answer']}"}]},ensure_ascii=False)+'\n'
                           for r in valid if r['domain']=='arabic-math-explained'),
      'valid_qa.json':json.dumps(valid,ensure_ascii=False,indent=2)+'\n',
      'test_qa.json':json.dumps(test,ensure_ascii=False,indent=2)+'\n',
    }
    manifest={'train':len(train),'verified_arabic_repairs':len(REPAIRS),'valid':dict(Counter(r['domain'] for r in valid)),
              'test':dict(Counter(r['domain'] for r in test)),'files':{k:sha256(v.encode()).hexdigest() for k,v in files.items()}}
    for name,body in files.items():
        (out/name).write_text(body)
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(manifest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--mbpp',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    make(a.previous,a.mbpp,a.output)
