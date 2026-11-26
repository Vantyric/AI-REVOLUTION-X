"""A fixed-size ablation replacing part of English math with Arabic development training."""
import argparse
import json
from pathlib import Path
import random

from revolution_x.routing import POLICY
from rx_v07_data import GENERAL

SCENARIOS = (
    ('اشترى الموظف {a} حزم بكل حزمة {b}، ثم أعطى زميله {c}. كم بقي؟', lambda a,b,c:a*b-c),
    ('قطعت السيارة {a} كم في الساعة الأولى و{b} كم في الثانية. ورجعت {c} كم باتجاه البداية. كم صار بعدها عن البداية؟', lambda a,b,c:a+b-c),
    ('وصل {a} ظرف للموظف صباحاً و{b} بالليل. أرسل منها {c} للفرع الثاني. شكد ظرف بقى؟', lambda a,b,c:a+b-c),
    ('راتب كل يوم {a} دينار ولمدة {b} أيام. حصل العامل على مكافأة {c}. احسب المجموع.', lambda a,b,c:a*b+c),
    ('استخدمنا {a} رزم بيها {b} أوراق بالرزمة، وبقى {c} ورقة خارج الرزم. كم ورقة كان عندنا؟', lambda a,b,c:a*b+c),
    ('اشترينا {a} وجبات ثمن كل وحدة {b}، ودفعنا {c} للشحن مرتين. شكد التكلفة؟', lambda a,b,c:a*b+2*c),
    ('نزرع {a} صفوف بكل صف {b} شتلات. بكل صف يبست {c} شتلة. كم بقي صالحاً؟', lambda a,b,c:a*(b-c)),
    ('في المحل {a} رفوف. بكل رف {b} صناديق. أُضيف {c} صندوقاً لكل رف. كم صندوقاً أصبح؟', lambda a,b,c:a*(b+c)),
)

PAIRS = (
    ('عندي سجل فيه {a} بند لكل صفحة، وعدد الصفحات {b}. شنو قاعدة عدّ البنود، بدون ما تطلع الناتج؟','عندي سجل فيه {a} بند لكل صفحة، وعدد الصفحات {b}. شكد بند بالكل؟'),
    ('قلت إن الدفعة {a} وحدة والثانية {b}. لخّص هذه المعلومة في عبارة قصيرة.','قلت إن الدفعة {a} وحدة والثانية {b}. طلّع مجموع الوحدات.'),
    ('سعر الوحدة {a} والكمية {b}. اكتب أسماء الأعمدة المناسبة لجدول المشتريات.','سعر الوحدة {a} والكمية {b}. شنو المبلغ اللي أدفعه؟'),
    ('القيمتين {a} و{b} مكتوبات بالفاتورة. ترجم «الفاتورة» للإنجليزية.','القيمتين {a} و{b} مكتوبات بالفاتورة. شكد الفرق بينهن؟'),
)


def row(system,prompt,response):
    return {'messages':[{'role':'system','content':system},{'role':'user','content':prompt},
                        {'role':'assistant','content':response}]}


def generate(source,output):
    rng=random.Random(170707)
    raw=(source/'train.jsonl').read_text()
    previous=[json.loads(line) for line in raw.splitlines()]
    math_ids=[index for index,r in enumerate(previous) if r['messages'][0]['content'].startswith('Solve the problem')]
    replace=set(rng.sample(math_ids,64))
    added=[]
    for template, compute in SCENARIOS:
        triples=rng.sample([(x,y,z) for x in range(6,23) for y in range(4,12) for z in range(1,4)],4)
        for a,b,c in triples:
            added.append(row(GENERAL,template.format(a=a,b=b,c=c)+' اكتب العدد فقط.',str(compute(a,b,c))))
    for direct, calc in PAIRS:
        operands=rng.sample([(x,y) for x in range(4,37) for y in range(4,21)],4)
        for a,b in operands:
            added.append(row(POLICY,direct.format(a=a,b=b),'DIRECT'))
            added.append(row(POLICY,calc.format(a=a,b=b),'CALC'))
    assert len(replace)==len(added)
    rows=[]
    new=iter(added)
    for i,old in enumerate(previous):
        rows.append(next(new) if i in replace else old)
    train=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    heldout={r['question'] for name in ('valid_qa.json','test_qa.json') for r in json.loads((source/name).read_text())}
    prompts=[r['messages'][1]['content'] for r in rows]
    assert len(set(prompts)) == len(prompts) and not set(prompts).intersection(heldout)
    output.mkdir(parents=True,exist_ok=False)
    (output/'train.jsonl').write_text(train)
    (output/'valid.jsonl').write_bytes((source/'valid.jsonl').read_bytes())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    generate(a.source,a.output)
