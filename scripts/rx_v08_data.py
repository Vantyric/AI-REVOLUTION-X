"""Licensed mixed training data and five distinct local evaluation splits."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import random
import re

from transformers import AutoTokenizer
from revolution_x.data_factory import DataFactory, prompt_text
from revolution_x.research import file_sha256, write_json
from revolution_x.routing import POLICY
from revolution_x.sft import encode_chat
from rx_v07_code import score as code_score

SOURCES = {
    'authored': {'license': 'MIT', 'url': 'local-authored-v08',
                 'verification': 'deterministic oracles and authored labels; native-speaker review pending'},
    'gsm8k': {'license': 'MIT', 'url': 'https://github.com/openai/grade-school-math',
              'verification': 'arithmetic annotations and final result cross-check; prose not independently proven'},
    'mbpp': {'license': 'CC-BY-4.0', 'url': 'https://huggingface.co/datasets/google-research-datasets/mbpp',
             'attribution': 'Austin et al., Program Synthesis with Large Language Models, Google Research',
             'verification': 'reference assertions in isolated restricted Python worker'},
}
SYSTEM = 'Follow the instructions. Give only the requested answer. For a worked solution, end with Final: and the final answer.'
DIALECT = [
    ('توني وصلت', 'وصلت قبل قليل'), ('ما لحگت', 'لم أتمكن في الوقت المناسب'),
    ('خليها يمك', 'احتفظ بها عندك'), ('هواية', 'كثير'), ('شوية', 'قليل'),
    ('ورا الدوام', 'بعد انتهاء العمل'), ('عدنا', 'لدينا'), ('يم الباب', 'بجانب الباب'),
    ('بعدني أنتظر', 'ما زلت أنتظر'), ('هسه', 'الآن'), ('باچر', 'غداً'), ('البارحة', 'أمس'),
    ('ماكو', 'غير موجود'), ('أكو', 'يوجد'), ('چنت', 'كنت'), ('راح أجي', 'سآتي'),
    ('دزلي', 'أرسل إلي'), ('خوش', 'جيد'), ('شكد', 'كم'), ('شنو', 'ماذا'),
    ('ليش', 'لماذا'), ('وين', 'أين'), ('شلون', 'كيف'), ('مو هالشكل', 'ليس بهذه الطريقة'),
    ('خل نراجع', 'دعنا نراجع'), ('على مود', 'من أجل'), ('خلي بالك', 'انتبه'), ('لا تستعجل', 'تمهل'),
    ('صارلي ساعة', 'مضت علي ساعة'), ('كلش زين', 'جيد جداً'), ('ما عليه', 'لا بأس'), ('على راحتك', 'كما يناسبك'),
]


def record(split, group, domain, prompt, answer, *, scorer='exact', difficulty=2, language='ar', **extra):
    return dict(id=group, group=group, split=split, domain=domain, language=language,
        difficulty=difficulty, source='authored', question=prompt, answer=answer, scorer=scorer,
        messages=[{'role': 'system', 'content': ('Return only a complete Python function. Do not add examples or explanation.' if domain == 'python-code' else SYSTEM)}, {'role': 'user', 'content': prompt}],
        verified=True, **extra)


def arithmetic(expression):
    tree = ast.parse(expression.replace(',', ''), mode='eval')
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            if isinstance(node.op, ast.Div): return left / right
        raise ValueError('Unsupported arithmetic annotation')
    return visit(tree.body)


def gsm_verified(row):
    raw = row['raw_answer']
    annotations = re.findall(r'<<([^<>]+)>>', raw)
    if not annotations:
        return False
    last = None
    for annotation in annotations:
        expression, result = annotation.rsplit('=', 1)
        last = Fraction(result.replace(',', '').strip())
        if abs(arithmetic(expression) - last) > Fraction(1, 10000):
            return False
    return last == Fraction(row['numeric_answer'])


def authored(split, seed):
    rng = random.Random(seed)
    count = {'train': 30, 'validation': 8, 'development': 16,
             'confirmation': 40, 'final_locked': 40}[split]
    # Explicit operation families differ across train/development/confirmation.
    for i in range(count):
        a, b, c = rng.randint(12, 72), rng.randint(2, 8), rng.randint(2, 9)
        label = f'{split}-scenario-{i:03}'
        mode = i % 5
        if split == 'train':
            math_cases = [
                (f'ثمن القطعة {a} ديناراً. اشترينا {b} قطع ودفعنا {a*b+c}. كم يرجع لنا؟', c,
                 f'{a*b+c} - {a} × {b} = {c}'),
                (f'تحتوي {b} صناديق على {a} كتاباً لكل صندوق. أُعير {c} كتاب. كم بقي؟', a*b-c,
                 f'{a} × {b} - {c} = {a*b-c}'),
                (f'عدد إذا أضفنا إليه {b} أعطى {a+b}. ما العدد؟', a, f'{a+b} - {b} = {a}'),
                (f'اشترينا {a} قلماً ثم {b} أقلام ثم تبرعنا بعدد {c}. ما الرصيد؟', a+b-c,
                 f'{a} + {b} - {c} = {a+b-c}'),
                (f'جهاز ينتج {a} قطعة في الساعة. كم ينتج في {b} ساعات؟', a*b, f'{a} × {b} = {a*b}'),
            ]
        elif split in {'validation', 'development'}:
            math_cases = [
                (f'تضاعف رصيد {a} ثم زاد {b} وسُحب {c}. كم بقي؟', 2*a+b-c, f'2 × {a} + {b} - {c} = {2*a+b-c}'),
                (f'متوسط ثلاثة قياسات هو {a}. أول قياس {a-b} والثاني {a+b-c}. ما الثالث؟', a+c,
                 f'3 × {a} - {a-b} - {a+b-c} = {a+c}'),
                (f'كان مجموع النقود {a*b}. وُزع بالتساوي على {b} أشخاص ثم أخذ كل شخص {c} إضافية. كم أصبح نصيب الواحد؟', a+c,
                 f'{a*b} ÷ {b} + {c} = {a+c}'),
                (f'قطار قطع {a*b} كيلومتراً في {b} ساعات. زادت سرعته {c}. ما السرعة الجديدة؟', a+c,
                 f'{a*b} ÷ {b} + {c} = {a+c}'),
                (f'قيمة {b}س ناقص {c} تساوي {a*b-c}. احسب س.', a, f'({a*b-c} + {c}) ÷ {b} = {a}'),
            ]
        elif split == 'confirmation':
            math_cases = [
                (f'مستطيل محيطه {2*(a+b)} وعرضه {b}. ما مساحته؟', a*b,
                 f'الطول {2*(a+b)} ÷ 2 - {b} = {a}. المساحة {a} × {b} = {a*b}'),
                (f'سعر سلعة {a*100} دينار وعليها خصم {b} بالمئة. كم السعر بعد الخصم؟', a*(100-b),
                 f'{a*100} × (100 - {b}) ÷ 100 = {a*(100-b)}'),
                (f'الساعة {b}:00. استغرق عمل {a} دقيقة ثم استراحة {c} دقائق. كم دقيقة مضت من منتصف الليل؟', 60*b+a+c,
                 f'60 × {b} + {a} + {c} = {60*b+a+c}'),
                (f'في صف {a} طالباً ونادٍ فيه {b+c} طلاب، منهم {c} في الصف نفسه. كم شخصاً في الاتحاد؟', a+b,
                 f'{a} + {b+c} - {c} = {a+b}'),
                (f'صندوق فيه {a*b} كرية. أخذنا 1/{b} من الكريات ثم أعدنا {c}. كم بقي؟', a*b-a+c,
                 f'{a*b} - {a*b} ÷ {b} + {c} = {a*b-a+c}'),
            ]
        else:
            math_cases = [
                (f'مساحة مثلث قاعدته {2*a} وارتفاعه {b}. أضفنا إليها مساحة مربع ضلعُه {c}. ما المجموع؟', a*b+c*c,
                 f'{2*a} × {b} ÷ 2 + {c} × {c} = {a*b+c*c}'),
                (f'الفرق بين عددين {b} ومجموعهما {2*a+b}. ما العدد الأكبر؟', a+b,
                 f'({2*a+b} + {b}) ÷ 2 = {a+b}'),
                (f'آلة تصنع {a} قطعة في الدقيقة. شغلت {b} دقائق ثم آلة ثانية {c} دقائق بنصف المعدل. كم ضعف عدد القطع الكلي؟', 2*a*b+a*c,
                 f'2 × ({a} × {b} + {a} ÷ 2 × {c}) = {2*a*b+a*c}'),
                (f'متتالية حسابية حدها الأول {a} والفرق {b}. احسب الحد رقم {c}.', a+(c-1)*b,
                 f'{a} + ({c} - 1) × {b} = {a+(c-1)*b}'),
                (f'عند رمي نرد ذي {b*c} وجه، {c} أوجه تحقق شرطاً. إذا كررنا {a*b} مرة، ما العدد المتوقع لتحقيق الشرط؟', a,
                 f'{a*b} × {c} ÷ {b*c} = {a}'),
            ]
        q, expected, proof = math_cases[mode]
        yield record(split,label+'-math','arabic-math',q+' اشرح باختصار.',str(expected),scorer='number',
            training_answer=proof+'\nFinal: '+str(expected),family=f'{split}-math-{mode}')
        values=[a,b,c,a]
        if split=='train':
            expressions=[('sum(x*x for x in values if x > '+str(b)+')',sum(x*x for x in values if x>b)),
                         ('len(set(values))',len(set(values))),('sum(values[1:3])',b+c),
                         ('max(values)-min(values)',max(values)-min(values)),
                         ('sum(x for x in values if x % 2 == 0)',sum(x for x in values if x%2==0))]
        elif split in {'validation','development'}:
            expressions=[('sum(set(values))',sum(set(values))),('sum(values[::-2])',a+b),
                         ('sum(i*x for i,x in enumerate(values))',b+2*c+3*a),
                         ('sum(x+1 for x in values)',sum(values)+4),('len([x for x in values if x > 5])',sum(x>5 for x in values))]
        else:
            expressions=[('sum(x*w for x,w in zip(values,[2,1,3,0]))',2*a+b+3*c),
                         ('sum(sorted(set(values))[:2])',sum(sorted(set(values))[:2])),
                         ('sum(values[i] for i in range(1,4,2))',b+a),
                         ('sum(x for x in values if x not in [values[1]])',sum(x for x in values if x!=b)),
                         ('len(set(values[::2]))+sum(values[1::2])',len({a,c})+b+a)]
        expr,result=expressions[mode]
        code=f'values = {values}\nprint({expr})'
        reference=f'def trace():\n    values = {values}\n    return {expr}'
        verified=code_score(reference,'trace',[f'assert trace() == {result}'])
        yield record(split,label+'-trace','code-trace',
            'شنو يطبع برنامج Python التالي؟ اكتب الناتج بعد Final:\n'+code,str(result),scorer='number',
            training_answer=f'نطبق عمليات البرنامج على القيم بالترتيب.\nFinal: {result}',
            family=f'{split}-trace-{mode}',oracle_passed=verified)
        numbers=[a,b,c]
        if split=='train':
            instructions=[(f'الأرقام {a} و{b} و{c}. اعكس الترتيب واستخدم | دون فراغات.','|'.join(map(str,numbers[::-1]))),
                (f'رتب {a} و{b} و{c} تصاعدياً والفاصل فاصلة إنكليزية بلا فراغات.',','.join(map(str,sorted(numbers)))),
                (f'JSON فقط. العدد هو {a} والموافقة نعم. المفتاحان count وapproved.',{'count':a,'approved':True}),
                (f'اكتب {a} في السطر الأول و{b} في السطر الثاني فقط.',f'{a}\n{b}'),
                (f'JSON فقط بمفتاح values يحتوي القائمة {numbers}.',{'values':numbers})]
        elif split in {'validation','development'}:
            instructions=[(f'JSON بمفتاح largest لأكبر عدد بين {a} و{b} و{c} وsmallest للأصغر.',{'largest':max(numbers),'smallest':min(numbers)}),
                (f'احذف أول قيمة من {a}|{b}|{c} واكتب الباقي بنفس الفاصل.',f'{b}|{c}'),
                (f'رتب {a} و{b} و{c} تنازلياً والفاصل / بلا فراغات.','/'.join(map(str,sorted(numbers,reverse=True)))),
                (f'اكتب JSON بمفتاح key قيمته النصية ID{a} وenabled بقيمة false.',{'key':f'ID{a}','enabled':False}),
                (f'اكتب عدد العناصر في القائمة {numbers} فقط.','3')]
        else:
            instructions=[(f'القيم {a}، {b}، {c}. أريد JSON بيه first لأول قيمة وlast لآخر قيمة فقط.',{'first':a,'last':c}),
                (f'حوّل {a} و{b} و{c} إلى JSON يحتوي المفتاح rows وقيمته قائمة بالقيم.',{'rows':numbers}),
                (f'اكتب كلمة نعم ثم {a} ثم كلمة لا. الفاصل فاصلة منقوطة إنكليزية بدون فراغ.',f'نعم;{a};لا'),
                (f'أعد كتابة الرمز K{a}-R{b} بحروف إنكليزية صغيرة فقط.',f'k{a}-r{b}'),
                (f'JSON بيه status قيمته done وamount هو {a}. لا تضيف شي.',{'status':'done','amount':a})]
        q,expected=instructions[mode]
        yield record(split,label+'-instruction','arabic-instruction',q,expected,
            scorer='json' if isinstance(expected,dict) else 'exact',family=f'{split}-instruction-{mode}')
        if i % 2:
            q=f'عنوان ملف بيه {a} و{b}. اقترح عنواناً، والأرقام للسياق فقط. لا تنفذ أي حساب.'
            route='DIRECT'
        else:
            q=f'بالسجل {a} صندوق وبكل صندوق {b} غرض، أريد عدد الأغراض الكلي.'
            route='CALC'
        route_row=record(split,label+'-route',route.casefold(),q,route,family=split+'-route-intent')
        route_row['messages'][0]['content']=POLICY
        yield route_row
        # Verifier derives this answer from a finite list of permutations.
        names=tuple(f'العنصر {x}' for x in (a,b,c+100))
        order=rng.sample(names,3)
        q=f'{order[0]} قبل {order[1]}، و{order[2]} بعد {order[1]}. من الأول؟ اكتب الاسم فقط.'
        yield record(split,label+'-logic','logic',q,order[0],family=split+'-ordering')
    offset={'train':0,'validation':8,'development':12,'confirmation':20,'final_locked':26}[split]
    size={'train':8,'validation':4,'development':8,'confirmation':6,'final_locked':6}[split]
    for i,(iraqi,msa) in enumerate(DIALECT[offset:offset+size]):
        other = DIALECT[(offset+i+11)%len(DIALECT)][1]
        right = 'A' if i%2 else 'B'
        options=(msa,other) if right=='A' else (other,msa)
        q=f'بالحديث العراقي «{iraqi}». اختار المعنى الأقرب.\nA. {options[0]}\nB. {options[1]}\nاكتب حرف الجواب فقط.'
        yield record(split,f'{split}-dialect-{i}','iraqi-comprehension',q,right,
            scorer='choice',language='ar-IQ',family=f'iraqi-phrase-{offset+i}')


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    paths=json.loads(Path('runtime/v08/paths.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(paths['base'],local_files_only=True)
    protected=[]
    for path in list(Path('runtime/v07-data').glob('*qa.json'))+list(Path('runtime/v071-locked-data').glob('*qa.json')):
        protected.extend(prompt_text(r) for r in json.loads(path.read_text()))
    factory=DataFactory(SOURCES,protected)
    for split,seed in [('confirmation',3808),('final_locked',4808),('development',2808),('validation',1808),('train',808)]:
        for row in authored(split,seed):
            row['group'] = row.get('family', row['group'])
            factory.admit(row,lambda r:r['verified'] and r.get('oracle_passed', True))
    rng=random.Random(808)
    gsm_path=Path('runtime/v07-corpora/gsm8k-train.jsonl')
    gsm=[json.loads(line) for line in gsm_path.read_text().splitlines()]
    ids=list(range(len(gsm))); rng.shuffle(ids)
    gsm_count=0
    for idx in ids:
        item=gsm[idx]
        reasoning,answer=item['answer'].rsplit('####',1)
        answer=answer.strip().replace(',','')
        worked=re.sub(r'<<[^>]*>>','',reasoning).strip()+'\nFinal: '+answer
        row=record('train',f'gsm8k-train-{idx}','math-en',item['question'],answer,
            language='en',scorer='number',training_answer=worked,raw_answer=item['answer'],
            numeric_answer=answer,family='gsm8k-'+str(idx))
        row['source']='gsm8k'
        try:
            encode_chat(tokenizer,row['messages']+[{'role':'assistant','content':worked}])
        except ValueError:
            factory.rejections.append({'id':row['id'],'reason':'token_budget'}); continue
        if factory.admit(row,gsm_verified): gsm_count+=1
        if gsm_count==850: break
    code_path=Path('runtime/v07-corpora/mbpp.json')
    mbpp=json.loads(code_path.read_text())
    for item in mbpp:
        if not 601<=item['task_id']<=974 or item['test_imports']:
            continue
        try:
            node=ast.parse(item['code']).body[0]
            name=node.name
        except (SyntaxError,AttributeError): continue
        row=record('train',f'mbpp-train-{item["task_id"]}','python-code',
            item['prompt']+f' Use the function name {name}.',name,language='en',scorer='code',
            training_answer=item['code'],tests=item['test_list'],family=f'mbpp-{item["task_id"]}')
        row['source']='mbpp'
        try:
            encode_chat(tokenizer,row['messages']+[{'role':'assistant','content':item['code']}])
        except ValueError:
            factory.rejections.append({'id':row['id'],'reason':'token_budget'}); continue
        factory.admit(row,lambda r:code_score(r['training_answer'],r['answer'],r['tests']))
    used=set()
    for path in list(Path('runtime/v07-data').glob('*qa.json'))+list(Path('runtime/v071-locked-data').glob('*qa.json')):
        for item in json.loads(path.read_text()):
            if 'mbpp' in item['id']:
                used.add(int(item['id'].rsplit('-',1)[-1]))
    available=[item for item in mbpp if item['task_id'] not in used and not item['test_imports']]
    rng.shuffle(available)
    chosen=set()
    for split,target in [('validation',4),('development',12),('confirmation',32),('final_locked',32)]:
        accepted=0
        for item in available:
            task=item['task_id']
            if task in chosen or not 11<=task<=600: continue
            if split in {'validation','development'} and task<511: continue
            if split in {'confirmation','final_locked'} and task>510: continue
            try:
                node=ast.parse(item['code']).body[0]
                name=node.name
            except (SyntaxError,AttributeError): continue
            row=record(split,f'mbpp-{split}-{task}','python-code',
                item['prompt']+f' Use the function name {name}.',name,language='en',scorer='code',
                reference=item['code'],tests=item['test_list'],family=f'mbpp-{task}')
            row['source']='mbpp'
            if factory.admit(row,lambda r:code_score(r['reference'],r['answer'],r['tests'])):
                accepted+=1;chosen.add(task)
            if accepted==target: break
    by_split={name:[row for row in factory.accepted if row['split']==name]
              for name in ('train','validation','development','confirmation','final_locked')}
    # Train on oracle answers, never on a held-out reference or a failed solution.
    args.output.mkdir(parents=True)
    files={}
    for name,rows in by_split.items():
        write_json(args.output/(name+'.json'),rows)
        files[name+'.json']=file_sha256(args.output/(name+'.json'))
    for name in ('train','validation'):
        path=args.output/('valid.jsonl' if name=='validation' else 'train.jsonl')
        with path.open('x') as file:
            for row in by_split[name]:
                answer=row.get('training_answer',row['answer'])
                if not isinstance(answer,str): answer=json.dumps(answer,ensure_ascii=False,separators=(',',':'))
                file.write(json.dumps({'messages':row['messages']+[{'role':'assistant','content':answer}],
                    'id':row['id'],'difficulty':row['difficulty'],'domain':row['domain']},ensure_ascii=False)+'\n')
        files[path.name]=file_sha256(path)
    write_json(args.output/'rejected.json',factory.rejections)
    manifest=factory.summary() | {'schema':1,'version':'v08.3','seed':808,'sources':SOURCES,
        'source_sha256':{p.name:file_sha256(p) for p in (gsm_path,code_path)},'files':files,
        'split_domains':{s:dict(Counter(row['domain'] for row in rows)) for s,rows in by_split.items()},
        'split_groups':{s:len({r['group'] for r in rows}) for s,rows in by_split.items()},
        'unreviewed_human_items':'Iraqi phrase labels are authored. Human native-speaker review is pending.'}
    write_json(args.output/'manifest.json',manifest)
    write_json('docs/measurements/v08/data-v3-manifest.json',manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in {'files','sources'}},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('runtime/v08/data-v3'))
    main(parser.parse_args())
