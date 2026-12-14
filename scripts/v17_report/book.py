import json,csv,statistics as st,math,subprocess,itertools,collections
from pathlib import Path
from statistics import mean
P=Path('runtime/v17');D=P/'HANDOVER';R=P/'render'
def read(p):return json.loads(p.read_text())
def select(k):return [v for n,v in rs.items() if n.startswith(k+'-')]
def avg(k,fun):return mean(map(fun,select(k)))
def fmt(x):return f'{x:.2f}'
def score(k,a,sub='scores'):
    return avg(k,lambda r:100*r[sub][a].get('hits',r[sub][a].get('exact'))/r[sub][a]['n'])
def table(head,rows):
    return '\n\n|'+'|'.join(head.split())+'|\n|'+'|'.join(['---']*len(head.split()))+'|\n'+'\n'.join('|'+'|'.join(map(str,row))+'|' for row in rows)+'\n\n'
def fig(title,vals,cap=100):
    return '\n\n<figure dir="ltr"><figcaption>'+title+'</figcaption>'+''.join(f'<div class="bar"><b>{k}</b><span><i style="width:{100*v/cap:.2f}%"></i></span><strong>{v:.2f}</strong></div>' for k,v in vals)+'</figure>\n\n'
def md(name,s):(D/name).write_text(s.strip()+'\n')
def links(ids):return ' · '.join(f'[{i}](https://arxiv.org/abs/{i})' for i in ids.split())
pages={'AR':[],'EN':[]}
def pair(ar,en,t='',a='',e=''):
    for lang,s,tail in [('AR',ar,a),('EN',en,e)]:
        pages[lang].append('## '+s.strip()+'\n\n'+t+'\n\n'+tail.strip())
import hashlib,sys,platform,importlib.metadata as im
from statistics import median
import numpy as np
G=2**30
def js(n,data):(D/n).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(f):
    with Path(f).open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def lines(p):return [json.loads(x)for x in p.read_text().splitlines()]
def git(*a):return subprocess.check_output(['git',*a],text=True).strip()
def export(n,rows):
    with (D/n).open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sub(name):
    return [v for n,v in sorted(rs.items()) if n.startswith(name+'-')]
def items(k,field='rows',**kw):
    return [r for d in sub(k)for r in d[field]if all(r[a]==b for a,b in kw.items())]
def hits(rows,k='hits'):return sum(r[k] for r in rows)
def med(rows,k,scale=1):return fmt(scale*median(r[k] for r in rows))
def perc(x,n):return fmt(100*x/n)
def ratio(a,b):return str(a)+'/'+str(b)
def meanv(rows,k):return fmt(mean(r[k] for r in rows))

head=git('rev-parse','HEAD')
branch=git('branch','--show-current');parent=git('rev-parse','safety/pre-v17-20261214')
assert parent=='6ceb96ca88060f6d91748fdc086a9afb1bf0f19b'
V=P.parent/'v16'
old=V/'lm-prime-176-3-bpe-1601/2560.pt'
assert sha(old)=='f77dfec5dec8b627a3dbe5056a837be274be69a07657c66ce950f311153cc169'
assert sha(V/'corpus/tok.json')=='7e74d295622a591b5dff2b53200083d4ecfbd587e0ec2d77f367d68d9bde5870'
rs={f.parent.name:read(f) for f in sorted(P.glob('*/result.json'))}
pilot=read(P/'pilot.json')
seeds=[1701,1709,1721]
jobs=[lines(f) for f in sorted(P.glob('job-*.jsonl'),key=lambda f:f.stat().st_mtime)]
assert all('rc'in j[-1]for j in jobs)
samples=list(itertools.chain.from_iterable(jobs))
files=[f for f in P.rglob('*') if f.is_file() and f.relative_to(P).parts[0] not in ('render','HANDOVER') and f.suffix!='.zip'and f.name not in ('bundle.sha256','ascension-web.log','.DS_Store')]
files+=[old,V/'corpus/tok.json',V/'lm-prime-176-3-bpe-1601/1024.pt',V/'candidate.json']
files.extend(Path(f)for f in git('diff','--name-only',parent,'HEAD').splitlines() if Path(f).is_file())
digests={str(f):sha(f)for f in sorted(files)}
d=read(P/'corpus/manifest.json');extra=read(P/'extension/corpus/manifest.json');ext=read(P/'extension/corpus/account.json')
for f in d['sources']+extra['sources']:assert digests[f['file']]==f['sha256']
included={r['hash'] for r in read(P/'extension/corpus/distinct.json')}
for r in extra['articles']:r['included_in_extension']=r['hash'] in included
js('RX-DATA-AND-LICENSE-MANIFEST.json',dict(stage_A=d,stage_B=extra,extension=ext,pilot=sha(P/'pilot.json'),redistribution='Uncleared for data and weights. Local study only. No personal chat data.',links=['https://huggingface.co/datasets/wikimedia/wikipedia','https://creativecommons.org/licenses/by-sa/3.0/']))
curves=[]
for f in sorted(P.glob('*/curve.jsonl')):
    trace=lines(f)
    history=lines(f.parent/'train.jsonl')
    assert len(history)==trace[-1]['step']
    for x in trace:
        i=x['step'];w=f.parent/(str(i)+'.pt')
        assert digests[str(w)]==x.get('sha',digests[str(w)])
        y=history[i-1]if i else {}
        curves.append(dict(run=f.parent.name,step=i,targets=x['targets'],review=x.get('old_targets',0),parameters=x.get('params',1092966),last_nll=y.get('nll'),lr=y.get('lr'),gradient_norm=y.get('grad'),dev_nll=x['dev']['nll'],dev_bpb=x['dev']['bpb'],ar=x['dev']['ar'],en=x['dev']['en'],seconds=x.get('train_s',x.get('wall')),clock='loop' if 'train_s'in x else 'stage',peak_bytes=x['peak'],path=str(w),sha256=digests[str(w)]))
export('RX-INDEPENDENT-TRAINING-CURVES.csv',curves)
def train(k):return [v for v in curves if v['run']==k]
last={r['run']:r for r in curves}
docs=rs['documents'];bydoc={r['name']:r for r in docs['rows']}
a,b=bydoc['early']['bpb'],bydoc['B']['bpb']
def interval(v):return f"[{v[0]:.3f}, {v[1]:.3f}]"
def f3(x):return f'{x:.3f}'
obs=rs['measure']['rows'][:3]+[rs['tier2-1701']['metrics']]
def name(x):return x['tag']if 'tag'in x else 'B'
assert all(sum(r['keep'])==r['direct']+r['number']+r['near'] for r in obs)
assert sha(P/'tier2-1701/2048.pt')=='97ae42240dee1f2d0cd217ebc7e606e33417830716849ec850f2a4ff7f863281'
pair('ما الذي تعلّمه النموذج المستقل؟','What did the independent model learn?',
'RX GENESIS ASCENSION   /   1.7   /   14 DEC 2026\n'+fig('Held articles · bits per UTF-8 byte ↓',[(k,bydoc[k]['bpb'])for k in ('original','early','A','B')],4),
f"""### قرار التشغيل
يحتاج المرشّح B إلى بتات أقل للتنبؤ بنص المقالات الجديدة. انخفض المتوسط الموزون بحجم الوثيقة بمقدار {perc(a-b,a)}% عن ضابط الخطوة 1024. لكن المحادثة تدهورت. فقد المرشح الإجابات المحمية الـ116 كلّها، وأصاب {obs[-1]['overall']} من 384 سؤالاً في الاستطلاع.
### ما يمكنك تجربته
يستخدم الوضع المستقل PRIME عند الخطوة 2560. يتيح المختبر إكمال نص واحد بالمرشّح B عند الموافقة. توفر المراجع إجابات عامة في وضعين منفصلين. كل أوزان هذه الدورة بحثية. لا توجد ترقية أو نتيجة مسابقة.""",
f"""### Serving decision
Candidate B required {perc(a-b,a)}% fewer bits per byte than step 1024 on held articles. The same weights lost every one of 116 previously correct protected replies and scored {obs[-1]['overall']}/384 in the exploratory pilot.
### Available paths
Independent serves the pinned PRIME step 2560. Research Lab offers single-use, consented completion with B. Two other modes can call a labeled local foundation. All new weights remain experimental. No promotion or competition result.""")
pair('حدود المقارنة ونقطة الرجوع','Scope and rollback',
table('Route Checkpoint Parameters Use',[['PRIME','1024','1,092,966','prose control'],['PRIME','2560','1,092,966','chat control'],['A','2560 + 512','1,092,966','continuation'],['B','A + 2048','1,092,966','isolated'],['Qwen3','4B · 4-bit','4,022,468,096','reference'],['Qwen3.5','9B · 4-bit','8,953,801,728','offline comparison']]),
"""أعدنا القياس على وثائق هذه الدورة. استُخدم في الإصدار السابق ثمانية مقالات فقط، فلا نقارن أرقامه مباشرة بقيم الجدول الجديد. تظل نتائج 28 و24 و26 من 30 للمحادثة القريبة في العربية والعراقية والإنجليزية مرجعاً تاريخياً.
### البنية
يعالج PRIME سياقاً من 128 رمزاً بعرض 176 وأربعة رؤوس وثلاث كتل مشتركة بمرورين. يتشارك تضمين المفردات مع مخرج التوليد. يتضمن المرمز 768 مفردة ويضيف النموذج رمزي البداية والنهاية. الأوزان الأصلية مستقلة تماماً عن Qwen.
### الحماية
حُفظ فرع v1.6 ووسم الرجوع. تسجيل التغييرات محلي، ووسم الإصدار العام الغائب محلياً لم يُنشأ.""",
"""The previous eight articles define a different comparison. All new document deltas use fresh evaluations. Prior near-domain scores were 28, 24 and 26 out of 30 in standard Arabic, Iraqi and English respectively.
### Generator
PRIME has a 128-token context, width 176, four heads and three shared blocks visited twice. Embeddings tie to readout. Its 768 BPE symbols plus two boundaries were learned independently of Qwen.
### Preservation
The v1.6 branch and rollback point remain intact. Code commits are local. The locally absent public release tag was left untouched.""")
manifest=table('Slice Docs/rows BPE768 BPE2048 BPE4096',[[k,d['data']['768'][k][0],*[d['data'][str(v)][k][2]for v in (768,2048,4096)]]for k in d['data']['768']])
source='[Wikimedia 20231101](https://huggingface.co/datasets/wikimedia/wikipedia) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)'
pair('ما قرأه النموذج','What the model saw',manifest+source,
"""تضم المرحلة الأولى 438 وثيقة تدريب و38 للتطوير و52 للاختبار. أضافت الثانية 742 وثيقة تدريب عربية وإنجليزية بعد التنقية. بلغ حجم المرور الأول 2,059,108 رموز نصية بالمرمز الأصلي قبل إدخال الحدود واقتطاع النوافذ. هذا حجم المادة المتاحة. يختلف ترتيب التعرض الفعلي بين الأذرع.
يعرض سجل الترخيص روابط المقالات وتاريخ مساهمي ويكيبيديا عبر كل صفحة. تشير البطاقة إلى ترخيص المشاع الإبداعي وGFDL. تحتاج إعادة توزيع النصوص أو الأوزان إلى مراجعة مستقلة.""",
"""Stage A holds 438 training, 38 development and 52 evaluation documents. Stage B adds 742 training documents. One pass over available filtered natural text has 2,059,108 original BPE tokens before boundaries and truncation. Exposure varies by arm.
The manifest records source pages for contributor histories. The dataset card identifies CC BY-SA and GFDL. Distribution of text or learned weights requires separate review.""")
qa=read(P/'corpus/teach.json')
freq=collections.Counter(r['a'] for r in qa)
ov=np.array(d['overlap']).sum(0).tolist()
pair('تنوّع التعليمات والتسرّب','Instruction diversity and leakage',
table('Family Rows Answer-types',[[k,v,len({r['a'] for r in qa if r['family']==k})]for k,v in d['families'].items()]),
f"""أُنشئت 5264 تعليمة محلية لها {len(freq)} جواباً مختلفاً فقط. يشكل الجواب الأكثر شيوعاً {perc(freq.most_common()[0][1],len(qa))}% من الأمثلة. العراقية مصطنعة ولم يحكّمها متحدثون مستقلون.
أُسندت العناوين إلى الأقسام قبل تدريب المرمزين الجديدين. تشارك التدريب مع الاختبار في {ov[0]} من {ov[1]} متتالية من ثماني كلمات، وتطابق {ov[2]} عنواناً. حُجبت وثائق التوسعة المشتركة في 12 كلمة متتالية مع المواد السابقة أو المحجوبة. لم يُستبعد التشابه الدلالي أو التعرض السابق لدى المراجع.""",
f"""There are only {len(freq)} distinct answers across 5,264 authored instructions. The most frequent accounts for {perc(freq.most_common()[0][1],len(qa))}%. Synthetic Iraqi text lacks independent native review.
Title hashing preceded new BPE fits. {ov[0]} of {ov[1]} held eight-word spans overlapped training, with {ov[2]} matching titles. A 12-word exclusion filter guarded expansion against prior and reserved text. Semantic overlap and earlier reference-model exposure remain possible.""")

t1=table('Start Schedule Steps Dev-BPB Held-BPB Loop-s',[[r['run'].split('-')[1],r['run'].split('-')[2],r['step'],f3(r['dev_bpb']),f3(next(x['held']['bpb']for x in rs['measure']['rows']if x['tag']==r['run'])),fmt(r['seconds'])] for r in last.values()if r['run'].endswith('-1701')and r['run'].startswith(('lm-1024-','lm-2560-','lm-3520-'))])
pair('اختيار نقطة المتابعة','Selecting a continuation',t1,
"""بدأت الأذرع عند 65,536 هدفاً ثم 262,144. امتدت الأذرع المختارة إلى 1,048,576. يعرض الجدول آخر قياس لكل ذراع عند البذرة 1701. قارن الخطوات المتساوية أولاً. استخدمنا 16 نافذة من 128 هدفاً وAdamW بقيم 0.9 و0.98 واضمحلال 0.02 وقصّ 1.
يرتفع معدل المتابعة حتى 0.0006 خلال 12 خطوة ثم يتناقص بعد الخطوة 128 بأسّ 0.65. الضابط الثابت 0.00018. يحجز ذراع المراجعة ربع الدفعة لنصوص أقدم. النافذة المفصولة لا تعبر وثيقتين، أما الرصّ فيضع حدوداً رمزية ويسمح بعبور الانتباه.
### قرار A
حُدّد A بأدنى BPB تطوير ضمن متابعات 1.09 مليون. هذه المقاييس تستخدم نوافذ كاملة وتستبعد أواخر الوثائق القصيرة، ويعالج التدقيق التالي هذا القيد.""",
"""Arms began at 65,536 targets then 262,144. Selected arms reached 1,048,576. Compare equal steps first. Each step uses 16 windows of 128 targets. AdamW uses betas .9/.98, decay .02 and norm clipping at 1.
Continuation ramps to .0006 in 12 steps, decaying after step 128 with exponent .65. Flat uses .00018. Review replaces a quarter of each batch by prior material. Packed permits cross-document attention across boundary tokens. Reset uses single-document windows.
### Selection
Minimum development BPB across 1.09M continuations selected A. These historical window metrics omit document tails. A second audit addresses that limitation.""")
p2=table('Steps Targets Dev-BPB AR EN Stage-s',[[v['step'],v['targets'],f3(v['dev_bpb']),f3(v['ar']),f3(v['en']),fmt(v['seconds'])]for v in train('tier2-1701')])
pair('توسعة القراءة وحساب التكرار','Expansion and repeated exposure',p2,
f"""بدأ B من A بمُحسّن جديد ومعدل 0.00018 على وثائق إضافية مرصوصة. أفضل خطوة تطوير 2048. عالج B وحده 4,194,304 أهداف، أي نحو {fmt(4194304/rs['tier2-1701']['tokens_once'])} مرور على التسلسل المتاح. أضاف المساران معاً 5,242,880 هدفاً للوزن الأب. هذا عدد مرات التنبؤ، وقد يرى النموذج النص أكثر من مرة.
اختبرنا ترتيبين إضافيين حتى 512 خطوة. تنطلق البذور الثلاث من A نفسه. لا تمثل تكراراً مستقلاً لسلسلة التدريب بأكملها. التوسع الأكبر يحتاج تنوعاً أوسع واحتفاظاً أفضل بالمحادثة.""",
f"""B starts from A with a fresh optimizer, flat .00018 and packed new documents. Minimum development BPB occurred at 2048. Its 4,194,304 targets equal roughly {fmt(4194304/rs['tier2-1701']['tokens_once'])} stream passes. A and B add 5,242,880 prediction events to the parent. Documents can repeat.
Two more order seeds ran to 512 steps. They share parent A. Full independent replication and broader domain balance remain prerequisites for larger runs.""")
matched=table('Model BPB 95%-interval Δ-vs-1024',[[k,f3(v['bpb']),interval(v['interval']),interval(v['delta_early']) if v['delta_early']else '—']for k,v in bydoc.items() if not k.startswith('lm-')])
pair('تدقيق جميع بايتات الوثائق','Auditing identical complete documents',matched,
f"""شمل التدقيق {docs['n']} وثيقة و{sum(docs['sizes']):,} بايتاً. جمعنا خسارة كل رمز بما فيه النهاية مرة واحدة، وتجاهلنا الحشو. قسّمنا الناتج على عدد بايتات UTF-8 وعلى اللوغاريتم الطبيعي للعدد 2. لا نعتمد طول فك ترميز أجزاء الكلمات.
أعدنا سحب الوثائق مزدوجاً 10,000 مرة. فاصل فرق B عن A يساوي {interval(bydoc['B']['delta_A'])} بت لكل بايت. تعرض صفوف tier2 نتيجة الخطوة 512. تقدّر الفواصل تقلب الوثائق فقط. مصدر المقالات واحد، وقد فُحصت هذه المجموعة أكثر من مرة، فتظل النتائج استكشافية.""",
f"""All {docs['n']} documents and {sum(docs['sizes']):,} bytes contribute. Each target including EOS is charged once. Padding is ignored. Summed negative log likelihood is divided by ln 2 and the original UTF-8 byte total.
10,000 paired document draws give a B minus A interval of {interval(bydoc['B']['delta_A'])} bits per byte. Tier2 rows use 512 steps. The intervals measure document variation only. A common source and repeated inspections limit inference. This is exploratory.""")
archs=['fresh','shared','plain','twin','gru','b2','b4','wide']
t=table('Model Params Passes Seconds Dev-BPB',[[k,x['parameters'],2 if k in ('fresh','wide','b2','b4')else 1,fmt(x['seconds']),f3(x['dev_bpb'])] for k in archs for x in [last[f'lm-{k}-init-1701']]])
pair('تثبيت عدد أهداف التدريب','Equal training targets',t,
"""دُرّبت التهيئات الجديدة على 262,144 هدفاً لكل ذراع. يستخدم shared كتلاً مشتركة بمرور واحد وfresh مرورين. الضابطان plain وtwin محولان تقليديان من ثلاث وست كتل. يختبر GRU تكراراً تسلسلياً. غُيّر العرض مع المرمز للحفاظ على حجم مقارب، وأُعيدت تهيئة التضمين والمخرج.
### حدود الاستنتاج
يعالج المرمز الأكبر بايتات أكثر عند ثبات عدد الأهداف. يتغير العرض أيضاً. لم نثبت سبباً منفرداً للتفاوت. لم تبرّر إشارات 5.84 مليون توسيع النموذج إلى عشرات الملايين ضمن هذه الدورة.""",
"""Fresh initializations each receive 262,144 targets. Shared visits the same gated blocks once, fresh twice. Plain and twin are three- and six-block standard transformer controls. GRU tests a sequential recurrent path. The two larger tokenizers use new tied embeddings and narrower hidden layers.
### Limits
Larger vocabularies expose more bytes per target, with width also varying. Attribution to tokenization alone remains unresolved. The 5.84M arm supplied insufficient evidence for a tens-of-millions run.""")
tp=table('Seed Arm Exact-BPB Seconds Wall-steps Wall-s Wall-held',[[s,k,f3(bydoc[f'lm-{k}-init-{s}']['bpb']),fmt(last[f'lm-{k}-init-{s}']['seconds']),w['steps']if w else '—',fmt(w['seconds'])if w else '—',f3(w['held']['bpb'])if w else '—'] for s in seeds for k in ['fresh','shared','b4'] for w in [next((r for r in rs[f'wall-{s}']['rows']if r['kind']==k),None)]])
pair('التكرار عند تساوي الزمن','Recurrence at matched wall time',tp,
"""العمود الثالث تدقيق الوثائق الكاملة بعد 128 تحديثاً. غُيّر شرط الإيقاف في الأعمدة الثلاثة الأخيرة إلى زمن حلقة fresh الأصلي لكل بذرة مع السماح بإنهاء آخر خطوة. قياس النهاية هناك بالنوافذ الكاملة. لا تجمع المقياسين.
### ما يتغيّر مع التكرار
تكلفة المرور الثاني حقيقية حتى عندما لا يزيد عدد المعاملات. تمثل المقارنة أثره في مرحلة مبكرة على جهاز واحد. بقي التفوق المتأخر وحفظ الحوار وتأثير ترتيب تشغيل الأذرع أسئلة مفتوحة.""",
"""Column three uses the full-document measure after 128 updates. The last three columns stop at the original fresh training-loop duration for each seed, allowing the last step to finish. That endpoint uses the earlier full-window estimator. Keep the two denominators separate.
### Recurrent cost
A second visit costs compute even with identical parameter count. This comparison describes early training on one host. Longer runs, dialogue retention and order effects remain open.""")
t=table('Arm Near/90 Num/224 Direct/30 Lost Pilot/384 Invalid',[[name(x),x['near'],x['number'],x['direct'],x['lost'],x['overall'],x['invalid']]for x in obs])
pair('فقدان مهارات المحادثة','Dialogue regression',t,
"""يضم السجل المحمي 344 حالة. أصاب الأب 116 منها فقط. نحسب فقدان النجاح لكل حالة منفردة حتى إن ظهرت نجاحات أخرى. التحيات الثلاثون أمثلة قديمة من التدريب، وتصلح لفحص الاحتفاظ فقط.
تُظهر خانة Invalid وجود محرف استبدال في الناتج المفكوك، وقد يصادف حدّ التوقف منتصف محرف متعدد البايتات. يستخدم الاختبار الخام سقف 32 رمزاً ويزيل العرض المحلي النهايات غير الصالحة ويوقف التكرار. لم يُحوّل تحسّن النمذجة النصية إلى ادعاء بتحسّن الفهم.""",
"""The parent originally passed 116 of 344 protected items. Each lost success counts even when other items improve. Thirty old greeting prompts come from training and serve retention only.
Invalid counts decoded outputs containing a replacement character. Truncation at 32 tokens can split a multibyte character. The live display suppresses invalid tails and stops loops. The measured improvement concerns prediction of text. Understanding remains unproven.""")
t=table('Mode New/144 Lost Direct-lost Extra Loop-s',[[r['settings']['mode'],r['score'],len(r['lost']),r['old_direct_lost'],r['aux'],fmt(r['train_s'])] for r in sub('shield')if r['seed']==1701])
pair('حماية المعرفة عند تغيير الأوزان','Protecting prior knowledge',t,
"""البذرة 1701. نقطة البداية 1 من 144. قناع الإجابة يشمل النهاية ويستبعد السؤال والحشو، مع قطع آخر دفعة عند 6144 هدف إجابة. يقيس Extra أهداف السؤال أو المراجعة أو النص الإضافي. زمن الحلقة لا يتضمن حساب أهمية EWC الأولي. الذراع الطويل يغيّر عائلة المهام نفسها.
### القرار
نرفض كل تحديث خسر مثالاً محمياً. عينة الـ144 مأخوذة من عائلات التدريب بعد فصل الأسئلة بالبصمة، لذا تفحص الانتقال القريب. الحركة في هذا الجدول لا تثبت تقدماً عاماً.""",
"""Seed 1701 begins at 1/144. Answer targets include EOS, excluding question and padding. The final batch stops at 6,144 supervised targets. Extra counts prompt, replay or prose tokens. Loop time excludes initial EWC estimation. Long changes task family.
### Decision
Any lost protected success vetoes promotion. The 144 examples are prompt-hash splits of shared training families. They probe near transfer. Gains here cannot establish general reasoning.""")
pair('مدى تكرار الحماية','Retention across seeds',table('Seed Mode Hits Lost DIRECT Trainable Steps',[[v['seed'],v['settings']['mode'],v['score'],len(v['lost']),v['old_direct_lost'],v['trainable'],v['steps']] for v in sub('shield')if v['settings']['mode'] in ('alone','replay','functional')]),
"""أُعيدت مقارنة التدريب المنفرد والمراجعة ومطابقة توزيع الأب. الخسارة الوظيفية تستخدم KL على مفردات متطابقة داخل PRIME فقط. يستخدم OGD إسقاطاً على تدرج دفعة مراجعة حالية. يستخدم EWC تقديراً قطرياً من 12 دفعة. التقييد عقوبة ناعمة. هذه تقريبات تجريبية.
يسجل ملف النتائج أعلام النجاح القديمة والجديدة والفهارس المفقودة والتكلفة. لا تتساوى الأزمنة بإجبار عدد الأهداف على التساوي. ما زالت مقارنة الحماية عند ميزانية زمنية ثابتة مطلوبة.""",
"""Repeat arms compare isolated training, replay and matching the parent's distribution. Functional KL is confined to identical PRIME vocabularies. OGD projects against a current replay gradient. EWC approximates a diagonal from 12 batches. Constrained uses a soft penalty.
Each raw result contains old and new flags, lost indices and costs. Equal answer targets leave wall budgets unequal. A fixed-time retention study remains open.""")

t=table('Seed Skill Base New Zero Shift Stable',[[r['seed'],r['goal'],r['before'],r['after'],r['zero'],r['shuffle'],r['stable']]for r in sub('adapt')])
cy=rs['cycle']
pair('التعلّم داخل محوّل معزول','Learning in an isolated adapter',t,
f"""لكل ذراع 300 عدد تدريب و180 عدداً مختلفاً للاختبار. يتلقى المحوّل الحالة الأخيرة من PRIME وتضمين آخر محرف صراحة. يتعلم 25,568 معاملاً في 200 تحديث بواقع 48 مثالاً ومعدل 0.012 ثم يصدر رمزاً واحداً عبر جدول المفردات الأصلي. التصفير يحجب المحرف وحده والإزاحة تبدّل الصف بكامله. الإزاحة الدورية مع أعداد مرتّبة ليست خلطاً عشوائياً.
تعادل الهدفان بستين خطأ لكل منهما. اختارت الدورة الآلية {cy['choice']} من هدفين بعد فحص 60 مثالاً لكل هدف. أعادت تحميل المرشح وفحصت {sum(cy['checks'])} من {len(cy['checks'])} أعداد بنجاح. ثبات السجل يعني أن مسار الأب بقي مجمداً. لا يثبت أن المحوّل يصلح لكل المحادثات.""",
f"""Each arm sees 300 numbers, then 180 distinct test numbers. It receives PRIME's last state and an explicit last-character embedding. It trains 25,568 parameters for 200 updates of 48 at .012 and emits one tied-vocabulary token. Zero removes the character. Shift rotates the whole ordered feature row. A cyclic shift is a structured intervention.
Both goals tied at 60 errors. The cycle selected {cy['choice']} from two goals after 60 diagnostics each. Reload checks passed {sum(cy['checks'])}/{len(cy['checks'])}. The frozen parent retains its behavior by isolation. General use remains untested.""")
def bridge(arm,shift,k='hits',action='keep'):
    return hits(items('bridge',arm=arm,shift=shift,intervention=action),k)
br=table('Arm Pairs Reverse Four Long Fraction*',[[k,*[bridge(k,v)for v in ['pairs','invert','compound','long']],bridge(k,'fraction','scalar')if k not in ['bare','direct']else '—']for k in ['bare','direct','fixed','learned','joint','outcome']])
pair('من الأدوار إلى رمز الإجابة','From roles to one answer token',br,
f"""المقام 720 لكل عمود، ثلاث بذور × 240. العمود الأخير يقيس قرب الحالة العددية ضمن 0.25 فقط. الإجابة العادية اختيار رمز واحد عبر تضمينات PRIME المجمّدة. يُعطى موضع العدد وقيمته وكلمتاه السابقتان. يفصل التدريب الأزواج وفق باقي مجموع أول عددين عند القسمة على خمسة.
### عزل أثر الحالة
يستخدم fixed حلاً صريحاً ويقيس قدرة التعبير. يتدرب joint بخسارة الرمز وخطأ القيمة معاً. انخفضت نتيجته للأزواج من {bridge('joint','pairs')} إلى {bridge('joint','pairs',action='zero')} بالتصفير و{bridge('joint','pairs',action='shuffle')} بالإزاحة. يمثل bare قراءة مدرّبة من الحالة اللغوية وحدها، ويستقبل direct القيم الخام.""",
f"""Each column pools 240 cases × three seeds. Fraction measures scalar error below .25 only. Integer answers are one tied-vocabulary token. Numeric parsing and the two preceding words are supplied. Pair sets differ by the sum of the first two numbers modulo five.
### State ablation
Fixed receives an explicit solution. Joint optimizes token and value losses. Pair hits fell from {bridge('joint','pairs')} to {bridge('joint','pairs',action='zero')} after zeroing and {bridge('joint','pairs',action='shuffle')} after rotation. Bare reads frozen language state. Direct also receives literal numbers.""")
shifts=['pairs','invert','names','long','compound','fraction']
def say(shift,arm,key='hits'):return hits(items('say',shift=shift,action=arm),key)
pair('توليد جملة كاملة من الحالة','Generating an entire sentence',
table('Shift Exact/720 Zero Rotated Scalar',[[k,*[say(k,a)if k!='fraction'else '—'for a in ('keep','zero','shuffle')],say(k,'keep','scalar')]for k in shifts]),
"""تفصل التجربة بين تشابه الاسم مع المستفيد وإشارة الفعل. نجمع مساهمة الاتجاهين ونحوّل القيمة إلى توزيع على شبكة أنصاف. يُغذّى مولّد GRU بعرض 72 بالحالة وبتضمينات PRIME ويخرج جملة رمزاً بعد رمز حتى النهاية. تسبقه 150 خطوة لتعلم القيمة ضمن 900 تحديث. يظل PRIME مجمداً.
### ما يكشفه الاختبار
تتبع الجمل ثلاث صيغ محددة. تُدرّب على 1536 مثالاً لكل بذرة. عكس الكلمات أبقى المفردات مألوفة. تغيير الأسماء أسقط الدقة. تتغير عينة المقارنة عن تجربة الرمز، فلا نستنتج فرقاً سببياً من طرح الجدولين. لا نقيّم التلفّظ بالكسور.""",
"""A symmetric sum combines name affinity with a learned sign for the opposite word. A soft half-unit grid feeds a width-72 GRU with frozen PRIME embeddings. It generates through EOS. The first 150 of 900 updates train scalar behavior alone.
### Boundary
Three sentence formats cover 1,536 training items per seed. Reversal preserves familiar vocabulary. New names collapse performance. The preceding one-token study uses other samples. Subtracting its scores cannot identify a causal effect. Fractional verbalization remains open.""")
stresses=['old','novel','similar','renamed-op']
stress=table('Scene Soft Sharp Exact-match Permuted',[[k,*[hits(items('stress',shift=k,arm=a))for a in ('soft','sharp','exact','permuted')]]for k in stresses])
pair('اختبار الأسماء والأفعال الجديدة','New names and unseen verbs',stress,
"""بعد اكتشاف فشل الأسماء جمّدنا كل الأوزان. ولّدنا 360 مسألة أخرى من أربعة أحداث لكل بذرة، وعكسنا ترتيب الكلمات باحتمال النصف. المقام 1080 في كل خلية. استبدلنا بوابة تشابه الاسم بتشابه أشد أو بمطابقة نصية معلنة. الإزاحة تغيّر قناع المطابقة بين الأمثلة.
التجربة اللاحقة استكشافية. المقارنة الأدق داخل الصف. المطابقة الحرفية تحمل معرفة يدوية بالهوية وتفترض تكرار الاسم نفسه. تحتاج الضمائر والمرادفات والمبالغ الكسرية اختبارات إضافية قبل أي دمج.""",
"""After the name failure all weights stayed fixed. A fresh 360 four-event samples per seed randomly reverse word order. Cells pool 1,080 trials. We substitute a sharper similarity or explicit string equality. Permuted shifts that match mask.
This follow-up is exploratory. Compare within rows. A lexical identity prior assumes repeated names. Pronouns, synonyms and fractional language require further tests before integration.""")
def col(arm,w,k='keep'):return hits(items('column',arm=arm,width=w,action=k))
pair('تجربة جمع الأعداد الطويلة','Long addition with a learned carry',
table('Digits Label Trace Trace-zero Trace-shift Misalign Scramble',[[w,col('label',w),col('trace',w),col('trace',w,'zero'),col('trace',w,'swap'),col('trace',w,'misalign'),col('scramble',w)]for w in [4,8,16,32]]),
"""لكل خلية 1536 عملية. تدرّبت خلية مشتركة من 96 وحدة على 3000 زوج بثلاث خانات و720 تحديثاً. نزوّدها بتضمين الرقمين من جدول PRIME وبالحالة السابقة، ونطلب رقماً وحالة حمل. يقيس Label أرقام الناتج والحمل النهائي، ويضيف Trace تعليماً داخلياً للحمل بعد كل خانة.
### حدود الإنجاز
قسنا تطابق كامل الناتج بطول محدد، بما فيه الأصفار. عزل الحمل أو إزاحة الخانات يختبر الاعتماد عليهما. يعتمد النجاح على تقديم العملية والمحاذاة العشرية واتجاه المعالجة. لا يفهم هذا المكوّن مسألة لغوية من تلقاء نفسه.""",
"""Each cell pools 1,536 additions. A shared 96-unit cell sees 3,000 three-digit pairs over 720 updates. It consumes two frozen PRIME digit embeddings and recurrent state. Label supervises result digits and final carry. Trace adds internal carry supervision.
### Interpretation
Scoring requires exact padded output, including leading zeros. State removal and misalignment test dependency. The task supplies operation, decimal alignment and direction. This is an arithmetic component with structured inputs.""")
def arm32(k,level):
    return mean(r['acc'] for r in items('rls',arm=k,n=32,level=level))
pair('الذاكرة السريعة واسترجاع التحديث','Fast memory and downdates',
table('Heads Max-undo-error Fit-ms Undo-ms',[[n,'%.2e'%max(v['error']for v in a),med(a,'fit',1000),med(a,'seconds',1000)]for n in [8,16,32]for a in [items('rls',arm='undo',n=n)]])+fig('32 synthetic heads · accuracy %',[(k+str(n),100*arm32(k,n))for k,n in [('rank',2),('rank',6),('rank',32),('mask',4),('mask',12)]]),
"""أُسندت ملصقات 32 مهمة بدالة معلّم ذات رتبة ستة على 32 إحداثياً من تضمينات PRIME. ملاءمة 240 مثالاً ثم إزالة آخر 60 ومقارنة الحل بإعادة الملاءمة. هذا اختبار جبر خطي قابل للعكس. استعادة ذاكرة لغة غير خطية تبقى غير مثبتة.
تربط مقارنة الرتبة والقص الأداء ببنية مفروضة. لا يشمل عدد المعاملات فهارس القناع أو مصفوفة التغاير.""",
"""A rank-six teacher generates 32 tasks over 32 PRIME embedding coordinates. Fit 240 rows, remove the last 60 and compare against refitting. Reversibility here concerns linear algebra only. Nonlinear language memory remains unverified.
Rank and sparsity exploit an imposed structure. Counts exclude sparse indices and the inverse covariance.""")
pair('ترتيب التعلّم وتكلفة اختيار المثال','Curriculum and selection costs',
table('Order Step32 Step96 Step240 Median-ms',[[k,*[fmt(100*mean(r['curve'][i]for r in a))for i in range(3)],med(a,'seconds',1000)]for k in ['random','depend','errors','diverse']for a in [items('rls',arm=k,n=32)]]),
"""قُيّم كل ترتيب على 200 متجه محجوب عند ثلاث نقاط. رأى كل مسار الأمثلة ذاتها مرة واحدة. يختار errors أكبر عدد أخطاء حالية، ويستخدم diverse تقارب المتجهات، ويستعين depend بهامش المعلم الحقيقي، وهو امتياز لا يتاح عادةً.
### حدود المقارنة
تعتمد تكلفة الانتقاء على إعادة تقييم الأمثلة المرشحة. تسجيل دقة أعلى أو توفير أمثلة في البداية لا يضمن توفير الزمن الكلي. المقياس هنا نسبة إصابة المهام الاصطناعية.""",
"""Each order sees the same 240 examples once. Evaluation uses 200 withheld vectors at three checkpoints. Errors chooses current mistakes, diverse uses vector similarity and depend uses privileged teacher margins.
### Accounting
Selection requires rescoring candidates. Early gains or fewer examples need not save end-to-end time. Percentages describe synthetic task labels.""")

def readrate(mode,n):return items('read',mode=mode,n=n)
ex=[dict(seed=r['seed'],**v)for r in sub('read')for v in r['rows']]
export('RX-HYPERPERCEPTION-BENCHMARKS.csv',ex)
for n in [1,10,100,1000]:
    assert len(readrate('serial',n))==36
pair('القراءة والبحث عن الدليل النادر','Reading and preserving rare evidence',
table('N Method Hits/36 Build-ms Cold-ms Warm-µs',[[n,k,hits(z,'hit'),med(z,'build',1000),med(z,'first',1000),med(z,'warm',1e6)]for n in [1,10,100,1000]for k in ['serial','index','compact']for z in [readrate(k,n)]]),
"""الجمل مولّدة، وللإصدار والمصدر حقول صريحة. المطلوب إعادة جميع السجلات الأحدث المتعارضة ومواقعها. تعلّم النظام أربعة روابط لفظية من جمل متوازية. نجح على المفردات المحاذاة وفشل على المرادفات الجديدة. لم تصب المطابقة الحرفية أي حالة.
تحسب الكلفة الباردة بناء الفهرس والاستعلام الأول. الزمن الدافئ وسيط خمس إعادات. يُبقي الفهرس المضغوط كل التعادلات الأحدث. لا يُستدل من هذا على فهم ألف وثيقة حرة.""",
"""Generated sentences carry explicit revision and provenance fields. Scoring requires every conflicting latest record and its position. Four aligned word links support familiar aliases. Unseen synonyms failed. Literal lookup had zero hits.
Cold includes construction and first query. Warm uses five repeats. Compact retains ties at the highest version. Free-document comprehension at this scale remains open.""")
pair('التخطيط مع تغيّر القواعد','Planning under rule changes',
table('Policy Goals/12 Errors Steps ms',[[k,meanv(z,'goals'),meanv(z,'errors'),meanv(z,'steps'),med(z,'elapsed',1000)] for k in ['static','all','local','oracle']for z in [items('world',mode=k)]])+table('Graph Agreement/54 Work Median-µs',[[k,hits(z,'hit'),meanv(z,'work'),med(z,'seconds',1e6)]for k in ['heap','serial','vector']for z in [items('world','search',mode=k)]]),
"""في 144 حلقة ثنائية الأبعاد تتبدل خرائط الأفعال ست مرات في 256 خطوة. يعتمد local على آخر ملاحظتين لكل فعل مع استكشاف دوري. يملك oracle الخريطة الحقيقية. يقيس عدد الأهداف المتتالية أثر التعافي.
يقارن الاختبار الآخر أقصر المسافات على رسوم موجهة من 1536 عقدة وستة مخارج. الكومة مرجع مستقل بتكاليف موحّدة. هذه خوارزميات تخطيط خارج المولد.""",
"""Over 144 two-dimensional episodes, action maps change six times in 256 steps. Local tracks two recent observations per action with periodic exploration. Oracle knows the map. Sequential goal count measures recovery.
A separate shortest-path check uses directed graphs with 1,536 nodes and six outgoing edges. Heap Dijkstra supplies a unit-cost reference. Planning runs outside the generator.""")
pair('الاستيضاح واكتشاف تغيّر القانون','Inquiry and change-point discovery',
table('Probe Correct/8640 Compatible/360 Cost/episode',[[k,hits(z),hits(z,'feasible'),meanv(z,'cost')]for k in ['uniform','random','distinct','cost']for z in [items('inquiry',mode=k)]])+table('Sampling Miss/360 Samples',[[k,hits(z,'miss'),meanv(z,'questions')]for k in ['endpoint','fixed','offset']for z in [items('inquiry','period',mode=k)]]),
"""لكل حلقة خمسة استفسارات و24 نقطة مستقبلية. تضم المكتبة قوانين خطية وتربيعية بعد التغير، وتتضمن الحقيقة قوانين تكعيبية ودورية ومحدودة خارجها. تقيس خانة التوافق مطابقة المشاهدات فقط. قد يطابق نموذج خاطئ كل الاستفسارات ويفشل مستقبلاً.
### تزامن العينة
تُفوّت مراقبة النهاية تغيرات الدورات إذا وقع القياس عند الصفر. تقلل إزاحة طور أخذ العينات هذا الخطر في هذه المحاكاة. لم نكتشف قانوناً عاماً.""",
"""Each episode uses five queries and 24 future points. The candidate library contains linear and quadratic change extensions. Targets include cubic, periodic and saturating alternatives. Compatibility means exact observations only. False hypotheses can pass every query.
### Aliasing
Endpoint checks can miss change when sampling coincides with zeros. Randomizing phase lowered misses in this simulation. General law induction remains open.""")
pair('التدخلات والتمثيلات المشتركة','Interventions and shared representations',
table('Environment Hits/9408 Accuracy-%',[[k,hits(z),perc(hits(z),9408)]for k in ['same','diverse','shuffled','paired']for z in [items('repr','causal',mode=k)]])+table('Pairs Image-only Aligned Shuffled',[[n,*[hits(items('repr',mode=k,n=n))for k in ('images','aligned','permuted')]]for n in [12,60,180]])+table('Text-pairs 0 3 12 60',[['AR/1080',*[hits(items('repr','cross',pairs=n))for n in [0,3,12,60]]]]),
"""نختبر علاقة زائفة بعكس اتجاهها بعد التدريب. تفيد عقوبة ثبات التمثيل عند توافر أزواج تدخل صحيحة، وهو افتراض مكلف. تتضمن الصور ثلاثة أشكال مرسومة مع إزاحة وضجيج و1080 حالة مجمّعة. محاذاة النص تستخدم أوصافاً ثابتة للفئات بين لغتين. يمكن حفظ الأوصاف الثلاثة. لا يثبت ذلك نقلاً دلالياً إلى مفاهيم غير مرئية.""",
"""A spurious feature reverses direction after fitting. A consistency penalty benefits from true intervention pairs, a costly assumption. Images comprise three shifted noisy shapes with 1,080 pooled trials. Cross-language alignment uses fixed class descriptions. Memorizing all three descriptions is possible. Unseen concept transfer remains open.""")
perf=rs['perf'];gpu=rs['metal']
t=table('Policy Set Correct/90 Answered Passes Seconds',[[v['arm'],v['split'],v['hits'],v['answered'],v['block_passes'],f3(v['seconds'])]for v in perf['rows']])
pair('متى يتوقف تكرار الكتل؟','When can the generator exit?',t,
f"""تُقاس الثقة مع كل رمز بعد مرور واحد. عند انخفاضها يعيد البرنامج الحساب بمرورين فيدفع تكلفة ثلاثة. يختبر vote تنبؤين من سياقين عند عدد زيارات مقارب. يتضمن التشويش تبديل محرفين.
عند حد 0.85 بلغ وسيط خمس جولات {med([x for x in rs['exit']['rows']if x['arm']=='0.85'],'seconds')} مقابل {med([x for x in rs['exit']['rows']if x['arm']=='two'],'seconds')}. استبدل نجاحاً بآخر، فرفضنا تفعيله رغم تساوي مجموع الإجابات.""",
f"""Confidence is checked per token after one pass. On fallback a fresh two-pass call makes three passes total. Vote tries two contexts at similar block count. Corruption swaps two characters.
Median of five repeats at .85 was {med([x for x in rs['exit']['rows']if x['arm']=='0.85'],'seconds')} s against {med([x for x in rs['exit']['rows']if x['arm']=='two'],'seconds')} s. A protected success was replaced by a different success. Aggregate ties cannot authorize deployment.""")
pair('حدود السياق وتسريع Metal','Context limits and Metal parity',
table('Context First-token/24 Seconds Peak-MiB',[[v['length'],v['first_token_hit'],f3(v['seconds']),fmt(v['peak']/2**20)]for v in perf['span']])+table('Ceiling Lengths Limit-hits Seconds',[[v['cap'],str(v['lengths']),v['hits_limit'],f3(v['seconds'])]for v in perf['caps']]),
f"""تمديد التضمينات الموضعية بالاستيفاء لم يستعد رقم البداية في قياس الرمز الأول. لم تصل التتمّات الأربع إلى سقف 64. بقيت نافذة الخدمة 128.
### التحقق العددي
تطابقت {gpu['same']}/512 اختيارات. أكبر فرق في الدرجات {gpu['logit_max']:.2e} وفي تدرّج التضمين {gpu['grad_max']:.2e}. وسيط خمس تمريرات أمامية وخلفية مع نقل المخرجات {fmt(1000*median(x[0]for x in gpu['times']))} ملي ثانية على CPU و{fmt(1000*median(x[1]for x in gpu['times']))} على MPS. لم يشمل ذلك تحديث المحسن أو قياس الطاقة.""",
f"""Interpolating position embeddings did not recover the initial digit on a first-token probe. Four completions ended before 64. Serving retains 128 context tokens.
### Numerical check
{gpu['same']}/512 argmax decisions agreed. Maximum logit and embedding gradient deviations were {gpu['logit_max']:.2e} and {gpu['grad_max']:.2e}. Median of five forward/backward checks with readback was {fmt(1000*median(x[0]for x in gpu['times']))} ms CPU and {fmt(1000*median(x[1]for x in gpu['times']))} ms MPS. Optimizer updates and energy were outside this timing.""")
q=rs['queue'];http=read(P/'http-final.json');near=read(P/'near-http.json')
batches=[{k:v for k,v in r.items()if k!='answers'}for r in q['rows']]
export('RX-PARALLEL-BENCHMARKS.csv',batches)
def widths(w):return [r for r in batches if r['width']==w]
pair('المعالجة المتوازية والإلغاء','Concurrent generation and cancellation',
table('Width Req/s TTFT-ms P50-ms P95-ms Same/120',[[w,med(z,'rate'),med(z,'ttft',1000),med(z,'p50',1000),med(z,'p95',1000),hits(z,'same')] for w in (1,2,4,8,10,16)for z in [widths(w)]])+fig('Median requests per second · CPU',[(str(w),float(med(widths(w),'rate')))for w in (1,2,4,8,10,16)],80),
f"""خمس جولات من 24 طلباً بسياقات مختلفة، أقصاها {batches[0]['max_in']} رمز إدخال وسقفها 48 خطوة. تشترك الحالات في الوزن دون رموز المحادثة. تتضمن القياسات الانتظار منذ إنشاء الطلب. نعرض وسيط متوسط زمن أول رمز ووسيط مئينات الاكتمال لكل جولة.
بقيت {q['cancel_same']} من {q['cancel_n']} نتيجة مطابقة بعد إلغاء عنصر. بلغت الدفعة الحية عشرة في كل جولة HTTP. الطلبات المرجعية والأدوات تسلسلية.""",
f"""Five rounds of 24 mixed requests with up to {batches[0]['max_in']} input tokens and a 48-step cap. Weights are shared, token states private. Timing includes wait from request creation. Columns report medians of each round's mean TTFT and completion percentiles.
{q['cancel_same']}/{q['cancel_n']} other outputs survived one cancellation unchanged. Each live HTTP trial reached ten. References and tools remain serialized.""")

paths=rs['dispatch']['rows']
flags={r['arm']:r['flags']for r in paths}
flags.update(early=read(P/'measure/early/pilot.json')['flags'],A=read(P/'measure/selected/pilot.json')['flags'],B=read(P/'tier2-1701/pilot.json')['flags'],http=[x['hit']for x in http['bank']])
families=sorted(set(r['family']for r in pilot))
assert len(families)==48 and all(sum(v['family']==f for v in pilot)==8 for f in families)
def compare(k,ref):
    diff=np.array(flags[k])-np.array(flags[ref])
    units=np.array([np.mean([z for z,r in zip(diff,pilot)if r['family']==f])for f in families])
    rng=np.random.default_rng(1701)
    interval=np.quantile(rng.choice(units,(20000,len(units))).mean(1),[.025,.975])
    return dict(contrast=k+' vs '+ref,pp=float(100*units.mean()),interval=(100*interval).tolist(),sd=float(units.std(ddof=1)),plan=math.ceil((2.802*units.std(ddof=1)/.05)**2))
tests=[compare(*x)for x in [('B','prime'),('9','4'),('linear','9'),('bounded','9'),('serial','9'),('9','prime')]]
def metric(k,cond):return sum(z for z,r in zip(flags[k],pilot)if cond(r))
def slices(k):
    return [metric(k,lambda v:v['lang']==l)for l in ('ar','iq','en')]
chat=[]
for k in flags:
    for field,splits in [('all',['all']),('lang',['ar','iq','en']),('family',families),('mode',['open','exact','code','phrase'])]:
        for part in splits:
            idx=[i for i,r in enumerate(pilot)if field=='all'or r[field]==part]
            chat.append(dict(arm=k,split=field,part=part,correct=sum(flags[k][i]for i in idx),n=len(idx),percent=100*mean(flags[k][i]for i in idx)))
export('RX-CHAT-BENCHMARKS.csv',chat)
pair('كيف قسنا الإجابات الجديدة؟','Scoring fresh questions',
table('Arm All/384 Closed/352 Open*/32 AR IQ EN',[[k,sum(v),metric(k,lambda r:r['mode']!='open'),metric(k,lambda r:r['mode']=='open'),*slices(k)]for k,v in flags.items()]),
f"""عينة استطلاعية من 48 عائلة، لكل منها ثمانية أسئلة. مقامات اللغات بالترتيب {', '.join(str(sum(v['lang']==k for v in pilot))for k in ('ar','iq','en'))}. يفحص جزء البرمجة شجرة تعبير مقيدة على ست قيم دون تنفيذ شيفرة حرة. تتقبل بعض الإجابات بدائل لفظية. مؤشر النص المفتوح حضور كلمة فقط، بلا تحكيم بشري أو أعمى.
ترمز prime للتوليد الحر من الأب وhttp لمرشح نطاق المحادثة. تمثل 4 و9 مرجعين محليين. تمثل بقية مسارات التوجيه إعادة احتساب من مخرجات محفوظة. تختلف قوالب الإدخال ووحدات الرموز بين النماذج.""",
f"""48 families of eight with language denominators {', '.join(str(sum(v['lang']==k for v in pilot))for k in ('ar','iq','en'))}. A bounded expression tree is interpreted at six inputs without executing generated programs. Some answers allow synonyms. Open* is a keyword proxy. No blinded or human adjudication.
Prime is raw parent generation and http applies the scope filter. 4 and 9 refer to standalone local foundations. Routing arms replay stored generations. Templates and token units vary by model.""")
pair('عدم اليقين وتخطيط التأكيد','Uncertainty and future confirmation',
table('Comparison Δ-pp Paired-95% SD Families',[[v['contrast'],fmt(v['pp']),interval(v['interval']),f3(v['sd']),v['plan']if v['sd']>.05 else 'unstable']for v in tests]),
f"""أعدنا سحب متوسط الفروق داخل كل عائلة 20 ألف مرة. يُحسب حجم استرشادي لعينة مستقلة بافتراض قوة 80% واختبار ثنائي الطرف ومستوى 5% وأثر خمس نقاط مئوية. المعادلة هي تقريب العدد (2.802 × الانحراف المعياري ÷ 0.05)² للأعلى.
تقدير 9 مقابل 4 هو {tests[1]['plan']} عائلة لكل مصرف لهذا التباين وحده. لا يصلح تباين مقارنات شبه صفرية لتخطيط إثبات تفوق GENESIS. يجب قياس تباين المرشح الجديد أولاً. لا تعوّض البذور استقلال الأسئلة. بعض العائلات تشترك في بنى وأرقام. لم نفتح مصرف تأكيد أو نصحح للمقارنات المتعددة.""",
f"""20,000 paired bootstrap draws resample mean differences by family. Approximate independent-bank planning assumes 80% power, two-sided 5% level and five percentage points. Round (2.802 × SD / .05)² up.
The 9 vs 4 contrast suggests {tests[1]['plan']} families per bank for that contrast alone. Near-degenerate differences cannot power a future GENESIS claim. Re-estimate candidate-specific variance. Seeds share items and families share structure. No confirmatory banks opened or multiple-testing adjustment applied.""")
refdata={k:read(P/f'ref{k}.json')for k in ['4','9']}
teach=[]
for k,v in refdata.items():
    assert v['pilot']['flags']==flags[k]
    for kind,n in [('teach',144),('pilot',384)]:
        z=rs['ref'+k+'-'+kind]
        teach.append(dict(model=k,arm=kind,seed='',correct=v[kind]['score'],n=n,percent=100*v[kind]['score']/n,targets=z['tokens'],seconds=z['seconds'],old_lost='',source='MLX'))
for r in sub('student'):
    for v in r['rows']:
        teach.append(dict(model='PRIME',arm=v['arm'],seed=r['seed'],correct=v['hits'],n=v['n'],percent=100*v['hits']/v['n'],targets=v['targets'],seconds=v['seconds'],old_lost=v['lost'],source=v['source']))
export('RX-TEACHER-STUDENT-BENCHMARKS.csv',teach)
pair('هل انتقلت مهارة من المعلّم؟','Did the student learn from the teacher?',
table('Arm Source Hits/288 Losses/270 Update-s',[[k,z[0]['source'],hits(z),hits(z,'lost'),med(z,'seconds')] for k in ('untuned','gold','teacher','errors','shuffle')for z in [items('student',arm=k)]]),
"""سجل المعلّمان 63 و130 من 144 في عينة التعليم. اختيرت 63 إجابة أكّدها المرجعان والمصحح. كانت كلها أخطاء عند الطالب، فتطابق ذراعا الأخطاء والإجابات المؤكدة. دُرّب الطالب 96 خطوة من 12 مثالاً، مع 2304 أهداف إجابة لكل ذراع مدرّب. استخدمنا نص الجواب دون KL عبر المرمزات المختلفة.
قياس الانتقال 96 مسألة باقٍ بصياغة إنجليزية وأعداد أخرى، وفقدان الإجابات القديمة على 90 فقط. لم يتفوق التقطير على خلط الملصقات. من عيوب عينة التعليم أن اقتران فهرس السؤال بالمهمة جعل سؤال الزوجية ذا فئة واحدة. نرفض نقل الأوزان.""",
"""Teachers scored 63 and 130 of 144. Both and the checker verified 63 answers. All were student errors, making the error subset identical to the verified subset. Each trained arm uses 96 steps of 12 examples, 2,304 answer targets. Sequence answers avoid cross-tokenizer KL.
Transfer uses 96 English remainder problems with new values. Losses use the 90 near items only. Distillation failed to beat shuffled labels. Index coupling made the teaching parity subset single-class. Reject these weights.""")
t=table('Ref Check-s Load-s Pilot-s Unload-s Peak-GiB',[[k,fmt(r['check']),fmt(r['load']),fmt(rs['ref'+k+'-pilot']['seconds']),fmt(r['unload']),fmt(rs['ref'+k+'-pilot']['peak']/G)]for k,r in refdata.items()])
pair('كلفة التعاون بين النماذج','Cost of local cooperation',t+table('Route Correct Reference-requests 4B-calls 9B-calls',[[r['arm'],r['hits'],r['ref'],r['calls'].get('1',0),r['calls'].get('2',0)]for r in paths]),
"""زمن الاستطلاع لدفعات بعرض ثمانية، مرتبة بالطول وسقف 32 رمزاً. الموجه الخطي يتعلم من حالات PRIME مع استبعاد العائلة الجاري قياسها. يطرح bounded عقوبتين ثابتتين. نعرض عدد الاستدعاءات لأننا لم نقس زمن تبديل حيّ لكل طلب.
بلغ 9B النتيجة الأعلى منفرداً. أعاد التعاون التسلسلي نتيجته بكلفة طلبات إضافية. لا يبرر هذا تحميل النموذجين. تُبقي الخدمة 4B مرجعاً اختيارياً أخف. لم نختبر GPT-OSS أو Gemma لغياب إذن التنزيل وعدم إثبات ملاءمة الموارد.""",
"""Sorted batches use width eight and cap 32. Linear routing fits PRIME states leaving each family out. Bounded applies fixed penalties. Counts describe offline dispatch. Live per-request switching was unmeasured.
9B led among standalone models. Serial matched it with extra calls. The server keeps 4B as the lighter optional reference. No GPT-OSS or Gemma runs given download authorization and memory constraints.""")
web=[read(P/k/'browser.json')for k in ('web-check','web-final')]
stream=read(P/'web-final/stream.json')
assert stream['cancelled']and stream['reusable'] and all(not v['external']and not v['exceptions'] for v in web)
assert http['checks']==[403]*4+[400]*2 and all(x['matches']==10 for x in http['trials'])
assert '186 passed'in (P/'metal-suite.log').read_text()
trials=http['trials']
pair('ما حدث في المحادثة الحية','Live chat behavior',
table('Probe Answered Hits Total',[[k,sum(x['answered']for x in vs),hits(vs,'hit'),len(vs)]for k in ('ar','iq','en')for vs in [[x for x in near if x['lang']==k]]]+[['Pilot',sum(not r['abstained']for r in http['bank']),hits(http['bank'],'hit'),384]])+table('HTTP Width Same/10 Wall-ms',[[i+1,t['width'],t['matches'],fmt(t['seconds']*1000)]for i,t in enumerate(trials)]),
"""جميع الأسئلة الـ384 اصطدمت بحدود المفردات أو المجال. الدقة الشرطية على الإجابات المقدمة غير معرّفة. في اختبار آخر غيّرنا صياغة السؤال لحقائق مألوفة ووصلنا إلى 26 مطابقة من 63. هذه قدرة محدودة على إعادة الصياغة. لم يُحمّل المرجع أثناء الاختبار.
مدّدنا الاختبار إلى عشرة عملاء بسياقات منفصلة وكررنا الجولة خمس مرات. يقيس ذلك دفعات محلية قصيرة. لا يكفي لإثبات موثوقية خدمة عامة طويلة الأجل.""",
"""The lexical scope gate declined all 384 pilot items. Conditional accuracy is undefined. A separate check changed the wording of 63 familiar facts and obtained 26 exact matches. This is limited paraphrase transfer. The reference remained unloaded during the probe.
Ten clients used separate histories over five rounds. These are short loopback bursts. Sustained multiuser reliability remains untested.""")
pair('الواجهة وأخطاء التكامل','Interface and integration failures',
table('Mode Inference Scope',[['Independent','PRIME 2560','128 · local'],['Independent + RX Tools','PRIME or tool','labeled'],['Synergy','PRIME, tool or 4B','visible fallback'],['Reference','Qwen3 4B','local MLX'],['Research Lab','Prose B','single consent']]),
f"""نجح 186 اختباراً بعد تضمين اختبارات Metal. سجّل المتصفح {len(web[0]['checks'])} فحصاً مع التعلم و{len(web[1]['checks'])} في النسخة اللاحقة مع الجمع. أوقفنا البث بعد {len(stream['events'])} تحديثات وأرسلنا طلباً ناجحاً آخر. لم نسجل اتصال صفحة خارجياً في الاختبار. رُفضت محاولات الجلسة أو المصدر المخالفة بأربع استجابات 403، وتجربتان دون موافقة باستجابتين 400.
### إخفاقات مهمة
فشل بدء الخدمة أولاً بسبب اسم ملف Anchor، وصُحّح إلى 512.pt مع مطابقة بصمته الأصلية. أعطى 4B اسم الزهرة بالعربية بعد حديث عن المشتري. نجاح مسار الرسائل لا يضمن صحة الذاكرة. المختبر معزول ويشترط موافقة لكل تجربة.""",
f"""186 software tests passed including Metal. Browser checks numbered {len(web[0]['checks'])} with learning and {len(web[1]['checks'])} in the later build with neural addition. Streaming was interrupted after {len(stream['events'])} updates and another request succeeded. No external page requests observed. Four origin/session violations returned 403 and two missing-consent cases returned 400.
### Failures
An incorrect Anchor path prevented initial startup. Restored the original 512.pt path and digest check. 4B gave the Arabic name of Venus after discussing Jupiter. Message delivery does not guarantee correct memory. Lab evaluations require consent.""")

systems=[
('Elastic Brain','exit · 24','Tested','offline','frozen','One lost near success at .85'),
('Knowledge Shield','shield · 11','Tested','offline','updated','Replay lowers losses but fails the gate'),
('Error Evolution','student · 29','Tested','offline','updated','63 verified cases all wrong before training'),
('Neural Language','documents · 7','Signal','opt-in B','updated','Better BPB and no retained replies'),
('Skill Fusion','say · 15','Signal','offline','adapter','Four-event exact improves in the finite grammar'),
('Causal Intelligence','repr · 23','Signal','offline','separate','Paired intervention adds privileged information'),
('Dual Learning','rls · 18','Tested','offline','separate','32 synthetic heads, no automatic selector'),
('Self-Evolution','cycle · 13','Signal','opt-in','adapter','Two permitted goals, manual adoption only'),
('Hyperspeed','metal · 25','Tested','offline','frozen','MPS forward and backward parity only'),
('Infinite Memory','read · 20','Tested','legacy tool','separate','Versioned ties retained within bounded index'),
('World Simulation','world · 21','Signal','offline','separate','Local feedback under six changes'),
('Universal Transfer','repr · 23','Tested','offline','separate','Three aligned descriptions, no new concepts'),
('Truth Engine','inquiry · 22','Tested','legacy tool','separate','Compatibility can mislead, calibration pending'),
('Scientific Discovery','inquiry · 22','Tested','offline','separate','Out-of-library laws defeat extrapolation'),
('Collective Intelligence','perf · 24','Tested','offline','frozen','Two one-pass views fail to match recurrence'),
('Cognitive Resilience','perf · 24','Tested','offline','frozen','65 of 90 with typos instead of 78'),
('Semantic Compiler','stress · 16','Signal','offline','adapter','Sharper affinity helps novel names, verbs fail'),
('Deep Search','world · 21','Signal','offline','separate','Vector BFS compared with Dijkstra'),
('Active Inquiry','inquiry · 22','Tested','offline','separate','Small effect against uniform sampling'),
('Curriculum Architect','rls · 19','Tested','offline','separate','Selection cost matters when visits match'),
('Intelligence Distillation','student · 29','Tested','offline','updated','Shuffled labels beat the teacher transfer'),
('Unified Perception','repr · 23','Tested','offline','separate','Synthetic glyphs and fixed descriptions only'),
('Long-Horizon Intelligence','world · 21','Signal','offline','separate','Recovery in a 256-step synthetic world'),
('Neural Tool Intelligence','dispatch · 30','Tested','legacy rules','readout','349 calls under cost penalty, lower score'),
('Parallel Intelligence','queue · 26','Signal','live','frozen','Ten simultaneous CPU streams tested'),
('Hyperperception','read · 20','Tested','legacy tool','separate','Unaligned synonyms failed'),
('Intelligence Synergy','dispatch · 30','Tested','live rules','readout','Learned router remains offline')]
assert len(systems)==27
srows=[[i,*row]for i,row in enumerate(systems,1)]
for block in (srows[:14],srows[14:]):
    pair('سجل المنظومات '+str(block[0][0])+'–'+str(block[-1][0]),'System ledger '+str(block[0][0])+'–'+str(block[-1][0]),
         table('ID System Study·page Stage Surface Weight',[v[:-1]for v in block]),
         """تشير المرحلة إلى أعلى دليل لهذه الدورة. اختُبرت بعض المنظومات من خلال نماذج مصغّرة أو تجارب مشتركة. يصف العمود الأخير موضع الأثر. يشير updated إلى تدريب مباشر في نسخ بحثية. أما live فقد دُمج في الخدمة محلياً دون اعتماد وزن جديد. راجع سجل المنظومات لحدود كل صف.""",
         """Stage is the strongest defensible new evidence. Shared probes cover limited components. Updated means a research copy of the generator received gradients. Live means local runtime integration only. Individual limitations are recorded in the system ledger.""")
hyp=[
('H1','Adaptive State Evolution','d(t)=1+2·I[pmax(t)≤τ]','exit','Early exit saves work while preserving every success','two passes vs τ=.85','wall and passes','One prior success lost','Check all 344 before enabling'),
('H2','Knowledge Geometry','s=exp(−100(1−cos(u,q)))','stress','Sharper identity improves renamed actors','learned gate and string equality','two affinities per number','668 vs 271 of 1080 on novel names','Resolve pronouns on independent prompts'),
('H3','Cognitive Compression','BPB=ΣNLL/(bytes·ln2)','documents','Large BPE improves compression at equal target count','768 vs 4096','bytes, parameters and loop time','Lower complete BPB in three paired trials','Separate width from vocabulary effects'),
('H4','Reversible Learning','P′=P−PxxᵀP/(−1+xᵀPx)','rls','Removing rows restores ridge coefficients within 1e−8','full refit','O(d²+dk) per row','Small residual for 60 removals','Test drift on real skill features'),
('H5','Emergent Operations','(digit,c′)=f(Ea+Eb,c)','column','Carry trace aids long addition','label and scrambled labels','linear in width','Improved long additions with supplied alignment','Test held local transitions and text inputs'),
('H6','Dynamic Intelligence Allocation','argmaxᵢ zᵀwᵢ−λᵢ','dispatch','Cost penalties reduce calls at fixed quality','linear vs bounded','calls per request','Fewer calls reduced hits to 281','Require paired noninferiority with fewer calls'),
('N1','Shared Sparse Knowledge','W′=W⊙topk(abs W)','rls','Four coefficients per head preserve dense quality','dense 32 vs 4','nonzero entries','Strong pruning loses accuracy','Measure storage including indices'),
('N2','Semantic Equivalence Reuse','key(w)=alias.get(w,w)','read','Aligned aliases transfer to unused words','literal, seen and unseen','four aligned pairs','Unseen synonyms had no hits','Hold out semantic classes'),
('N3','Parallel Associative Computation','X=pad(x₁,…,xᵦ)','queue','Batching increases throughput at equal output','width 1 vs 10','tokens, p95, TTFT','Faster in a mixed 24-item burst','Soak test at fixed p95'),
('N4','Adaptive Knowledge Factorization','Wᵣ=UᵣΣᵣVᵣᵀ','rls','A low rank preserves related task accuracy','r=2,6,32','r(d+k)','Rank six benefits from a rank-six teacher','Estimate rank on unseen tasks'),
('N5','Evidence-Guided Parallel Reduction','merge(a,b)=union of max-version ties','read','Compact index keeps conflicts with lower warm cost','serial and full index','build plus repeated query','Seen results preserved, novel aliases failed','Compare threaded merge on free prose'),
('N6','Learning Cost Frontier','max accuracy(t) subject to t≤T','wall','One pass beats two on early BPB in equal time','same initialization','train-loop seconds','More updates fit within budget','Test delayed reversal and natural replies'),
('N7','Power Extension with Change-point Probes','y=x+a·max(0,x−t)^p','inquiry','Distinct outputs identify a changing law','uniform and random','five weighted probes','Weak extrapolation outside library','Require robust unknown-family rejection'),
('N8','Periodic Endpoint Aliasing','miss=I[∀i∈S,yᵢ=0]','inquiry','Random phase reduces missed changes','endpoint vs fixed vs offset','probes per trace','Offset misses 13/360','Test non-periodic sensor shifts'),
('N9','Universal Operator','z=Σᵢ vᵢ·roleᵢ','bridge','One parameterized operator transfers across arity','fixed and direct','role network per term','Compound signal within supplied grammar','Require multiple operation classes'),
('N10','Cognitive Graph','F′=unique(adj[F]) minus visited','world','Vector traversal retains shortest distances','serial BFS and heap','visited and elapsed','Tested unit-cost graphs only','Test weighted and noisy graphs'),
('N11','Evidence Preservation','R(q)={(i,b) at revision max v}','read','Explicit tie retention avoids conflict erasure','scan all matching rows','retained entries','Aligned evidence and positions recovered','Remove explicit revision fields'),
('N12','Functional Learning','L=CEnew+2 KL(old ∥ new)','shield','Functional regularization eliminates forgetting','replay and isolated training','auxiliary targets + forward','38 lost in first seed','Zero individual losses at matched time'),
('N13','Compositional Binding','z=Σ match(q,w)·sign(op)·v','stress','Symmetric role scoring handles word reversal','rotated mask and exact matching','two candidates per event','Content-word shifts remain difficult','Generalize on unseen verbs and entities'),
('N14','Learned Skill-to-Language Bridge','p(yₜ)=softmax(E·GRU(h,z,y<t))','say','Latent values determine full generated sentences','zero and rotated states','900 updates per seed','Near transfer, name substitution fails','Allow several valid phrasings and fractions')]
assert len(hyp)==20
for start in (0,7,14):
    pair('مختبر الفرضيات '+str(start+1)+'–'+str(min(20,start+7)),'Hypothesis tests '+str(start+1)+'–'+str(min(20,start+7)),
        table('ID Study Expression Observation',[[x[0],x[3],x[2],x[7]]for x in hyp[start:start+7]]),
        """هذه صيغ تشغيلية لاكتشاف حدود الفكرة. بعض التجارب تختبر جزءاً منها فقط. يسجّل ملف الصياغات لكل فرضية الضابط والتكلفة وشرط النقل. لا يوجد برهان على اكتشاف رياضي عام أو اعتماد إنتاجي.""",
        """Operational probes test parts of larger hypotheses. The formula ledger adds falsifiers, controls, costs and transfer requirements. No universal mathematical discovery or production approval follows.""")
stage='Design → Prototype → Fit → Tested → Signal → Replicated → Confirmed → Integrated → Approved'
md('RX-27-SYSTEMS-STATUS.md','# RX systems · 1.7\n\n'+stage+'\n\nTesting and signals refer to the specified component. UI integration is an independent column. A legacy tool preserves an earlier UI, with the new measurement offline. Independent reproduction and confirmation remain open for all 27. No weight approved.\n'+table('ID Name Evidence Stage UI Weight Limitation',srows))
md('RX-20-HYPOTHESES-STATUS.md','# RX-ODL\n'+table('ID Name Experiment Stage Finding Next',[[x[0],x[1],x[3],'Tested · exploratory',x[7],x[8]]for x in hyp]))
md('RX-MATHEMATICAL-FORMULATIONS.md','# Operational hypotheses\n\nReject each expectation if it misses the stated comparison. Require independent confirmation and protected retention before transfer. Results are specific to the study listed.\n\n'+'\n\n'.join(f"## {i} · {n}\n\n{eq}\n\n{pred}. Compare {ctl}. Measure {cost}. {obsrv}. Before transfer — {gate}. Evidence in runtime/v17/{k}*." for i,n,eq,k,pred,ctl,cost,obsrv,gate in hyp))


def report(k,t):
    return '\n\n'.join(pages[k][i-1] for i in t)
literature=[
('2502.02737','SmolLM2','Source mixtures and staged selection','موازنة المصادر وتتبّع مراحل التدريب'),
('2305.16264','Data-constrained scaling','Separate first exposure and repeats','الفصل بين المرور الأول والتكرارات'),
('2203.15556','Compute-optimal training','Track tokens alongside width and time','تسجيل عدد الأهداف والزمن والحجم معاً'),
('2403.08763','Continual pretraining','Warm restart, decay and replay arms','مقارنة المتابعة والمراجعة وإعادة رفع المعدل'),
('2405.20671','Position coupling','Place alignment as an explicit prior','تقديم المحاذاة العشرية كمعرفة صريحة'),
('2306.13649','On-policy distillation','Student error subset with verified completions','نقل إجابات مؤكدة لأخطاء الطالب'),
('2305.07759','TinyStories','Short story data, independent judging still needed','قصص قصيرة تحتاج تحكيماً مستقلاً'),
('1807.03819','Universal Transformers','Tied repeated visits and adaptive exit','تكرار الأوزان والتوقف المتكيف'),
('2006.08381','DreamCoder','Tested finite program families, synthesis pending','استقصاء مكتبة فرضيات محدودة'),
('2312.00752','Mamba','Future control for long-context work','ضابط مستقبلي للسياق الطويل')]
pair('ما اقتبسناه من الأدبيات','Literature and its role','',
table('المصدر الاستخدام',[[f'[{n}](https://arxiv.org/abs/{i})',ar]for i,n,en,ar in literature])+'هذه صلات منهجية بالأبحاث المذكورة. تقتصر تجاربنا على أجزاء من الأفكار. لم ننفّذ Mamba أو DreamCoder أو نكرر تجارب الأوراق على نطاقها الأصلي. لا نستنتج قانون تحجيم عاماً من هذه العينات المحلية.',
table('Source Application',[[f'[{n}](https://arxiv.org/abs/{i})',en]for i,n,en,ar in literature])+'These are methodological links. Experiments test limited variants. Mamba and DreamCoder remain future alternatives. No full paper replication or scaling-law claim.')
total=sum(z[-1]['elapsed']for z in jobs)
assert all(rs['resume-late']['matched'].values())
assert rs['replay']['weights_equal']and rs['replay']['optimizer_equal']and rs['replay']['rng_equal']
measurements=[
['Monitored jobs',len(jobs),'includes failed calls'],
['Summed duration',fmt(total),'seconds'],
['Main curve targets',f"{sum(v['targets']for v in last.values()):,}",'A, B and controls'],
['LM curve RSS max',fmt(max(x['peak_bytes']for x in curves)/G),'GiB'],
['MLX reference peak',fmt(max(v['peak']for k,v in rs.items()if k.startswith('ref'))/G),'GiB'],
['Host available min',fmt(min(v['host_available_bytes']for v in samples)/G),'GiB estimate'],
['Host swap max',fmt(max(v['host_swap_used_bytes']for v in samples)/G),'GiB sampled'],
['Free disk min',fmt(min(v['disk']for v in samples)/G),'GiB'],
['Resume 32 → 128',96,'exact'],
['Resume 1536 → 2048',512,'exact']]
pair('زمن التجارب وسلامة الاستئناف','Resource ledger and replay',table('Measurement Value Unit',measurements),
"""المدد تخص العمليات المراقبة، وتشمل تشغيل المراجع والتقييم وإعادة الاستئناف. لا تساوي زمن المشروع أو زمن التدريب الخالص. رُصدت حالة الذاكرة والضغط والقرص ومؤشرات النظام عند البداية والنهاية ودورياً. يمكن أن تحدث قمم بين العينات. حُدّد MLX عند 12 غيبيبايت والتخزين المؤقت عند اثنين. لم تُقَس الطاقة.
### قابلية الاستعادة
استعدنا المسار المبكر ثم أعدنا آخر 512 خطوة من B عبر إعادة خلط ترتيب البيانات. تطابقت الخسائر وحالة الأوزان والمُحسّن والمولد والترتيب. نجحت الإعادة ضمن البيئة نفسها. أخفقت محاولة repeatA قبل التدريب بسبب نقص وسيط، وعولجت في repeatB.""",
"""Summed job times include references, evaluations and replay. They exclude unmonitored work and do not equal pure training time. Host pressure, free disk and thermal indicators were sampled at boundaries and periodically. Peaks between samples are possible. MLX was capped at 12 GiB with a 2 GiB cache. Energy was unmeasured.
### Recovery
Early replay and the last 512 B updates, including a stream reshuffle, reproduced losses, parameters, optimizer, RNG and order in this environment. A malformed repeatA invocation failed before fitting and was corrected as repeatB.""")
pair('الجاهزية للمسابقة','Competition readiness',
table('Criterion State',[['General gain ≥ 5 pp','failed'],['Zero retained losses','failed for prose and SFT'],['Protected DIRECT','failed'],['Safety review','incomplete'],['Two positive paired banks','not run'],['Independent replication','not run'],['Measured cost','partial'],['Owner approval','pending']]),
"""الهدف الداخلي 20 ديسمبر، والموعد المبلّغ للمسابقة 25 ديسمبر 2026. لم يصل اسم المسابقة أو رابط القواعد. لا يمكن تحديد أهلية أوزان خارجية أو أدوات أو اتصال شبكي. لا يوجد وضع معتمد للمسابقة.
### العرض المحلي
ابدأ بالوضع المستقل وافحص اسم النموذج. اختبر الجمع في المختبر بوصفه مكوّناً عصبياً مقيداً. استخدم Synergy للمحادثة العامة عندما تسمح القواعد فقط. لا تنسب نتائج المراجع إلى النموذج المستقل.""",
"""Internal target 20 December, reported competition date 25 December 2026. No contest identity or rules URL was supplied. External weights, network and tool eligibility remain unresolved. No mode is cleared for entry.
### Local demonstration
Start in Independent and inspect the model identity. Show learned addition as a constrained lab module. Use Synergy for open dialogue only if permitted. Reference outcomes belong to the separate system.""")
pair('التجارب التي تغيّر القرار التالي','Next decision-changing experiments',
table('Priority Study Gate',[['P0','Continuity','0 lost / 344 tracked'],['P0','New names, verbs','separate blinded banks'],['P1','Whole documents','new domains and held sources'],['P1','Teaching repair','balanced labels, unseen skills'],['P1','Adaptive exit','same items, lower p95'],['P2','Scale','gain per second and byte']]),
"""ابدأ بتحليل أخطاء الأفعال والأسماء في stress. جمّد 64 مجموعة لأسماء جديدة و64 للأفعال قبل تدريب ذراع يوازن بين التشابه والمحاذاة الصريحة. افصل ضمائر الغائب والأسماء المتقاربة. افحص المخرجات الكاملة والحالة العددية والتكلفة كلّاً على حدة.
قارن محوّلاً معزولاً بالتحديث المنخفض الرتبة والمراجعة الوظيفية عند سقف زمني موحّد مع ثلاث بذور. حافظ على جميع النجاحات المحمية واستهدف خمس نقاط في مصرفين مستقلين. جمّد المصرفين بعد تقدير التباين وقبل فتحهما.
تؤجل التوسعة إلى 10–20 مليون رمز والحوسبة الأكبر حتى تتوفر مواد متنوعة مرخصة وإشارة تحسن في الفهم والاحتفاظ.""",
"""Start with stress errors on names and verbs. Freeze 64 novel-name and 64 verb groups before fitting a hybrid alignment arm. Hold out pronouns and similar entities. Score full text, scalar state and time separately.
Compare isolated adapters, low rank and functional replay under one wall budget across three seeds. Preserve every prior success and target five points on two independent banks. Freeze both after variance planning and before inspection.
Defer 10–20M tokens and larger compute until licensed diversity and retention support scaling.""")
pair('دليل الاستلام المحلي','Local handover',
'RX GENESIS ASCENSION · '+head[:12]+'\n\n'+table('Asset Location',[['Prose B','runtime/v17/tier2-1701/2048.pt'],['Parent','runtime/v16/lm-prime-176-3-bpe-1601/2560.pt'],['Ledger','RX-EXPERIMENT-REGISTRY.json'],['Results','RX-CHAT-BENCHMARKS.csv'],['Replay','RESUME.md'],['Report hashes','SHA256SUMS.txt']]),
"""داخل مجلد المشروع استخدم مشغّل ASCENSION، ثم افتح [المحادثة المحلية](http://localhost:8742). تُحمّل المراجع عند الحاجة. يتطلب إكمال النص موافقة منفصلة. تبقى الرسائل في سياق التبويب ولا تدخل بيانات التدريب.
### ما يجب الاحتفاظ به
تحفظ الحزمة التقرير والإحصاءات والبصمات. تبقى الأوزان ونصوص التدريب وحالات المحسّن في مجلدات التشغيل الأصلية. يتطلب الاستئناف تلك الملفات مع الفرع المحلي وبيئة التبعيات. لا يوجد رفع أو تحديث للإصدار المنشور.""",
"""Use the ASCENSION launcher from the checkout and open [local chat](http://localhost:8742). References load on demand. Isolated completions require explicit consent. User conversations are excluded from training.
### Preserve
The handover contains reports, metrics and hashes. Checkpoints, corpora and optimizer states remain in local runtime directories. Recovery requires those assets alongside the local branch and dependencies. No remote publication or release change.""")


exposure=rs['exposure']
pair('مصادر التكرار والتشابه','First exposure and similarity',
table('Phase Docs BPE Positions Targets Ratio',[[x['phase'],x['docs'],x['available'],x['positions'],x['targets'],fmt(x['targets']/x['positions'])]for x in exposure['sources']])+table('Nearest Median Peak Above-0.95',[[x['method'],f3(x['median']),f3(x['peak']),x['over95']]for x in exposure['similarities']]),
'''تعدّ خانة Positions مواضع التنبؤ المميّزة، وتشمل حدوداً داخلية. يُهمل بعض أطراف الوثائق في A وتسمح نوافذ B بالعبور. أعدنا ترتيب مؤشرات B وقارنّاه بالترتيب المحفوظ، ثم قسمنا عدد الأهداف على المواضع المختلفة. لا يساوي ذلك عدد المعاني المستقلة.
قارنّا كل وثيقة محجوبة بأقرب وثيقة تدريب بتشابه جيب التمام لترددات BPE موزونة بعكس انتشارها، ثم بإسقاطها على تضمينات PRIME 1024. أعطى الإسقاط قيماً مرتفعة جداً لمعظم العينة، فلا يصلح وحده لاكتشاف التسريب. يلزم تدقيق مستقل للمقاطع والكيانات.''',
'''Positions count distinct prediction sites, including internal boundaries. A truncates document tails. B packs across boundaries. We replayed the B indices, checked the final saved order and divided target count by distinct sites. Semantic independence is a separate question.
For each held document we computed nearest training cosine using inverse-document-frequency weighted BPE counts, then a projection through PRIME 1024 embeddings. Very high projected similarities across almost all examples show poor specificity. Independent span and entity audits remain necessary.''')
groups={'Logic':'logic implies order consistent','Math':'sum delta product fraction','Plans':'plan packed chain timeline','Code':'code-mod code-step code-list code-write','Direct':'direct initial rev typo','Binding':'memory change binding roles','Rules':'fewshot pattern rule-switch counter','Evidence':'evidence article insufficient compare','Knowledge':'geography science translate gloss','Composition':'ict adjacent decimal verify','Noise & lookup':'cross noise lookup latest','Open proxy':'open-en open-iq open-ar summarize'}
assert sorted(' '.join(groups.values()).split())==families
pair('الاستطلاع بحسب المجالات','Pilot by domain',
table('Domain Parent Early B 4B 9B',[[k,*[metric(m,lambda v:v['family']in g.split())for m in ['prime','early','B','4','9']]]for k,g in groups.items()]),
'''يجمع كل صف أربع عائلات بمجموع 32 مثالاً. صُنّفت المجالات للتفسير بعد القياس. الخانات أعداد إصابات. تتضمن البرمجة قراءة ناتج برنامج وتوليد تعبير قصير. لا يكفي ذلك لإثبات كتابة تطبيق أو إصلاحه. يضم ملف CSV كل عائلة منفردة.
مرجعا MLX محليان بترميز 4 بت، وتذكر بطاقتا التحويل Apache 2.0. لم نوزع أوزانهما.'''+chr(10)+chr(10)+'[Qwen3 4B](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) · [Qwen3.5 9B](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit)',
'''Each row reports hits over 32 items from four families. Groups were created after measurement for interpretation. Code covers output prediction and a short expression. Full application development and debugging remain unmeasured. CSV records each family.
Both local MLX conversion cards identify Apache 2.0. We did not redistribute either model.'''+chr(10)+chr(10)+'[Qwen3 4B](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) · [Qwen3.5 9B](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit)')
win=[x['held']for x in obs[:3]]+[rs['tier2-1701']['held']]
pair('مقارنة مقياسي اللغة','Reconciling the two language scores',
table('Weights NLL Window-BPB Arabic English Full-BPB',[[k,f3(v['nll']),f3(v['bpb']),f3(v['ar']),f3(v['en']),f3(bydoc[k]['bpb'])]for k,v in zip(['original','early','A','B'],win)]),
'''تغطي النوافذ 81,792 هدفاً و214,526 بايتاً بحسب طول فك الترميز. يُظهر NLL المتوسط الطبيعي لكل هدف، وتعرض أعمدة اللغات بتات لكل بايت بالنوافذ الكاملة. المقياس الموصى به للمقارنة هو العمود الأخير، ويشمل أواخر المقالات. لا تقارن NLL بين مرمّزات مختلفة.
أعطى اختيار 4096 مفردة كلفة أقل من 768 عند البذور الثلاث مع تثبيت الأهداف. رتبة التفوق بقيت عند احتساب الوثائق الكاملة. نقترح تجربة إضافية تثبّت عدد بايتات التدريب.''',
'''The window estimator covers 81,792 targets and 214,526 decoded bytes. NLL uses natural logs per target. Arabic and English report window BPB. Prefer the final column for comparisons because it includes document tails. Different tokenizers make per-target NLL incommensurate.
At equal targets the 4,096-token vocabulary cost fewer bits than 768 at all three seeds in the complete-document audit. Match input bytes next.''')
assert len(pages['AR'])==len(pages['EN'])==45
for lang in pages:(R/(lang+'.json')).write_text(json.dumps(pages[lang],ensure_ascii=False))
vers={k:im.version(k)for k in ('torch','mlx','mlx-lm','numpy','tokenizers','transformers','pytest','pillow')}
env=dict(python=sys.version.split()[0],os=platform.platform(),dependencies=vers,hardware='M4 Pro / 24 GiB')
changed=git('diff','--name-status',parent,'HEAD')
records=[]
for job in jobs:
    arg=job[0]['command']
    script=Path(arg[0]).name.removeprefix('rx_v17_')
    records.append(dict(script=script,args=arg[1:],git=job[0]['git'],seconds=job[-1]['elapsed'],rc=job[-1]['rc'],samples=len(job)))
recipes={str(p):read(p) for p in sorted(P.glob('*/recipe.json'))}
assert all(sha(Path(r['file']))==r['source'] for r in rs.values() if r.get('file','').startswith('scripts/rx_v17_'))
results={k:{i:j for i,j in v.items()if i not in ('rows','keep','flags','old','old_before','old_after','before','after','metrics','search','period','span','caps','cross','causal','times')}for k,v in rs.items()}
for k,v in rs.items():
    if 'rows'in v:
        results[k]['rows']=[{i:j for i,j in row.items()if i not in ('answers','out','flags','keep','old','bits','queries','path','sample')}for row in v['rows']]
    if 'metrics'in v:results[k]['metrics']={i:j for i,j in v['metrics'].items()if i!='keep'}
    if 'after'in v:results[k]['after']=sum(v['after'])if isinstance(v['after'],list)else v['after']
    for key in ('cross','causal','times','span','caps'):
        if key in v:results[k][key]=v[key]
for f in ('read','world','inquiry'):
    for z in sub(f):results[z['name']].pop('rows',None)
for n in ('4','9'):
    for k in ['pilot','teach']:
        rows=lines(P/f'ref{n}-{k}/output.jsonl')
        assert len(rows)==rs['ref'+n+'-'+k]['n']==len(set(x['id']for x in rows))
        assert sum(x['n']for x in rows)==rs['ref'+n+'-'+k]['tokens']
for r in sub('shield'):
    assert r['targets']==6144 and len(r['flags'])==344
    assert r['lost']==[i for i,(x,y) in enumerate(zip(r['old'],r['flags'])) if x>y]
    assert r['score']==sum(r['after'])
for z in sub('adapt'):assert z['stable'] and z['old_before']==z['old_after']
for q1 in ('4','9'):
    assert sum(flags[q1])==refdata[q1]['pilot']['score']
assert all(len(v)==384 for v in flags.values())
assert sum(r['hit']for r in near)==26 and len(near)==63
assert all(t['width']==10 for t in trials)
assert all(a['same']==24 for a in batches)and q['cancel_same']==23
assert all(x['lost']==int(x['arm']=='0.85')for x in rs['exit']['rows'])
assert all(x['ttft']is not None and x['reference']==False for trial in trials for x in trial['streams'])
assert sum(read(P/'measure/parent.json'))==116 and docs['n']==52
js('RX-EXPERIMENT-REGISTRY.json',dict(head=head,parent=parent,branch=branch,rollback='safety/pre-v17-20261214',environment=env,
    files=digests,recipe=recipes,jobs=records,resources=measurements,summary=results,contrasts=tests,systems=srows,hypotheses=hyp,
    approval=False,notes=['Exploratory. Traces and checkpoints remain on local storage. No prompts or answers embedded.', 'repeatA failed before fitting. repeatB passed. Anchor path corrected before live verification.']))
prefix='REVOLUTION-X-'
for name,ids in {
'GENESIS-ASCENSION-ARCHITECTURE':[2,5,8,9,14,15,17,24,25,26],
'DATA-DIVERSITY-REPORT':[3,4,6,7,43],
'GENERALIZATION-REPORT':[7,9,10,15,16,27,28,31,44,45],
'CONTINUAL-LEARNING-REPORT':[10,11,12,13,18,29],
'SKILL-LANGUAGE-BRIDGE':[14,15,16,17],
'SELF-EVOLUTION-REPORT':[11,12,13,19,29,32],
'ODL-DISCOVERY-REPORT':[15,16,17,18,19,20,21,22,23,35,36,37],
'INTELLIGENCE-SYNERGY-REPORT':[27,28,29,30,31,44],
'ABLATION-STUDIES':[5,8,9,11,12,13,14,15,16,17,18,24,29],
'FAILURE-ANALYSIS':[1,4,10,11,16,20,22,25,29,31,32,39,40],
'WEB-RUNTIME-VERIFICATION':[26,31,32,42],
'COMPETITION-READINESS':[27,28,31,40,41]}.items():
    md('RX-'+name+'.md','# RX GENESIS ASCENSION · v1.7\n\n'+report('AR',ids)+'\n\n---\n\n'+report('EN',ids))
md(prefix+'NEXT-DEVELOPMENT-PLAN.md','# NEXT · 2026-12-14\n\n'+report('AR',[40,41])+'\n\n'+report('EN',[40,41])+'\n\n'+(D/'RX-20-HYPOTHESES-STATUS.md').read_text())
tick=chr(96);fence=tick*3
def code(s):return '\n\n'+fence+'\n'+s+'\n'+fence+'\n\n'
resume=f"""# RX GENESIS ASCENSION · local continuity

Work inside the existing private checkout. This handover alone cannot reconstruct local models. No upload has occurred.
"""+code(str(Path.cwd())+'\n'+branch+'\n'+head+'\nsafety/pre-v17-20261214 '+parent)+"""
Keep the branch, ignored runtime directories including all earlier dependencies, v16 corpus tokenizer, native local references and virtual environment together. The original release tag was absent locally. Never infer an equivalent public tag from this branch.

## Validate before use
"""+code('cd "'+str(Path.cwd())+'"\ngit status -sb\ngit rev-parse HEAD\ngit rev-parse safety/pre-v17-20261214\n(cd runtime/v17/HANDOVER && shasum -a 256 -c SHA256SUMS.txt)\n.venv/bin/python -m pytest -q')+"""
Check every indexed file against its SHA-256 before reloading unshared research state. The pinned parent and tier B steps carry identical tokenization. Use weights-only PyTorch loads. A digest is meaningful only against a trusted copy of the registry.
"""+code(""".venv/bin/python - <<'PY'
import hashlib,json
for path,expected in json.load(open('runtime/v17/HANDOVER/RX-EXPERIMENT-REGISTRY.json'))['files'].items():
    with open(path,'rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected,path
print('OK')
PY""")+"""
## Run local chat

"""+code('./RX-GENESIS-ASCENSION-WEB.command\n# If already serving, restart only while idle\n./RX-GENESIS-ASCENSION-WEB.command --restart')+"""
Loopback http://localhost:8742. The reference is optional and loaded on demand. The main independent path verifies PRIME 2560. Prose B and the carry model are isolated. A new learning session never overwrites the parent. Stop only the project service before a new research session that conflicts for compute.
"""+code('launchctl remove "local.revolution-x.ascension17.$UID"')+"""
## Replay or resume B

Use an unused run label. The first line replays 512 existing steps with exact state checks. It is a reproducibility test. The second is a future, optional 32-step research continuation from B with new output in runtime/v17/resume-probe32. No extension beyond 2048 was performed in this cycle. Verify source digests and guard budgets first.
"""+code('.venv/bin/python scripts/rx_v17_common.py verify-late-2 resume.py 1536 2048 check2\n.venv/bin/python scripts/rx_v17_common.py next32 resume.py 2048 2080 probe32')+"""
For stage A the saved cfg determines architecture and rounds. The deterministic stream must be recreated from seed and skipped by the stored step. B includes order, sampler and RNG along with weights, optimizer, config, step and tokenizer. Auxiliary probes vary in completeness and some require replay from their initial seed. The live-session trial remains bound to the session.

## Exact successful job order for a separate reconstruction

Use a new isolated local copy and empty v17 results tree prepopulated with the hash-verified raw/ and extension/raw/ input files and the original earlier runtime assets. Preserve this working checkout and do not run this list over existing results. The historical job commits and arguments reside in RX-EXPERIMENT-REGISTRY.json. Original script snapshots matter. Hardware and serialization differences can change file digests. The late replay specifically checks the original pinned source.
"""+code('\n'.join('.venv/bin/python scripts/rx_v17_common.py reproduction'+str(i)+' '+v['script']+' '+' '.join(v['args']) for i,v in enumerate(records)if v['rc']==0))+"""
The final browser tests used Playwright with local Chrome. Set RX_PLAYWRIGHT to the absolute path of its index.mjs. Use separate unused test output directories for future runs. Reports can be regenerated in an isolated reconstruction with Python, local Chromium, marked, pypdfium2, pypdf and Pillow. The live test writes evidence under web-final. Preserve prior evidence.
"""+code(json.dumps(env,indent=2))+'## Source changes\n'+code(changed)
md('RESUME.md',resume)
master='# REVOLUTION-X · RX GENESIS ASCENSION v1.7\n\n'+report('AR',range(1,46))
master=master+'\n\n'+(D/'RX-27-SYSTEMS-STATUS.md').read_text()+'\n\n'+(D/'RX-MATHEMATICAL-FORMULATIONS.md').read_text()+'\n\n'+resume
md(prefix+'V17-MASTER-RESEARCH-REPORT.md',master)
md(prefix+'HANDOVER.md',"""# تسليم الباحث التالي · 14 ديسمبر 2026

ابدأ من الفرع المحلي المبيّن في نهاية هذه الوثيقة. تحقّق من سجل البصمات ومن وسم الرجوع قبل متابعة أي تجربة. الأولوية لتحسين نقل المهارة إلى أسماء وأفعال غير مألوفة من دون فقد إجابات قديمة. لا تستخدم الاستطلاع الحالي مصرف تأكيد. كل النتائج الآتية محلية واستكشافية. لا تحتوي الوثيقة على الأوزان أو محتوى الاختبارات المقفلة.

"""+master)
print('report',len(pages['AR']),len(digests),len(jobs),total)
