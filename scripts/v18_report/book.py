import json,csv,statistics as st,math,subprocess,itertools,collections
from pathlib import Path
from statistics import mean
P=Path('runtime/v18');D=P/'HANDOVER';R=P/'render'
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

import re
head=git('rev-parse','HEAD')
assert git('rev-parse','safety/pre-v18-20261214')=='1c9f7703520d95ce17c862233ecaa045810a917c'
branch=git('branch','--show-current')
assert branch=='research/v18-rx-genesis-evolution'
old=read(P.parent/'v17/HANDOVER/RX-EXPERIMENT-REGISTRY.json')
rs={p.parent.name:read(p)for p in sorted(P.glob('*/result.json'))}
jobs={p.stem:lines(p)for p in sorted(P.glob('job-*.jsonl'),key=lambda p:p.stat().st_mtime)}
bad=[k for k,v in jobs.items()if v[-1]['rc']!=0]
assert set(bad)=={'job-diagnose','job-arithmetic','job-bridge'}
runs=[p for p in P.rglob('*')if p.is_file() and not {'render','HANDOVER'}.intersection(p.parts) and p.suffix not in ('.lock','.zip')and p.name not in ('bundle.sha256','evolution-web.log')]
runs+=[Path(k)for k in git('diff','--name-only','safety/pre-v18-20261214','HEAD').splitlines()]
runs+=[Path('runtime/v16/corpus/tok.json'),Path('runtime/v16/candidate.json'),*map(Path,rs['audit']['states'])]
files={str(p):sha(p)for p in sorted(runs)}
for f in ['runtime/v16/corpus/'+k+'.json' for k in ('train','valid','number')]+['runtime/v17/corpus/'+k+'.json'for k in ('train','dev','held','manifest')]+['runtime/v17/measure/parent.json','runtime/v17/pilot.json','runtime/v17/corpus/teach.json','runtime/v17/HANDOVER/RX-EXPERIMENT-REGISTRY.json']:
    files[f]=sha(f)
seeds=[1801,1811,1823]
bank=read(P/'data/pilot.json')
closed=[r for r in bank if r['a']]
assert len(closed)==340 and len(bank)==364
def norm(s):return ' '.join(s.translate(str.maketrans('٠١٢٣٤٥٦٧٨٩','0123456789')).strip(' .؟!').casefold().split())
bench=[];flags={};scores={};ab={}
def metric(key,out,verify=None):
    assert len(out)==364
    valid=[norm(v) for r,v in zip(bank,out)if r['a']]
    ff=[int(v==norm(r['a']))for v,r in zip(valid,closed)]
    flags[key]=ff;ab[key]=340-sum(map(bool,valid))
    if verify is not None:assert ff==verify,key
    scores[key]=sum(ff)
    for by in ['all','lang','family']:
        for group in ['all']if by=='all'else sorted(set(r[by]for r in closed)):
            indices=[i for i,r in enumerate(closed)if by=='all'or r[by]==group]
            h=sum(ff[i]for i in indices);count=len(indices);answered=sum(bool(valid[i])for i in indices)
            bench.append(dict(model=key,split=by,group=group,hits=h,total=count,answered=answered,wrong=answered-h,abstained=count-answered,coverage=answered/count,conditional=h/answered if answered else '',accuracy=h/count))
for r in sub('grow')+sub('dense'):
    metric(r['name'],read(P/r['name']/'answers.json'),r['pilot']['flags'])
for s in seeds:
    metric('core'+str(s),read(P/f'core-{s}/answers.json'),rs[f'core-{s}']['rows'][0]['flags'])
    for k in ('limited','gold','soft','shuffled','t9','random9','full'):
        h=next(r for r in rs[f'student-{s}']['rows']if r['arm']==k)
        metric(k+str(s),read(P/f'transfer-{s}/{k}.json'),h['flags'])
    for k in ['voice','concept']:metric(k+str(s),read(P/f'{k}-{s}/pilot.json'))
for k in ['ref4-pilot','ref9-pilot','mix9','random9']:
    out=read(P/k/'answers.json')
    metric(k,out,read(P/k/'score.json')['flags']if k in ('mix9','random9')else None)
    metric(k+'-last',[re.sub(r'^(?:answer|الجواب|الإجابة)\s*:\s*','',s.strip().split('\n')[-1],flags=re.I)for s in out])
export('RX-CHAT-BENCHMARKS.csv',bench)
curves=[]
for name,r in rs.items():
    def add(step,kind,val,targets='',sec='',part=''):
        curves.append(dict(experiment=name,component=part,step=step,metric=kind,value=val,targets=targets,seconds=sec))
    for f in ('train.jsonl','decoder.jsonl'):
        if (P/name/f).is_file():
            for v in lines(P/name/f):add(v['step'],'CE',v.get('nll',v.get('loss')),v.get('targets',''),v.get('seconds',''),f)
    if name.startswith('scale-'):
        for v in r['curve']:add('','BPB',v['bpb'],v['targets'],v['seconds'],'dev')
    if name.startswith('core-'):
        for z in ['router',0,1]:
            for q in (r['router']if z=='router'else r['cells'][z])['curve']:add(q[0],'sumCE'if z!='router'else 'CE',q[1],q[0]*(800 if z!='router'else 96),'',str(z))
    if name.startswith(('track-','follow-','voice-','concept-','copy-')):
        for q in r.get('trace',r.get('curve')):add(q[0],'objective'if name.startswith('concept-')else 'CE',q[1],q[-1]if len(q)>2 else '')
    if name.startswith('student-'):
        for row in r['rows']:
            for i,v in enumerate(row.get('losses',[]),1):add(i*80,'CE',v,i*7680,'',row['arm'])
export('RX-TRAINING-CURVES.csv',curves)
parent='grow-control-1801-0'
rng=np.random.default_rng(187101)
fam=sorted(set(r['family']for r in closed))
mask=np.array([[r['family']==k for r in closed]for k in fam],dtype=float)
pick=rng.integers(0,len(fam),(20000,len(fam)))
counts=mask.sum(1)[pick].sum(1)
def ci(name,base=parent):
    dy=np.array(flags[name])-flags[base]
    vals=100*(mask@dy)[pick].sum(1)/counts
    return [round(float(z),2)for z in np.quantile(vals,[.025,.975])]
def show(names):
    return table('Path Exact Wrong Blank Coverage% Conditional% Δpp 95%family',[(k,scores[k],340-ab[k]-scores[k],ab[k],perc(340-ab[k],340),perc(scores[k],340-ab[k])if ab[k]<340 else '—',fmt(100*(scores[k]-scores[parent])/340),str(ci(k)))for k in names])
def tri(k,fn):return ' / '.join(str(fn(rs[k+'-'+str(s)]))for s in seeds)
def rowin(r,**kw):return next(z for z in r['rows'] if all(z[y]==x for y,x in kw.items()))
def triple(k,field='hits',**kw):return tri(k,lambda r:rowin(r,**kw)[field])
def peak(r):return fmt(r['peak']/2**20)
tests=(P/'final-suite.log').read_text().strip().splitlines()[-1]
http=read(P/'loopback-final.json');web=read(P/'web-final/browser.json');learn=read(next(P.glob('interactive/*/result.json')))
preweb=read(P/'web-check/browser.json')
assert not web['external'] and not preweb['exceptions'] and 'passed' in tests
assert learn['stable'] and learn['hash']==sha(next(P.glob('interactive/*/adapter.pt')))
for v in rs.values():
    if 'file'in v:assert sha(v['file'])==v['source'],v['file']
audit=rs['audit']
assert not any(z['fail'] for z in audit['results'].values())
nverify=sum(z['checked']for z in audit['results'].values())
oldflags=read(P.parent/'v17/measure/parent.json')
for s in seeds:
    assert rs[f'core-{s}']['flags']==oldflags
    assert rs[f'core-{s}']['sha']==sha(P/f'core-{s}/core.pt')
q=chr(96)
def code(x):return q+str(x)+q

pair('نتائج الدورة وقرار التشغيل','Research outcome and deployment decision',
'RX GENESIS EVOLUTION   /   1.8     •     14 DEC 2026\n\n'+fig('Closed development items · exact / 340',[(k,scores[k])for k in [parent,'core1801','limited1801','ref9-pilot','mix9']],340),
'''يبقى PRIME 2560 محرك الدردشة المستقلة. لم يثبت تحسن عام في المولّد. حققت النواة العددية إنجازاً أضيق مع محاذاة عشرية صريحة وتوجيه عصبي، وظلت ضعيفة أمام الصياغات الجديدة.

المساران الأخيران في الرسم يستخدمان مرجعاً محلياً كبيراً. الطالب الصغير تجربة لاحقة على الاستطلاع نفسه. أعطى 132 من 340 مع نجاحات محصورة في الحساب، ثم أخفق في 480 قصة جديدة لكل بذرة. ما زالت بنوك التأكيد والنهائي مغلقة. لا ترقية ولا نشر ولا ادعاء بأهلية المسابقة.''',
'''PRIME 2560 remains the independent chat engine. General generative gains remain unproven. Explicit decimal alignment with learned routing delivered a narrower advance, sensitive to wording.

The last two bars involve a large frozen local reference. The compact student is a follow-up on the same pilot. It reached 132/340 on numeric tasks but solved none of 480 new stories per seed. Confirmation and final banks remain sealed. No promotion, publication or competition certification.''')
pair('ما الذي أمكن استعادته؟','Provenance and recovery boundary',
table('Version Manifest_checks Broken Archives',[(k,v['checked'],len(v['fail']),len(v['zips'])) for k,v in audit['results'].items()])+'\n'+code(branch)+'\n\n'+code(head),
f'''فحصنا {nverify} قيداً في القوائم المتاحة، بما في ذلك سجلات سابقة متداخلة. تحققت سلامة حزم ZIP محلياً. قرأنا الأوزان والمحسّن والعشوائية والمرمّز لأربع نقاط أصلية. يشمل التدقيق المواد المفهرسة فقط.

وسم الرجوع safety/pre-v18-20261214 يشير إلى 1c9f770. بقيت المحاولات الفاشلة في مكانها.''',
f'''Checked {nverify} manifest entries across overlapping inventories and local ZIP integrity. Four source checkpoints passed finite-weight, tokenizer, optimizer and RNG checks. Unindexed files are outside the guarantee.

The safety/pre-v18-20261214 tag points to 1c9f770. Failed runs remain on disk.''')
pair('بروتوكول المقارنة','What the pilot measures',show([parent,'core1801','core1811','core1823','limited1801','mix9']),
f'''أُقفل استطلاع التطوير قبل التدريب. لكل سؤال مغلق إجابة كاملة بعد تسوية الفراغات وحالة الحروف والأرقام العربية وبعض علامات النهاية. يُحسب الامتناع ضمن المقام. 24 سؤالاً مفتوحاً خارج الدقة. لا محكّم بشري مستقل. الأرقام لا تقيس ذكاءً عاماً.

الفواصل للفارق مع PRIME بإعادة سحب {len(fam)} عائلة كاملة 20 ألف مرة. البذور الثلاث ليست أسئلة مستقلة. العائلات مصطنعة وتشارك عمليات، وقد تكون الفواصل متفائلة. استُخدم الاستطلاع للاستكشاف فقط.''',
f'''Pilot frozen before fitting. Full normalized answer match with whitespace, case, Arabic digits and selected terminal punctuation normalized. Abstentions count in the denominator. 24 open questions excluded. No independent human judge.

Intervals compare with PRIME by resampling {len(fam)} families 20,000 times. Three seeds reuse the same items. Synthetic families share operations and may give optimistic bounds. Exploratory only.''')
diag=[rs['diagnosis-'+k]for k in ('early','prime','A','B')]
pair('هل اختفت المعرفة؟','Separating forgetting from formatting',table('Model Near/90 Total/344 Lost Lost_DIRECT First_p EOS_p NLL Prose_NLL',[(r['name'][10:],r['near'],r['success'],r['lost'],r['lost_direct'],round(r['templates'][0]['first'],4),round(r['templates'][0]['eos'],5),fmt(r['templates'][0]['mean']),fmt(r['continuation']['nll']))for r in diag])+table('Model Chat Plain Passage Free8 Free32 Free96 Cap96 UTF Repeat',[(r['name'][10:],*[z['correct']for z in r['templates']],*[z['exact']for z in r['outputs']],*[r['outputs'][-1][k]for k in ['at_cap','utf','repeat']])for r in diag]),
'''تقدير الاحتمالات تحت الإجابة الصحيحة للنجاحات الـ116. قارنا متوسط كلفة الرمز مع جواب بديل في 95 زوجاً مختلفاً. قياس النصوص يستخدم 50 مقطعاً و32 هدفاً بعد بادئة من 64 رمزاً.

لم يُقتطع أي سؤال من 344 ونجح الترميز العكسي. تحسّن إكمال المقالات مع انهيار احتمالات البداية والنهاية وتمييز الإجابات. إطالة الرد لم تُعِد النجاح. لا يمكن الجزم بمحو كل المعرفة.''',
'''Teacher forcing on 116 prior successes. Mean token cost compared against 95 distinct decoys. Prose uses 50 passages, each with a 64-token prefix and 32 targets.

All 344 questions round-tripped without prompt truncation. Better passage continuation coincided with poor answer discrimination, first-token and stop probabilities. Extra generation did not recover success. The extent of latent knowledge loss remains unresolved.''')
data=rs['data']
pair('البيانات وحدود التنوع','Data lineage and effective diversity',table('Source Items Unit',[(a,b,'questions')for a,b in data['languages'].items()]+[('distinct answers',data['distinct'],'strings'),('source bytes',data['bytes'],'UTF-8'),('source BPE',data['tokens'],'prompt + answer'),('closed',340,'exact'),('open',24,'descriptive'),('entities',512,'128 groups')]),
'''تضم البيانات 11,467 سؤالاً مختلفاً بعد إزالة التطابق الحرفي. توجد قوالب مولّدة كثيرة وإجابات متكررة. التنوع اللفظي أوسع من تنوع القواعد. فصلنا الأسماء ونطاقات العدد وصيغ الاختبار، مع بقاء تشابه مفاهيمي خصوصاً في الحساب. العراقية مصطنعة ولم يراجعها محكّم لهجي مستقل.

مقالات الإصدار السابق مصدر منفصل للتدريب اللغوي. لا بيانات من محادثة المالك. سجلات المصادر محلية ولا نسمح بإعادة توزيع هذه المواد من خلال الحزمة.''',
'''11,467 distinct training questions after exact deduplication. Many generated patterns share a smaller answer set. Names, numeric ranges and test phrasings were separated, with conceptual overlap especially for arithmetic. Synthetic Iraqi Arabic lacks independent dialect review.

Prior local articles supplied the language stream. No owner chat used. Source ledgers stay local. Redistribution remains uncleared.''')
auditgrow=[r for r in sub('grow')if r['seed']==1801]+[rs['dense-1801']]
def growtable(rows):
    return table('Experiment Trainable Old/344 Lost DIRECT Pilot/340 Fit_s MiB',[(r['name'].replace('grow-',''),r['trainable'],r['old'],len(r['lost']),r['direct_lost'],r['pilot']['hits'],fmt(r['train_s']),peak(r)) for r in rows])
pair('حماية السلوك أثناء التوسعة','First protection checkpoint',growtable(auditgrow),
'''تحديث كامل A. محوّل بعد التطبيع B وقبله C. جسر من B النثري المجمّد في D. بداية عشوائية E. مزج بنسبة 3% بعد التحقق البنيوي في F. إسقاط التدرج عند التعارض أو كلفة KL بمعامل 3 على المراجعة. تتشارك B وC وD والرتبة 8 ميزانية 8,448 معاملاً. لم ينجح أي تحديث للمولّد في شرط الصفر المفقود.''',
'''A updates all weights. B and C attach after and before normalization. D projects a frozen prose branch. E starts fresh. F blends 3% after shape checks. Alternatives project conflicting gradients or charge 3× replay KL. B, C, D and rank 8 each train 8,448 parameters. All generator changes failed zero-loss retention.''')
pair('أثر التكرار والبذرة','Replay, seeds and stopping',growtable([v for v in sub('grow')+sub('dense')if v['seed']!=1801]),
'''كل ذراع تدريبية من هذه المجموعة نفّذت 32 خطوة، كل منها 16 نافذة × 128 هدفاً، ثم أوقفت عند أول فحص. شملت الخسارة السؤال والجواب ونهاية النص. بعد المراجعة، قرابة 70% من الباقي أمثلة جديدة و30% نصوص. في A عند 25% وبذرة 1801 كان عدد مواضع المصدر المختلفة 63,872 من 65,536 زيارة.

تحسّن الاحتفاظ مع عقوبة KL لكنه ظل غير كافٍ. لم ننتقل في هذه الأذرع إلى مليون هدف أو نواصل تدريب أي نسخة مرفوضة.''',
'''32 steps of 16 × 128 targets, stopped at the first check. Loss covers questions, answers and termination. After replay the remaining windows are about 70% new QA and 30% prose. A at 25% with seed 1801 visited 63,872 distinct source positions in 65,536 visits.

Replay KL mitigated forgetting but missed the gate. No million-target run or continuation of failed weights.''')
pair('ما الذي ينفّذ العملية؟','Inside Shared Core V2',table('Component Trainable Execution',[('PRIME 2560',0,'1,092,966 frozen'),('Controller',57991,'1,200 → 48 → 7'),('Digit cell',46109,'353 → 96 → 125'),('Total added',104100,'1,197,066 total'),('Dense alternative',103840,'1,196,806 total')])+fig('Pilot · seed 1801 · /340',[(v['mode'],v['hits'])for v in rs['core-1801']['rows']],340),
'''يقرأ الموجّه مجموعات حروف موقّعة ومتوسط تضمينات PRIME. يستخرج البرنامج عددين ويحاذيهما وينفذ تسلسل الحمل والاستلاف والضرب والقسمة الصحيحة. قيم انتقال الخلية العصبية مجدولة بعد التدريب. عند الامتناع يعاد استخدام رد الأب المقاس للسؤال نفسه في التجربة.

أعداد المعاملات متقاربة مع الكتلة الكثيفة. الإشراف والتعليمات الحسابية والكلفة مختلفة، فلا تعزل المقارنة أثر المعمارية وحدها.''',
'''Signed character features and averaged PRIME embeddings drive routing. Explicit integer extraction, alignment, carry/borrow control, multiplication loops and floor division use compiled neural transitions. Offline deferral reuses the measured parent generation on the same question.

Parameter counts nearly match the dense extension. Supervision, procedural priors and compute differ, so architecture alone is not identified.''')
pair('ما الذي أضافته الأوزان؟','What the weights contributed',table('Component Exact_1801/1811/1823 Routed_1801/1811/1823',[(a,triple('core',mode=a),triple('core','skill_calls',mode=a))for a in ['learned','zero','rotated','noE','onlyE','oracle']])+table('Seed Router_s Cell_s Route_ms Kept DIRECT_lost',[(r['seed'],fmt(r['router']['seconds']),fmt(r['cells'][1]['seconds']),fmt(1000*r['route_time']),r['old'],r['direct_lost'])for r in sub('core')]),
'''تعلم الموجّه من 46,080 زيارة تصنيفية. أعادت البذرة الأولى زيارة 32,843 موضعاً. لم يُمرر معرّف المهمة. صف العارف يستخدمه صراحة ويحدد سقفاً تشخيصياً. عند حذف التضمين وقت الاختبار هبطت الدقة. الموجّه لم يغيّر مسار أي سؤال محمي. تخص النتيجة النظام المركب.''',
'''46,080 classifier visits, including 32,843 revisits for the first seed. Task IDs appear only in the oracle diagnostic. Masking embeddings at inference reduced accuracy. No protected prompt was rerouted. Route time covers features and decisions over 708 prompts. This evaluates a composition of learned and explicit operations.''')
pair('الخانات الطويلة وصفر المقسوم عليه','Digit extrapolation and invalid inputs',table('Width Ops Valid_total Emb_correct Raw_correct Learned_align Left_align',[(w,6 if w<32 else 4,sum(r['hits']for r in items('digits',arm='embedded',width=w)),*[hits(items('digits',arm=a,width=w)) for a in ['embedded','raw','learned','left']])for w in [4,8,16,32,64,128]])+table('Compositions Correct Trials',[(k,hits(items('digits','units',task=k)),540)for k in ['tenths','fractions','precedence','solve','compose']]),
'''كل بذرة تختبر 96 زوجاً لكل عملية وطول. سبعة اختبارات قسمة ولّدت صفراً في المقام. احتفظنا بها في السجل كامتناع واستبعدناها من المقام الصالح بعد التدقيق. أُعيد توليد الأزواج للتحقق.

تعلّم الإزاحة يستخدم الطولين والفرق المطلق. اختبارات الكسور والأعشار وحل المعادلة تركّب عمليات محددة سلفاً على أعداد صحيحة وتعتمد على بنية خارجية. لا تثبت قراءة مسألة كلامية.''',
'''96 pairs per operation and length per seed. Seven division cases had a zero divisor. Preserved as refusals, excluded from valid totals after regenerating the pairs.

Offset regression uses lengths and their absolute difference. Fraction, fixed-point and equation tests compose prespecified integer operations with external structure. These unit tests cannot establish word-problem understanding.''')
pair('أين يتوقف التعميم؟','The transfer gap',table('Variant Bare/480 Stories/480 Refused/320',[(k,*[triple('transfer',axis=axis,arm=k)for axis in ['symbol','distant','reject']])for k in ['full','limited','gold','soft','t9','random9','shuffled']]),
'''في أول اختبار ضغط امتنع الموجّه الرئيسي عن جميع المسائل الجديدة الـ720 وكذلك الطلبات السلبية الـ480. يسجل الجدول إعادة اختبار بعائلات إضافية مستقلة. النجاح في خانة الرفض يعني عدم تنفيذ عملية. التجارب على الأعداد الطويلة تستخدم العملية المعطاة، بينما يتعيّن على هذا الموجّه اختيارها من النص.

الأولوية لتعلّم أدوار الكميات واتجاه الطرح والتعامل مع النفي. لا تكفي زيادة الخانات.''',
'''The main gate first deferred all 720 remote paraphrases and all 480 negative controls. This table uses additional held constructions. Refusal means no numeric execution. Operation labels are supplied to the long-digit unit test only. The gate here reads raw questions.

Quantity roles, subtraction direction and negation deserve priority over adding digit capacity.''')
pair('الضغط والتقطير','Compression and teacher controls',table('Arm Router_params Exact/340 Old/344 Losses',[(k,rowin(rs['student-1801'],arm=k)['params'],triple('student',arm=k),triple('student','keep',arm=k),tri('student',lambda r:len(rowin(r,arm=k)['lost'])))for k in ['full','rank2','rank4','rank8','rank12','rank24','gold','soft','error','shuffled','limited','t4','random4','t9','random9','bad','fixed']]),
'''تفكيك الرتبة 8 خفّض معاملات الموجّه من 57,991 إلى 10,375 وحافظ على الدقة الإجمالية. جرى التحقق من 218 و264 من 288 تسمية مرجعية بالمقارنة مع الحقيقة. لا دليل على تفوّق التقطير. اختيار عدد مكافئ عشوائياً مع الحقيقة أدّى أفضل. الذراع المحدودة استخدمت 288 سؤالاً موجباً و288 سالباً. لا يكفي النمو الظاهري في سجل الحماية لتبنّيها.''',
'''Rank 8 reduced gate parameters from 57,991 to 10,375 at equal aggregate score. 218 and 264 of 288 teacher labels matched gold. Random matched-size gold subsets outperformed teacher filtering. The limited arm uses 288 positives and 288 negatives. Its larger protection count does not authorize deployment.''')
pair('الأسماء والأفعال الجديدة','Name and verb binding',table('Axis Variant Hits/256 Roles/256 Direction/256',[(axis,k,triple('binding',axis=axis,method=k),triple('binding','roles',axis=axis,method=k),triple('binding','sign',axis=axis,method=k))for axis in ['name','verb']for k in ['literal','cosine','learned','context','rotated','counter']]),
'''64 مجموعة أسماء متقاربة و64 مجموعة أفعال مخترعة. لكل مجموعة حالتان للاتجاه وحالتان للشخص. يحدد محلل صريح مواقع الكلمات ويستخرج تعريف الفعل إن وُجد. المؤشر المتعلم يقارن الاسم وتمثيله ثم يتنبأ بإشارة التغير. يقيس التدخل الأخير صحة انقلاب الناتج. النجاح مع تعريف صريح لا يثبت فهم أفعال مجهولة بلا تعريف.''',
'''64 similar-name and 64 invented-verb groups cross two directions with two subjects. Explicit grammar locates tokens and a definition if present. A learned pointer matches identity and a classifier predicts the change sign. The final intervention expects a reversed result. A provided gloss cannot establish zero-context verb semantics.''')
def speech(k,axis):return tri('binding',lambda r:sum(z['hits']for z in r['speech']if z['axis']==axis and z['method']==k))
pair('الجسر بين المعنى والجملة','From signed state to sentences',table('GRU Near/768 Name/768 Verb/768',[(k,*[speech(k,a)for a in ['near','name','verb']])for k in ['learned','true','zero','shuffle','flip']])+table('Slot Exact/1536',[(k,tri('copy',lambda r:sum(v['hits']for v in r['rows']if v['arm']==k)))for k in ['learned','gold','none','random','sign','magnitude','style']]),
'''تدرّب الجسر الأول 720 خطوة على قيم من خانتين. فشل توليد ثلاثة أرقام حتى عند تمرير الحالة الصحيحة. احتفظ البديل بالإشارة واللغة والأسلوب، وولّد موضعاً وحيداً يملؤه البرنامج من المقدار المقدّر. اختُبرت تغييرات الإشارة والمقدار والأسلوب مقابل هدف معدل. توجد 12 صيغة أساسية فقط. تكرار الحالة بلغات مختلفة لا يضاعف العينة المستقلة.''',
'''720 steps on two-digit values did not transfer to three digits even with gold state. The follow-up generated a slot from sign, language and style. The estimated magnitude fills it explicitly. Sign, magnitude and style interventions use changed targets. Only 12 basic surfaces exist. Cross-language repetitions share state.''')
pair('تتبع الأشخاص دون أرقام','Tracking people without numerals',table('Recipe Condition Hits/600 No_matching No_embeddings',[(k,axis,triple(k,bank=axis,arm='full'),triple(k,bank=axis,arm='noeq'),triple(k,bank=axis,arm='noE'))for k in ['track','follow-drop','follow-mix','follow-mixed']for axis in (['held','order']if k=='track'else ['held','order','transfer'])]),
'''مؤشر من 23,601 معاملاً مع تضمينات ثابتة وإشارات صريحة لتكرار الكلمة ووجودها قرب نهاية السؤال. يختار كلمة أو يمتنع. لكل بذرة 2,500 قصة وأربع حركات في كل قصة و480 تحديثاً. تغيّر ترتيب ذكر الشخص والمكان يقلب الأداء.

حجب 16% من تمثيلات الكلمات يحسن النقل للأسماء. خلط الترتيب مع الحجب أكثر توازناً. افتراض تطابق الكلمات قوي، ولا يثبت حل الضمائر الحرة.''',
'''23,601 trainable parameters, fixed embeddings and explicit repetition and final-span match features. The pointer selects a word or null. 2,500 four-event stories and 480 updates per seed.

16% token embedding dropout improves name transfer. Mixed order plus dropout balances syntactic shifts. Exact word features impose a strong prior. Free pronoun resolution remains open.''')
pair('أوصاف علمية من مولّد مستقل','A separate factual generator',table('Mode Items Exact Routed Lost_old',[(k+' '+z,144 if z=='new'else 344 if z=='old'else 340,triple(k,bank=z,arm='full'),triple(k,'routed',bank=z,arm='full'),tri(k,lambda r:len(rowin(r,bank=z,arm='full')['lost'])))for k in ['voice','concept'] for z in ['new','old','pilot']])+table('Intervention Correct/144',[(arm,triple('concept',bank='new',arm=arm))for arm in ['zero','wrong','no_style']]),
'''24 موضوعاً × ثلاث لغات × ست صيغ تدريب، وصيغتان مختلفتان للاختبار. يتشارك الاختبار الإجابة مع التدريب. المولّد الأول 239,025 معاملاً، أُوقف بعد فقد محمي. المولّد الثاني 184,115 مع قاموس معلن ومولّد GRU. فُعّل خطأ في 72 من 72 سؤالاً مختلف الهدف. حصرنا عرضه في اختيار اسم صريح من القائمة. لم يتحسن الاستطلاع العام.''',
'''24 subjects × three languages × six training prompts. Two alternate prompts test known answers. The 239,025-parameter voice lost protected successes. A separate 184,115-parameter GRU uses an explicit subject dictionary. It routed all 72 wrong-intent controls incorrectly. Demonstration is restricted to explicit, listed subjects. No general pilot improvement.''')
def langscore(name,k):
    z=next(v for v in bench if v['model']==name and v['split']=='lang'and v['group']==k)
    return ratio(z['hits'],z['total'])
def domain(name,ks):
    ind=[i for i,r in enumerate(closed)if r['family']in ks.split()]
    return ratio(sum(flags[name][i] for i in ind),len(ind))
labels=[parent,'core1801','limited1801','ref4-pilot','ref9-pilot','mix9']
pair('المجالات واللغات','Where the gains occur',table('Path EN AR IQ Code Logic Plan Context Unknown',[(k,*[langscore(k,l)for l in ['en','ar','iq']],*[domain(k,z)for z in ['python trace','reason','plan','retrieve latest prior','unknown']])for k in labels])+table('Path Algebra Story Decimal Fraction Compound Noise Science',[(k,*[domain(k,z)for z in ['eq','story','decimal','fraction','compose','noise','space space-en']])for k in labels]),
'''يتتبع ملف CSV جميع العائلات. تُصنّف اللغة من صيغة السؤال في مولد البيانات. نجاح تعبير رياضي داخل سؤال عراقي لا يدل على إتقان اللهجة. تقييم البرمجة يقرأ مخرجات مقتطفات قصيرة فقط. لا يوجد دليل على تحسن كتابة برامج كاملة أو تصحيح أعطالها.''',
'''All families appear in the CSV. Language tags come from prompt generation. Symbolic arithmetic embedded in Iraqi Arabic cannot establish dialect fluency. Code items ask about short snippets. No evidence of improved full-program synthesis or debugging.''')
refstats=[(k,rs[k],read(P/k/'score.json')if k in ('mix9','random9')else {})for k in labels[-3:]+['random9']]
pair('المراجع المحلية وتكلفة التعاون','Matched local reference calls',table('Engine Calls Hits Seconds Tokens Peak_GiB TTFT50 TTFT95',[(k,v['n'],scores[k],fmt(a.get('elapsed',v['seconds'])),v['tokens'],fmt(v['peak']/G),*[fmt(z)for z in v['ttft']])for k,v,a in refstats])+show(['ref4-pilot-last','ref9-pilot-last','mix9','random9']),
f'''معاملات المرجعين مجمّدة. عرض الدفعة 8 والسقف 32 رمزاً. زمن أول رمز محسوب من إدخال الدفعة. لا يشمل زمن التشغيل التحقق والتحميل البارد. التغيير عند احتساب السطر الأخير في 4B يبين حساسية التطابق للصيغة. لم نغيّر المقياس الأساسي.

فرق التعاون عن 9B بمفرده {fmt(100*(scores["mix9"]-scores["ref9-pilot"])/340)} نقطة وفاصله الاستكشافي {ci("mix9","ref9-pilot")}. عدد الإحالات متساو مع الضابط العشوائي والكلفة الفعلية تختلف. هذه تجربة منفصلة عن وضع Synergy في الواجهة.''',
f'''Frozen references, width 8 and 32-token cap. TTFT starts at batch submission. Wall times exclude verification and cold load. Last-line scoring illustrates 4B formatting sensitivity. Primary scoring is unchanged.

Hybrid versus 9B alone is {fmt(100*(scores["mix9"]-scores["ref9-pilot"])/340)} pp with exploratory interval {ci("mix9","ref9-pilot")}. Equal calls to the random control still cost different wall times. The UI Synergy mode uses a separate policy.''')
vs=rs['vocab']['stats']
pair('كفاءة المرمّز','Tokenizer efficiency',table('Slice N Bytes Characters Words Numeric Legacy B768 B2048 B4096 B8192',[(v['key'],v['rows'],v['bytes'],v['chars'],v['words'],v['numeric_groups'],*[vs[k]['rows'][i]['tokens']for k in ['legacy','768','2048','4096','8192']])for i,v in enumerate(vs['legacy']['rows'])]),
'''أعيد تعلم BPE على نصوص تدريب فقط في فرع منفصل. نجح الترميز العكسي لكل الشرائح. عمود الأسماء من الاختبار، وبقية الأسئلة اللغوية عينات تدريب. العد الرقمي يجمع الخانات المتجاورة ويحسب كل محرف آخر منفرداً. المقارنة مع الكلمة والبايت والمحرف في الطول فقط. لا توجد مقارنة دقة لنماذج كلمات كاملة.

بقي المرمّز القديم مع الأوزان المحمية. الحفظ يشمل ملفات المرمّز نفسها، لأن إعادة التدريب قد تغيّر ترتيب القيم المتساوية.''',
'''Isolated BPE fit uses training text only. Every slice round-trips. New names are held out while language questions are sampled from training. Numeric grouping merges adjacent digits and counts each other character separately. Byte, word and character measures are representation lengths only.

The operating tokenizer stays pinned. Saved artifacts matter because refitting may break ties differently.''')
def scales(vs):
    return table('Control Vocab W D Params Targets Steps Fit_s BPB0 BPB32 Final 32tok_ms MiB',[(r['settings']['control'],r['settings']['vocab'],r['settings']['width'],r['settings']['depth'],r['params'],r['targets'],r['steps'],fmt(r['train_s']),fmt(r['curve'][0]['bpb']),next((fmt(z['bpb'])for z in r['curve']if z['targets']==32768),'—'),round(r['bpb'],3),fmt(1000*r['decode32']),peak(r))for r in vs])
sc=[r for r in sub('scale')if r['seed']==1801]
sz=sorted([r for r in sc if r['settings']['vocab']==768 and r['settings']['control']=='tokens'],key=lambda r:r['params'])
pair('منحنيات السعة المبكرة','Capacity at a common target count',scales(sz)+fig('14 development documents · bits per byte ↓',[(f"{r['params']/1e6:.2f} M",r['bpb'])for r in sz],3.2),
'''كل بنية جديدة عشوائية بعبور واحد. تدريب 64 خطوة مع إحماء 10 خطوات ومفردات 768. النموذج الأصغر قرب 1.09 مليون سجّل أقل كلفة لكل بايت في هذه الشبكة، والفوارق صغيرة. هذه لقطة مبكرة ببذرة واحدة. لا تثبت تشبّع النماذج الكبيرة ولا تقيس المحادثة.''',
'''Fresh one-pass models, 64 steps, 10-step warmup and 768 vocabulary. The roughly 1.09M variant had the lowest BPB in this grid, with small differences. An early single-seed screen cannot establish a scale ceiling or conversational ability.''')
grid=[r for r in sc if r['settings']['width']==128]
pair('فصل ميزانيات المقارنة','Separating resource controls',scales(sorted(grid,key=lambda r:(r['settings']['control'],r['settings']['vocab']))),
f'''ثبّتنا العرض عند 128 والعمق عند 3. في ضابط البايتات استُخدمت مقالات التدريب الـ24 نفسها بإجمالي {next(r["input_bytes"]for r in grid if r["input_bytes"])} بايت. ضابط الوقت يتوقف عند أول خطوة تتجاوز 1.7 ثانية تدريبية. لا يشمل ذلك التقييم. ذروة الذاكرة تراكمية للعملية. سرعات التوليد تقيس 32 خطوة إجبارية.''',
f'''Width 128, depth 3. Identical 24 source documents span {next(r["input_bytes"]for r in grid if r["input_bytes"])} bytes. Clock control stops on the first step crossing 1.7 training seconds. Evaluation excluded. Peak memory is process high-water. Decode forces 32 steps.''')
pair('ثبات النتائج عند تغيير البذرة','Tokenizer repeats and matched size',scales([r for r in sc if r['settings']['width']in [156,132,96]]+[rs['scale-tokens-768-176-3-1801']])+table('BPE BPB1801 BPB1811 BPB1823',[(n,*[round(rs[f'scale-tokens-{n}-128-3-{s}']['bpb'],4)for s in seeds])for n in [768,4096,8192]]),
'''تضيق الشبكة عند زيادة المفردات لإبقاء عدد المعاملات متقارباً. بذلك يتغير عرض الحالة أيضاً. استُخدم معيار البايت لتفادي مقارنة خسارات رمز غير متكافئة. بيانات التطوير صغيرة ومشتركة بين التجارب. لا أساس لترحيل النموذج المستقر.''',
'''Wider vocabularies trade network width for embedding capacity in the approximately matched comparison. BPB handles unequal token sizes. The small development set is reused. No basis for migrating production weights.''')
cont=rs['continuation']['rows'];cached=rs['cached']['rows']
def timing(v):return fmt(v*1000)
speed=median(r['seconds']for r in cached if r['mode']=='base')/median(r['seconds']for r in cached if r['mode']=='kv')
pair('ذاكرة التوليد وإعادة استعمال الحالة','Cached and adaptive computation',table('Mode Hits Lost Changed Passes Wall_s TTFT50_ms P95_ms',[(r['arm'],r['hits'],r['lost'],r['differences'],r['passes'],fmt(r['seconds']),timing(r['ttft'][0]),timing(r['p'][1]))for r in cont])+table('Run Mode N Seconds Different Cache_bytes',[(v['rep'],v['mode'],v['n'],fmt(v['seconds']),v['differences'],v['memory'])for v in cached]),
f'''وزعنا KV على الزيارات الست، مع إعادة بناء عند تجاوز الموضع 128. تسارع الوسيط {speed:.2f}× في إعادة التشغيل. لا ذاكرة بين الطلبات. الاستكمال من الحالة الأولى عند عتبة 0.85 قلّل الحساب مقارنة بالإعادة الكاملة لكنه فقد أربع نجاحات. بقي تجريبياً دون تفعيل.''',
f'''Six visit-specific caches rebuild at the 128-position rollover. Median replay speedup {speed:.2f}×. No cross-request state. Continuing from round one at .85 used less work than recomputation but lost four successes. Adaptive exit remains disabled.''')
batch=rs['parallel']['rows']
def batches(k):return [z for z in batch if z['w']==k]
def ms(k,key,i):return timing(median(z[key][i]for z in batches(k)))
pair('تزامن الطلبات','Simultaneous arrivals',table('Width Req/s TTFT50_ms TTFT95_ms P50_ms P95_ms Stable/5 Peak_MiB',[(k,med(batches(k),'rate'),ms(k,'ttft',0),ms(k,'ttft',1),ms(k,'p',0),ms(k,'p',1),sum(v['same']for v in batches(k)),peak(batches(k)[-1]))for k in [1,2,4,8,10,16]])+table('HTTP Width Matched/10 Batch_s',[(i+1,z['width'],z['matches'],fmt(z['seconds']))for i,z in enumerate(http['trials'])]),
'''خمس جولات عشوائية الترتيب لكل عرض. ثلاثون طلباً مع سقف 32 خطوة في قياس الجدولة. تطابقت الطلبات الأخرى الـ29 بعد الإلغاء. يقيس HTTP جلسات مختلفة مع سجل مستقل. تغير الحمل عن v1.7، فلا تصح مقارنة معدلاته مباشرة. التشغيل الفعلي يبقي العرض 10.''',
'''Five randomized-order repetitions with 30 simultaneous requests capped at 32 steps. All other 29 agreed after cancellation. HTTP sessions use independent histories. Workload differs from v1.7 so raw rates are not directly comparable. Live width stays at 10.''')
metal=rs['metal']['rows']
pair('المطابقة العددية على M4 Pro','Numerical parity on M4 Pro',table('Backend Agree/512 Logit_max Grad_max Forward_ms P95_ms F+B_ms',[(v['dev'],v['agree'],f"{v['logit']:.2g}",'—'if 'grad'not in v else f"{v['grad']:.2g}",*[timing(v[k][i])if k in v else '—'for k,i in [('forward',0),('forward',1),('backward',0)]])for v in metal]),
'''مقارنة 4 نوافذ بطول 128. الزمن وسيط 15 تكراراً بعد الإحماء. يشمل تنفيذ MLX تحويل المدخلات وإرجاع المخرجات إلى المضيف. عمود التدريب مرور أمامي وخلفي دون خطوة محسن. تدرجات المقارنة لجدول التضمين. دقة FP16 أخطأت في قرارين فتوقف قياسها.

لم نغيّر جهاز التشغيل الافتراضي. قفل واحد لـMetal وحدود 12 GiB و2 GiB للكاش مع مرجع واحد كل مرة. لم يُثبت تسارع 5× أو 10× عند جودة متكافئة.''',
'''Four windows of length 128. Median of 15 post-warmup runs. MLX includes input conversion and result transfer. F+B excludes optimizer updates. The gradient comparison covers embeddings. FP16 changed two decisions and failed timing eligibility.

CPU remains the default. Single Metal lock, MLX limits of 12 GiB and 2 GiB cache, one reference at a time. No verified 5× or 10× equal-quality gain.''')
lab=rs['lab-1801']
pair('طول السياق وحدود الذاكرة','Long context and evidence retention',table('Tokens Start/12 Middle/12 End/12 Seconds',[(k,*[z[2]for z in lab['context']if z[0]==k],fmt(sum(z[4]for z in lab['context']if z[0]==k)))for k in [256,512,1024,2048]])+table('Records Scan/120 Index/120 Lossy/120 Scan_ms Index_ms',[(k,*[z[2]for z in lab['evidence']if z[0]==k],*[timing(z[3])for z in lab['evidence']if z[0]==k and z[1]!='lossy'])for k in [1,10,100,1000]]),
'''أعلى الجدول قياس استرجاع أول رمز بعد تمديد المواضع، مع اسم مشتت وسؤال بالإحالة. لا دليل على نافذة صالحة بطول 2048. أسفله تجربة منفصلة لبذرة 1801 على سجلات اصطناعية. الزمن يشمل البناء والخلط والمسح أو الفهرسة والدمج وفحص التعارض. لا يعني نجاح الخوارزمية ذاكرة لغوية غير محدودة.''',
'''First-token retrieval after interpolating positions, with distractor and pronoun. No usable 2048-token window demonstrated. Lower table is an independent structured-record probe for seed 1801. Time includes construction, shuffling, scanning or indexing, merging and conflict checking. This algorithm provides no unlimited language memory.''')
pair('المحاكاة والبحث والتراجع','Simulation, search and rollback',table('Ring Arm Next/11520 End/180 Restored/180',[(a,b,c,d,e)for a,b,c,d,e,_ in lab['world']])+table('Search Correct/180 Visited ms',[(a,b,c,timing(d))for a,b,c,d in lab['routes']['rows']]),
'''في الحلقة تتغير القاعدة مرة واحدة عبر 64 حركة. تصحيح الإزاحة يحصل بعد كشف الحالة التالية، وهو امتياز تغذية راجعة. يمكن عكس السجل. البحث في شبكة 10×10 يستعمل 200 خريطة لتقدير المسافة ثم 180 خريطة أكثر ازدحاماً. عدد العقد الأقل لا يضمن زمناً أقل. أرقام البذرة الأولى مع حفظ بقية البذور.''',
'''One rule change in 64 ring moves. Feedback reveals the next state before correcting displacements. The update log can be undone. Search fits distances on 200 maps, then tests on 180 denser 10×10 maps. Fewer nodes can still take longer. First seed shown, all seeds archived.''')
dis=rs['discovery-1801']
pair('الاستكشاف والإدراك','Inquiry and perception',table('Degree Sampling Exact/160 Mean_error',[(a,b,c,fmt(d))for a,b,c,d,_ in lab['laws']])+table('Vision Same/500 Shifted/500 Parameters',lab['vision'])+table('Periodic Probed/256 Reconstructed/256',[(b,c,d)for a,b,c,d in dis['probes']if a=='period']),
'''أربع مشاهدات لتقدير كثيرة حدود تكعيبية. فشل التعميم على الدرجة الرابعة. التوزيع الثابت للنقاط تجربة تصميم مبسطة. الاستكشاف التكيفي موثق في اختبار نقطة التغير. كشف النمط لا يعني إعادة بنائه.

في الصور استعملنا أرقاماً اصطناعية بسبعة مقاطع مرتبطة بتضمين PRIME. الانتقال الأفقي أضر بشدة. لا صور شخصية أو صوت. المعروض للبذرة الأولى.''',
'''Four probes fit a cubic. Quartics defeated extrapolation. Fixed spacing is a simple design control. Adaptive probing is separate in the change-point test. Detection and reconstruction differ.

Procedural seven-segment digits connect to PRIME embeddings. Horizontal shift sharply reduces accuracy. No personal images or audio. Seed 1801 shown.''')
pair('ضغط الحالة وتخصيص الحساب','State cost and allocation',table('Width Future_loss Now/700 Future/700 Train_ms J',[(a,b,c,d,timing(e),round(f,3))for a,b,c,d,e,f in dis['states']])+table('Scope Policy Correct Wrong False_route Brier Utility',[(r['bank'],r['arm'],r['correct'],r['wrong'],r['false'],round(r['brier'],4),round(r['utility'],3))for r in rs['budget-1801']['rows']]),
'''حالتان خطيتان مصطنعتان في متجه بطول 12. تكلفة العرض تُقارن بعد التدريب. المقارنة بين الأهداف ذات المعامل نفسه فقط. في الأسفل يتعلم الموجّه قيمة تشغيل المسار العددي. لكل توزيع 600 عملية و400 حالة رفض. عايرنا قيمة النجاح مقابل الخطأ والزمن وذاكرة الأوزان. تظهر الإحالات الخاطئة خارج التوزيع رغم الجودة القريبة.''',
'''Two synthetic linear targets in 12 features. Width cost assessed after fitting. Compare only within a common future weight. Below, a learned gain model prices numeric execution. Each split contains 600 operations and 400 refusals. Correctness trades against errors, time and weight storage. Novel wording still induces false activation.''')
idx=[('continuation','KV opt-in. Adaptive depth lost four successes.'),
('grow / dense','KL reduces forgetting. No updated generator passed.'),
('student / diagnosis','Error oversampling tested. No consistent edge.'),
('binding / track','Pointer needs explicit matching features.'),
('digits','Predetermined compositions only.'),
('lab / discovery','Rule interventions and future state probes only.'),
('core / student','Isolated gate retains 116 hits on this ledger.'),
('interactive','Consent, synthetic training, local opt-in trial.'),
('cached / metal','Request cache opt-in. FP16 blocked.'),
('lab / context','Bounded evidence. Positional extension failed.'),
('lab / world','Revisions need observations to correct dynamics.'),
('transfer / follow','Sensitive to paraphrases and role order.'),
('budget / evidence','OOD false activation persists.'),
('discovery / laws','Cubic fit failed quartics.'),
('student / mix9','Selective paths. No general multi-agent proof.'),
('follow / transfer','Embedding masks help new entities.'),
('core / digits','Two unsigned integers and six operators.'),
('lab / routes','Search ordering reduced visits, with compute overhead.'),
('discovery / probes','Sampling strategy matters. No free-form inquiry.'),
('student / follow','Equal steps. Learned curricula at equal time pending.'),
('student / ref','Teacher filtering did not beat matched labels.'),
('lab / vision','Synthetic glyph transfer weak. Audio pending.'),
('lab / world','64-step ring. No open-world planning.'),
('budget / core','Learned choice in the lab. Live tools stay explicit.'),
('parallel / loopback','Width 10 enabled, isolated token state.'),
('lab / evidence','Up to 1,000 structured records. No article synthesis.'),
('mix9 / random9','Offline 9B coupling. Live Synergy differs.')]
systems=[[v[0],v[1],*i]for v,i in zip(old['systems'],idx,strict=True)]
for i in range(0,27,9):
    pair('حالة المنظومات '+str(i+1)+'–'+str(i+9),'Systems '+str(i+1)+'–'+str(i+9),table('ID System Evidence Status',systems[i:i+9]),
    ['المشترك فعلياً هو جدول التضمين ومسارات تشغيل معزولة. تستعمل القدرات المدرّبة حالات مستقلة. لا يجري تحديث المولّد تلقائياً.','الذاكرة والتخطيط واختبار القوانين تجارب محكومة غير مدمجة في المحادثة العامة. تقيس كلفة الوحدات وحدودها.','الاختيار الآلي للأداة في المختبر استكشافي. لا تستدعي المحادثة المستقلة أي مرجع. لا توجد خدمات خارجية أو تدريب لمراجع Qwen.'][i//9],
    ['The embedding table and isolated execution paths are shared. Trained skills have separate states. No automatic generator update.','Memory, planning and law tests use controlled environments outside chat. They measure component cost and limits.','Learned tool choice remains exploratory. Independent conversations never invoke references. No external service or Qwen training.'][i//9])
legacy=[
('continuation','Reuse intermediate h instead of rerunning the first round. Four losses.'),
('discovery.geometry','Cosine neighbors over features, E or both. Operation ID only.'),
('scale','Target, byte and time budgets kept separate.'),
('discovery.inverse','Reverse 32 rank-one updates on a 20D ridge estimator.'),
('digits','Teach local digit transitions and test long compositions.'),
('budget','Compare learned gain and confidence under shift.'),
('discovery.sparsity','Top magnitude versus random masks. Dense kernels still used.'),
('binding','Gloss versus raw surface and rotated entity.'),
('parallel','Compare six batch widths with cancellation.'),
('student','Truncated SVD versus small student.'),
('lab.evidence','Full ties versus lossy reduction. No parallel speed claim.'),
('scale','Train-only cut at 1.7 seconds versus equal targets.'),
('discovery.probes','Piecewise linear recovery versus quadratic failure.'),
('discovery.probes','Fixed, scattered and adaptive samples on periodic changes.'),
('digits / binding','Finite operation transfer. No universal operator claim.'),
('lab.routes','Two-front versus fitted search ordering.'),
('lab.evidence','Retain all tied sources at maximum revision.'),
('grow-functional','Coefficient 3 instead of 2 and a projection control.'),
('binding / follow','Unseen names and verbs with and without definitions.'),
('binding / copy','Compare recurrent generation against explicit magnitude slot.')]
hyp=[[h[0],h[1],h[2],*e] for h,e in zip(old['hypotheses'],legacy,strict=True)]+[
['N15','Knowledge Conservation','min CE + 3 KL, lost = 0','grow','KL reduces losses without attaining zero.'],
['N16','Progressive Cognitive Expansion','ΔP = Pbranch − Pparent','dense / core','Close added parameter count, unequal compute and priors.'],
['N17','Dual-State Intelligence','p(y|z,lang,style)','copy / concept','Slot solves limited forms, extra scaffolding required.'],
['N18','Minimal Sufficient Thinking','L0 + αLf + .0144d','discovery.states','Compare widths for fixed α. Cost proxy only.'],
['N19','Semantic Binding Invariance','f(πx) = π f(x)','binding / follow','Identity transfer conditional on grammar, ordering fragile.'],
['N20','Neural Knowledge Consolidation','W = Ur Σr Vrᵀ','student','Rank eight preserves totals. Soft student weaker.'],
['N21','Marginal Intelligence Allocation','U = 2p − 1 − λt − μm','budget','Learned gain better in distribution. Wrong activations remain.'],
['N22','Internal Counterfactual Learning','Δ = f(do(s←−s)) − f(s)','copy','Signs and slots controlled. No general causal interpretation.']]
for a,b in [(0,6),(6,13),(13,20),(20,24),(24,28)]:
    pair('الفرضيات من '+hyp[a][0]+' إلى '+hyp[b-1][0],'Hypotheses '+hyp[a][0]+' to '+hyp[b-1][0],table('ID Hypothesis Expression Test Observation',[[e.replace('|','∣')for e in v]for v in hyp[a:b]]),
    'الصياغات السابقة محفوظة مع تعديلات التجربة في السجل. بعض الاختبارات تقيس جزءاً واحداً من الفرضية. لا يُستنتج السبق العلمي أو التعميم من هذه النماذج الصغيرة.',
    'Historical formulations and experimental changes are in the registry. Several tests isolate only part of a hypothesis. These probes establish neither priority nor broad validity.')
papers=[
('2403.08763','13 Mar 2024','Simple and Scalable Strategies to Continually Pre-train Large Language Models','Replay and schedule controls'),
('1606.04671','15 Jun 2016','Progressive Neural Networks','Frozen pathways'),
('2502.02737','04 Feb 2025','SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model','Data quality and scale'),
('2305.16264','25 May 2023','Scaling Data-Constrained Language Models','Exposure counting'),
('2305.07759','12 May 2023','TinyStories: How Small Can Language Models Be and Still Speak Coherent English?','Restricted-language evaluation'),
('1807.03819','10 Jul 2018','Universal Transformers','Recurrent depth'),
('2006.08381','15 Jun 2020','DreamCoder: Growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning','Reusable operations'),
('2312.00752','01 Dec 2023','Mamba: Linear-Time Sequence Modeling with Selective State Spaces','Future state-space control'),
('2601.18699','26 Jan 2026','Mechanistic Analysis of Catastrophic Forgetting in Large Language Models During Continual Fine-tuning','Representation versus behavior'),
('2604.19052','21 Apr 2026','Cell-Based Representation of Relational Binding in Language Models','Role binding'),
('2502.05171','07 Feb 2025','Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach','Additional passes'),
('2606.08644','07 Jun 2026','A retrieval conditioned rebinding circuit for dynamic entity tracking in large language models','Changing identity links')]
refs=[(links(i),date,title,'CC BY 4.0'if i in ['1606.04671','2502.02737','2312.00752','2604.19052','2606.08644']else 'arXiv nonexclusive',use)for i,date,title,use in papers]
for i in [0,6]:
    pair('الأدبيات ومنهج المقارنة '+str(1+i//6),'Research context '+str(1+i//6),table('Paper Submitted Title Article_rights Relevance',refs[i:i+6]),
    'بيانات الإيداع الأول من صفحات المقالات. الترخيص يخص النص ولا ينقل حق استخدام أوزان أو بيانات. استخدمناها لصياغة الضوابط والأفكار. لم ننسب للجهاز المحلي قياسات منشورة على أجهزة أخرى.',
    'Initial submission dates from article pages. Article rights confer no data or weight rights. These sources motivate controls and follow-ups. No performance figure transferred from other hardware.')
pair('تشغيل المحادثة والتعلّم','Local chat and learning',table('Mode Engine Boundary',[
('Independent','PRIME 2560','No external model'),('Independent + RX Tools','PRIME / declared tools','Local algorithms'),('Synergy','PRIME / tools / Qwen','Opt-in reference fallback'),('Reference','Qwen3-4B 4-bit','Local MLX'),('Research Lab','Core V2','Explicit approval per prompt'),('Learning Lab','25,568-parameter adapter','One isolated training run')])+table('Task Before After Zero Shuffle Old_changes Training_s',[(learn['goal'],learn['before'],learn['after'],learn['zero'],learn['shuffle'],sum(a!=b for a,b in zip(learn['old_before'],learn['old_after'])),fmt(learn['seconds']))]),
'''افتح http://localhost:8742 . يقدّم المختبر أمثلة للحساب. من القائمة الجانبية اختر تتبّع المكان أو ذاكرة التوليد أو وصف موضوع. نمط الوصف يستخدم اسماً محدداً وصيغة مألوفة.

اكتب «طور نفسك» لمقارنة مهارتين على 30 مثالاً لكل منهما، أو اختر even أو high. لا تبدأ الدورة إلا بموافقة. 200 خطوة في عملية محدودة مع إمكان الإيقاف. لا اعتماد تلقائي. اختبار الزوجية يستفيد من إظهار آخر خانة.''',
'''Open http://localhost:8742 . Choose the lab for arithmetic. The sidebar offers location tracking, generation cache and known-topic descriptions. The description task explicitly takes a subject and a familiar prompt.

The Arabic self-improvement command diagnoses two skills on 30 examples each. Confirm a single bounded, cancellable 200-step session. No automatic adoption. Parity exposes the final digit explicitly.''')
httpclosed=[z for r,z in zip(bank,http['bank'])if r['a']]
pair('حدود التحقق البرمجي','Integration evidence and failures',table('Check Observation',[('Python',tests),('Opt-in browser before final UI',len(preweb['checks'])),('Final browser',len(web['checks'])),('Remote requests in page',len(web['external'])),('HTTP auth and request checks',str(http['checks'])),('Live closed answers',sum(not z['abstained']for z in httpclosed)),('Live correct / 340',sum(z['hit']for z in httpclosed)),('Generation cancellation',str(read(P/'web-final/stream.json')['reusable']))]),
'''استجابت الواجهة المستقلة لجزء صغير جداً من الاستطلاع بسبب فحص المفردات. عند التحقق من المرجع أعاد «الزهرة» لسؤال متابعة عن اسم المشتري. نجاح فحص الواجهة لا يضمن صحة الإجابة. العزل على مستوى ملفات جلسة المتصفح، وقد تشترك تبويبات الملف نفسه في هوية الجلسة.

حُفظت ثلاثة إخفاقات تشغيل. تعارض اسم حقل التشخيص، ثم استيراد مفقود لمقيّم الحساب، ثم عكس ترتيب قيم مفكّك الجملة. أعيدت الاختبارات في مسارات جديدة.''',
'''Vocabulary filtering limits independent live coverage. The reference returned Venus in Arabic on a follow-up about Jupiter. Browser assertions measure integration rather than semantic accuracy. Cookie sessions can be shared by tabs in one profile.

Three execution failures remain logged. Duplicate diagnostic field, missing arithmetic evaluator import and reversed slot decoder unpacking. All rerun separately.''')
pair('شروط القرار والمسار التالي','Decision rules and next experiments',fig('Protected successes lost · lower is better',[(a,len(rs[a]['lost']))for a in ['grow-A-1801-25','grow-functional-1801-25','dense-1801','core-1801','voice-1801']],116),
'''لا مرشح عام معتمد. شرط الزيادة خمس نقاط مع صفر فقد يشمل DIRECT واللغات والمجالات. يلزم تصميم ثابت وتأكيد مستقل واختبار نهائي مستقل وحدّان سفليان موجبان وتكرار خارجي وفحص سلامة وكلفة وموافقة المالك.

الأولوية لبوابة تفرّق طلب الوصف عن طلب جديد للموضوع نفسه، ثم نقل فهم دور الكمية. لا نوصي بتكبير النموذج قبل ذلك. 20 ديسمبر هدف داخلي و25 ديسمبر موعد مبلّغ. لا توجد قواعد رسمية متاحة للحكم على الأهلية.''',
'''No general model promoted. Require at least five points, zero lost successes including DIRECT, domain and language safety, frozen design, separate confirmation and final banks, two positive lower bounds, independent replication, safety, cost and owner consent.

Prioritize intent discrimination on familiar subjects, then quantity roles. Defer larger models until these hold. December 20 is an internal target and December 25 a reported event. No official eligibility determination.''')
def section(*indices,lang='AR'):
    return '\n\n'.join(pages[lang][i-1]for i in indices)
assert len(pages['AR'])==42,len(pages['AR'])
env={lib:im.version(lib)for lib in ['torch','numpy','tokenizers','mlx','mlx-lm','pytest','safetensors']}
jobslist=[[k,v[0]['git'][:9],v[-1]['rc'],fmt(v[-1]['elapsed']),fmt(min(z['host_available_bytes']for z in v)/G),fmt(max(z['host_swap_used_bytes']for z in v)/G)]for k,v in jobs.items()]
wall=sum(v[-1]['elapsed']for v in jobs.values())
pair('كلفة التشغيل والاستئناف','Run cost and resumption',table('Measure Value',[('Recorded jobs',len(jobs)),('Sum of monitored process wall seconds',fmt(wall)),('Minimum sampled host available GiB',fmt(min(z['host_available_bytes']for v in jobs.values()for z in v)/G)),('Peak sampled system swap GiB',fmt(max(z['host_swap_used_bytes']for v in jobs.values()for z in v)/G)),('Checkpoint files',sum(p.suffix=='.pt'for p in runs)),('Evidence and code hashes',len(files)),('Curve points',len(curves)),('Benchmark rows',len(bench))]),
'''هذا المجموع للوظائف المراقبة فقط ويستثني إعداد التقارير والتفاعل والاختبارات المنفصلة. شُغلت الوظائف الحساسة للزمن بالتتابع. شاركت أعمال التحليل والكتابة الفترة نفسها. لم نقس طاقة الجهاز.

راجع RESUME.md لأوامر التشغيل وسجل بصمات الملفات. أُعيد بناء الموجّه وتطابقت أوزانه تماماً بما في ذلك أول خطوة بعد تحميل المحسن. بقية الحالات محفوظة بمستويات تحقق مختلفة.''',
'''The total covers monitored jobs only. It excludes reporting, interactive work and separate tests. Timed jobs were serialized while analysis and writing overlapped. Energy unmeasured.

RESUME.md lists commands and hash references. The rebuilt router matched exactly, including one step after optimizer restoration. Other artifacts have varying verification coverage.''')
openrows=[]
for k in labels:
    root={'core1801':'core-1801','limited1801':'transfer-1801'}.get(k,k)
    answer=read(P/root/('limited.json' if k=='limited1801'else 'answers.json'))
    strings=[a for a,r in zip(answer,bank)if not r['a']]
    assert len(strings)==24
    openrows.append([k,sum(bool(v.strip())for v in strings),len(set(strings)),median(map(len,strings)),sum('�'in v for v in strings),sum(bool(re.search(r'(.{4,}?)\\1\\1',v))for v in strings)])
pair('نوعية الرد المفتوح','Open generation diagnostics',table('Path Nonempty/24 Unique Median_chars UTF8_error Repeat',openrows),
    'اثنا عشر طلباً طويلاً واثنا عشر سؤالاً تعبيرياً. نرصد التكرار بعودة مقطع من أربعة محارف على الأقل ثلاث مرات متتالية. تقيس هذه المؤشرات سلامة النص فقط. لم نمنح علامات دلالية أو درجات على مجرد وجود كلمات متوقعة. سقف 32 رمزاً يحد من الحكم على طلبات الشرح الطويل.',
    'Twelve extended prompts and twelve creative requests. Repetition means a span of at least four characters appearing three times in succession. Surface diagnostics only. No keyword credit or semantic grade. The 32-token cap limits conclusions about extended answers.')
for lang in pages:
    (R/(lang+'.json')).write_text(json.dumps(pages[lang],ensure_ascii=False))
def markdown(z):
    def block(m):
        return table('Series Value',re.findall(r'<b>(.*?)</b>.*?<strong>(.*?)</strong>',m[0]))
    return re.sub(r'<figure .*?</figure>',block,z)
def write(n,s):md('RX-'+n+'.md',markdown(s))
sources='''## حدود ترخيص البيانات

- بيانات v1.8 مؤلفة محلياً أو مولدة بالبرامج المشار إليها في السجل. لا يُفترض ترخيص مفتوح ضمني. تخضع للمراجعة قبل إعادة التوزيع.
- corpus في v1.6 مصدر أمثلة المراجعة. سجل البصمات السابق في runtime/v16/HANDOVER. تحيات DIRECT حالات احتفاظ مألوفة من التدريب، وليست قياس تعميم.
- [Wikimedia](https://huggingface.co/datasets/wikimedia/wikipedia) عبر سجل v1.7 في runtime/v17/corpus/manifest.json. راجع صفحة كل مقالة والإسناد و[المشاركة بالمثل](https://creativecommons.org/licenses/by-sa/3.0/). لا تُعد الحزمة تصريحاً بإعادة توزيع النصوص أو اشتقاقاتها.
- ملفات Qwen المحلية مجمدة. تُستخدم الأحكام المطابقة فقط في تجربة التصفية. لا تشمل الحزمة نماذج المرجع أو نصوص المستخدم. لا خدمة خارجية.
- يمنع التداخل الحرفي مع استطلاع الإصدار السابق واختبار v1.8 في المسارات المدققة. تداخل القواعد والمفاهيم مقصود في بعض تجارب النقل المعلنة. لم يتحقق فصل شامل لكل مفهوم أو احتواء غير حرفي. لا تحويل لنتيجة تطوير إلى تأكيد.
'''
write('DATA-QUALITY-AND-LICENSES',section(5)+sources+table('File SHA256',[(Path(k).name,code(h))for k,h in files.items()if k.startswith('runtime/v18/data/')])+section(38,39))
write('GENESIS-EVOLUTION-ARCHITECTURE',section(8,9,14,15,16,23,26,40)+'''
## التفعيل عند الطلب

المولّد PRIME يربط جدول الإدخال بالمخرجات. 176 بُعداً وثلاث كتل بأربعة رؤوس تزار مرتين. في المسار الرقمي لا تعمل الكتل الست إذا اكتفى الموجّه بالخلية. جدول التضمين 135,520 معاملاً، تُقرأ منه فقط صفوف الرموز المطلوبة. تُحسب 57,991 معلمة توجيه وتُستعمل انتقالات مبنية من 46,109 معلمات عند التحميل. في حالة التراجع إلى PRIME تُستخدم أوزانه الكاملة مع كلفة التوجيه. الذواكر المكررة للقراءة لا تحسب كأوزان جديدة.

في الواجهة المستقلة يفحص التطبيق نطاق المفردات قبل التوليد. المختبر يفصل المحادثة عن تجربة السؤال الواحد، ويضيف قيوداً على الإدخال والأعداد السالبة والعشرية. لذا لا تُنقل درجة التجربة غير المتصلة إلى الواجهة. تنفصل وحدات التخطيط والتحقق والرؤية عن التوليد العام. لا توجد نواة واحدة مدرّبة على هذه الوظائف الثماني مجتمعة.
''')
write('SYSTEMS-STATUS',section(30,31,32))
write('MATHEMATICAL-FORMULATIONS',section(33,34,35,36,37)+'''
## تعريف المقاييس والتكاليف

دقة التطوير مجموع التطابقات مقسوماً على 340. التغطية نسبة الإجابات غير الفارغة. الدقة الشرطية تستخدم المجاب فقط. في السجل المحمي نقارن كل بت نجاح على حدة. عدد المفقودين هو مجموع حالات نجاح الأب وفشل المرشح. تعويض خسارة بمكسب لا يلغي الاعتراض.

N18 يقارن العرض d مقابل خطأين ثنائيين. معامل المستقبل إما صفر أو واحد. كلفة 0.0144d تقريب نظري يساوي 0.001×14d للعمليات زائد 0.0001×4d للبايتات، ويُقاس الزمن مستقلاً.

N21 يشغّل المرشح عندما يتجاوز 2p−1 مقدار 0.08 مضروباً في متوسط كلفة التنفيذ بوحدات 10 ميكروثانية زائد 0.05 مضروباً في حجم الخلية بالميبيبايت. لا يُحتسب كل حمل التوجيه ضمن هذه المنفعة. لا تُنقل العتبة إلى الاستخدام العام.

N22 التدخل على الإشارة يغيّر الهدف من v إلى −v. تدخل المقدار يحافظ على الإشارة ويضيف واحداً للقيمة المطلقة. الأسلوب يحافظ على المعنى. التصفير والخلط ضابطان. لا تفسير سببي شامل.
''')
write('ORIGINAL-DISCOVERY-REPORT',section(10,13,14,27,28,29,33,34,35,36,37)+table('Probe Delta Residual',[(r['name'],r['update_delta'],r['inverse'])for r in sub('discovery')])+table('Mask Nonzero Hits Lost',dis['sparsity'])+table('Kind Sampling Detected Rebuilt',dis['probes']))
write('KNOWLEDGE-RETENTION-REPORT',section(4,6,7,9,16)+table('Seed Near/90 Numerical/224 DIRECT/30',[(r['name'],sum(r['flags'][:90]),sum(r['flags'][90:314]),sum(r['flags'][314:]))for r in diag+sub('core')]))
write('ABLATION-STUDIES',section(9,10,11,12,13,14,15,16,29))
write('FAILURE-ANALYSIS',section(4,6,11,14,15,16,17,41,44)+'''
## حدود الاستدلال

لا تكشف الخسارة التدريبية النسيان بمفردها. لا تقيس مهمة الوصف معرفة جديدة خارج 24 مفهوماً، كما أن التحقق من السطر الأخير معرض لاختيار جواب من نص خاطئ. الأسئلة المفتوحة والشرح الطويل وتجارب كتابة برامج كاملة تحتاج تحكيماً مستقلاً. لم نُدخل مدخلات البنوك المقفلة أو أسرار المستخدم في الحزمة.

لم ننفذ توسعة المولّد العام بميزانيات 262,144 ثم مليون إلى عشرين مليون هدف، أو 50 و100 مليون معامل، أو تشغيل Linux/CUDA أو التعلم الصوتي أو ترحيل المرمز التشغيلي أو اتصالاً خارجياً مدفوعاً. لا ضمان للزمن على جهاز آخر. التطوير اللاحق يتطلب إعادة تأكيد مستقلة.
''')
write('EFFICIENCY-REPORT',section(18,19,20,21,22,23,24,25,26,43)+table('Job Commit Exit Seconds Available_min_GiB OS_swap_GiB',jobslist))
write('COMPETITION-READINESS',section(1,41,42)+'''
الحالة بحث محلي. لم نستلم قواعد المسابقة. يجب مراجعة السماح بالمراجع والأدوات ومنهج التحكيم ورخصة البيانات وشروط الأجهزة. افصل نتيجة PRIME ونتيجة النواة المركبة ونتيجة المسار الهجين عند أي عرض. لا تفتح التقييم المستقل قبل تجميد وصفة وحجم عينة ومقياس، ولا تُرسل مواد خاصة.
''')
plan='''# المرحلة التالية

البدء من النسخة المحلية المثبتة في RESUME.md. لا تُواصل أي مرشح فقد نجاحاً محمياً. كل تجربة في مجلد جديد مع تسجيل الأب والبذور وحدود الموارد.

1. أولوية عاجلة. عزل النية عن الموضوع. لكل مفهوم جديد أنشئ طلب تعريف وسعر ونفي واقتباس وسؤال سبب وتعارض. افصل عائلات الأفعال والمصادر، واحتفظ بمفاهيم جديدة فعلاً. قارن قاموس الاسم والموجّه المتعلم والامتناع عند كلفة متساوية. استهدف أقل من 2% تنشيط خاطئ و90% تغطية للمقبول بلا خسارة محمية. لا توسع عند فشل أي شرط.
2. قصير المدى. جودة اللغة والعمليات. درّب مؤشراً يختار دور الكمية قبل نوع العملية، مع أمثلة متقابلة تعكس الترتيب أو تنفي الطلب. قارن الحجب وحده وخلط البنية والجمع بينهما عند 480 تحديثاً ثم زمن ثابت. ارفض أي صيغة لا تتجاوز أفضل ضابط على قصص لا تشارك قوالب المصدر.
3. قصير المدى. استخرج كلفة الإجابة العامة من مرشّح ينتج نصوصاً كاملة على مهام برمجة صغيرة بمدخلات وفحوص تنفيذية محلية معزولة. اعتمد تحكيماً مستقلاً للعراقية والأسئلة المفتوحة. لا تمنح نقاطاً لمطابقة كلمة.
4. متوسط المدى. اختبر التقطير بعد فصل أثر انتقاء أمثلة المعلم. وازن حجم الموجب والسالب، وبدّل ترتيب الأمثلة دون تغيير الميزانية، وابدأ بالموجّه ذي الرتبة 8 ومقابل كثيف بالعدد والزمن نفسيهما. سجّل كلفة إنشاء الملصقات.
5. متوسط المدى. اختبر 256 و512 على تدريب سياقي متدرج مع ذاكرة ذات مصدر وتعارض. قارن استرجاع الإجابة الكاملة وقياس الموضع في كل ربع مع نموذج حالة انتقائية. أبقِ 128 افتراضياً.
6. طويل المدى. افحص سعة 3.5 أو 5.8 مليون عندما يتكرر مكسب حقيقي في الدقة، ثم 262,144 هدفاً في ذراع آمنة فقط. اختبر تسريع MLX على التوليد الكامل بعد مقارنة مخرجات وجلسات متعددة. لا تُفعّل FP16 أو الخروج المبكر قبل زوال الاختلافات الضارة.

### بوابة مسبقة مقترحة

سجّل قبل جمع التأكيد حدّ التحسن الأساسي 5 نقاط، عرّف العائلة كوحدة إعادة المعاينة، وقدّر حجم العينة بمحاكاة اقتران صحيحة تضعفها العلاقة داخل العائلة. اختر العدد قبل الاطلاع على الإجابات. تتطلب الترقية تأكيداً مستقلاً ونهائياً مستقلاً بحدين سفليين موجبين، وصفر خسارة محمية وسلامة المجالات والتكرار المستقل وموافقة المالك. لا حاجة لتخفيف الشروط من أجل موعد المسابقة.
'''
write('NEXT-DEVELOPMENT-PLAN',plan)

pins=[f for f in sorted(files)if f.endswith(('.pt','tok.json')) and ('2560.pt'in f or 'core-1801'in f or 'follow-mixed-1801'in f or 'concept-1801'in f or 'interactive/'in f or f.endswith('tok.json'))]
commands=[]
for k,v in jobs.items():
    if v[-1]['rc']:continue
    argv=v[0]['command']
    commands.append('.venv/bin/python scripts/rx_v18_common.py '+k[4:]+' '+argv[0].split('rx_v18_')[-1]+(' '+' '.join(argv[1:])if len(argv)>1 else ''))
def shell(text):return '\n\n'+q*3+'sh\n'+text+'\n'+q*3+'\n\n'
resume=f'''# RX GENESIS EVOLUTION · استئناف محلي

- مسار النسخة النشطة {code(Path.cwd())}
- الفرع {code(branch)} عند {code(head)}
- الأصل {code(git('rev-parse','safety/pre-v18-20261214'))}
- الوسم المحلي {code('safety/pre-v18-20261214')} والوسم الأسبق {code('safety/pre-v17-20261214')}
- نظام {platform.system()} {platform.release()} / {platform.machine()} / Python {platform.python_version()}
- أبقِ runtime/v11 إلى runtime/v18 ومجلد .venv وملفات النماذج المرجعية المحلية في مواضعها. الحزمة تقرير وأدلة مجمّعة لا تحتوي الأوزان أو الأجوبة المقفلة. لا تكفي نسخة GitHub القديمة لاستعادة هذا الفرع المحلي وحدها.

## التشغيل والتحقق
'''+shell('cd "'+str(Path.cwd())+'"\ngit status --short --branch\ngit rev-parse HEAD\n(cd runtime/v18/HANDOVER && shasum -a 256 -c SHA256SUMS.txt)\n.venv/bin/python -m pytest -q tests/test_evolution.py\n./RX-GENESIS-EVOLUTION-WEB.command')+'''
يستعمل المشغل 127.0.0.1:8742 ويطلب فتح المتصفح. لا تشغّل خادمين على المنفذ نفسه. أعد تشغيل الخدمة المحلية عند الحاجة مع الخيار --restart. اترك الوضع المستقل هو الافتراضي. المرجع 4B لا يُحمّل إلا عند الطلب. لا تلغ قفل Metal.

## نقاط الحفظ
'''+table('Path SHA256',[(code(f),code(files[f]))for f in pins])+'''
تشير files في RX-EXPERIMENT-REGISTRY.json إلى كل ملفات الأوزان والتتبّع المستخدمة مع بصماتها. المجلدات باسم التجربة تحت runtime/v18. حالة النموذج والمحسن والعشوائية في نفس ملف pt. لا تحمل ملفاً مجهولاً. استعمل weights_only=True وتحقق من البصمة أولاً.

- grow-*/last.pt وdense-*/dense.pt. حفظ opt وrng وstep. ترتيب النوافذ في order.json. توقفت الأذرع عند الفقد. لا تواصلها.
- scale-*/last.pt. model وopt وrng وsampler وconfig وبصمة المرمّز. تحقّق من ملف vocab قبل إعادة البناء. نتائج الوقت تتبع الجهاز.
- core-*/core.pt. مفاتيح router وrouter_opt وcell وcell_opt وnumeric وnumeric_opt وrng. حُفظت العشوائية بعد تدريب الخلايا، وليست استمراراً حرفياً لسلسلة اختيار دفعات الموجّه. اختبرنا فرعاً جديداً من الحالة المحفوظة وطابقنا تحديثه مع إعادة بناء مستقلة. راجع scripts/rx_v18_recheck.py.
- بقية الأوزان محفوظة لكل بذرة في binding وcopy وtrack وfollow وstudent وvoice وconcept وdiscovery وbudget. أسماء الحقول الفعلية أدناه. بعض الضوابط التحليلية مثل SVD تعاد حسابياً. لا ندعي إثبات استئناف جميع الأذرع.
- مجلد interactive يحتفظ بالمحوّل التجريبي. بعد إعادة التشغيل لا يصل إليه المستخدم تلقائياً. يحتاج أي اعتماد عملية منفصلة.

## فحص قابل للإعادة

نفّذ تسلسل إعادة الإنتاج فقط في نسخة محلية مستقلة لها مدخلات v1.1–v1.7 المطابقة ومجلد runtime/v18 فارغ. لا تستبدل هذا المجلد ولا تشغّل المهام المتزامنة مع نموذج مرجعي محمّل. حارس التشغيل يرفض تكرار اسم المهمة. أُسقطت استدعاءات التصحيح الفاشلة من التسلسل، وتبقى في سجل التجارب.
'''+shell('mkdir -p runtime/v18/HANDOVER runtime/v18/render\n'+'\n'.join(commands))+'''
لاسترجاع خطوة تجريبية واحدة بعد قراءة الأوزان والمحسن من النسخة الحالية، شغّل الآتي من الجذر. يفحص البصمة والنتيجة ولا يكتب وزناً ولا يغير النموذج الافتراضي. ابتداء أي تدريب جديد يحتاج مساراً منفصلاً ووصفة مسجلة.
'''+shell(""".venv/bin/python - <<'PY'
import sys
sys.path.insert(0,'scripts')
from rx_v18_math import *
m=frozen('prime')
p=P/'core-1801/core.pt'
assert sha(p)==read(P/'HANDOVER/RX-EXPERIMENT-REGISTRY.json')['files'][str(p)]
a=torch.load(p,map_location='cpu',weights_only=True)
net=Router()
net.load_state_dict(a['router'])
opt=torch.optim.AdamW(net.parameters(),lr=.008)
opt.load_state_dict(a['router_opt'])
data=trainrows()
x=inputs(m,data)
y=torch.tensor([r['op'] if r['op']>=0 else 6 for r in data])
torch.set_rng_state(a['rng'])
ix=torch.randint(len(y),(96,))
loss=F.cross_entropy(net(x[ix]),y[ix])
opt.zero_grad()
loss.backward()
opt.step()
assert abs(loss.item()-read(P/'replay/result.json')['next_loss'])<1e-7
print('verified one isolated step')
PY""")+table('Dependency Version',list(env.items()))
import torch
schemas={}
for p in runs:
    if p.suffix=='.pt'and P in p.parents:
        obj=torch.load(p,map_location='cpu',weights_only=True)
        schemas[str(p)]=sorted(obj.keys())
        del obj
resume+=table('Checkpoint Fields',[(code(p),', '.join(k))for p,k in schemas.items()])
md('RESUME.md',resume)
reg=dict(open_surface_stats=openrows,head=head,branch=branch,safety=git('rev-parse','safety/pre-v18-20261214'),date='2026-12-14',files=files,dependencies=env,systems=systems,hypotheses=hyp,legacy_systems=old['systems'],legacy_hypotheses=old['hypotheses'],source_papers=refs,runs=rs,schemas=schemas,learning=learn,
    jobs={k:dict(command=v[0]['command'],commit=v[0]['git'],seconds=v[-1]['elapsed'],rc=v[-1]['rc'],available_min=min(z['host_available_bytes']for z in v))for k,v in jobs.items()},
    paired={k:dict(hits=scores[k],n=340,blank=ab[k],ci95_pp_vs_parent=ci(k))for k in flags},
    mixed={k:read(P/k/'score.json')for k in ['mix9','random9']},reference={k:read(P/f'ref{k}.json')for k in ['4','9']},
    acceptance=dict(promoted=False,reference_in_independent=False,confirmation=False,final=False),tests=tests,
    interactive_checks=len(preweb['checks']),browser_final_checks=len(web['checks']),http_checks=http['checks'],http_correct=sum(v['hit']for v in httpclosed),http_answered=sum(not v['abstained']for v in httpclosed),simultaneous_matches=sum(z['matches']for z in http['trials']))
js('RX-EXPERIMENT-REGISTRY.json',reg)
md('REVOLUTION-X-V18-HANDOVER.md',markdown('# AI REVOLUTION-X · وثيقة تسليم البحث والتطوير\n\n'+section(*range(1,45))+'\n\n'+plan+'\n\n'+sources+'\n\n'+resume))
print('chapters',len(pages['AR']),'trials',len(rs),'curves',len(curves),'scores',len(bench),'checkpoints',len(schemas),'speed',speed)
print('paired',[(k,scores[k],ci(k))for k in [*labels,'random9']])
print('mixed over 9B',ci('mix9','ref9-pilot'))
