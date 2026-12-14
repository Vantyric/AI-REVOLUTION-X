from pathlib import Path
import json,csv,hashlib,statistics,collections,random,sys
P=Path('runtime/v19');H=P/'HANDOVER'
def get(p):return json.loads(Path(p).read_text())
def dump(f,a):f.write_text(json.dumps(a,ensure_ascii=False,indent=2))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def lines(f):return [json.loads(s) for s in f.read_text().splitlines()]
def doc(n,x):(H/(n+'.md')).write_text('# '+n+'\n\n'+x+'\n')
def table(cols,items):
 def row(a):return '| '+' | '.join(str(s).replace('|','&#124;')for s in a)+' |'
 return '\n'+row(cols)+'\n'+row(['---']*len(cols))+'\n'+'\n'.join(map(row,items))+'\n'
def bars(title,rows):
 return '<figure dir="ltr"><figcaption>'+title+'</figcaption>'+''.join(f'<div class="bar"><b>{name}</b><span><i style="width:{100*a/b:.2f}%"></i></span><strong>{a}/{b}</strong></div>'for name,a,b in rows)+'</figure>'
def out(n):return get(P/n/'result.json')
prior=get('runtime/v18/HANDOVER/RX-EXPERIMENT-REGISTRY.json')
old={k:prior[k]for k in ('hypotheses','systems','source_papers')}
old['source_papers'] += [[f'[{id}](https://arxiv.org/abs/{id})',year,title,'arXiv nonexclusive',use]for id,year,title,use in [('2203.15556','2022','Training Compute-Optimal Large Language Models','Measure size against data budget'),('1711.00350','2017','Generalization without Systematicity','Separate template and composition'),('1912.09713','2019','Measuring Compositional Generalization','Group by construction')]]
systems=table(['ID','System','v1.8 evidence','Historical limit'],old['systems'])
doc('RX-SYSTEMS-STATUS','These are research lines, not 27 deployed models. Historical results follow. Current executable tracks are character generation, intent, tool execution, bridge, isolated digit trial, optional reference and the protected lab benchmarks. No integration approval.\n\nهذه مسارات بحثية متفاوتة النضج. لا تعني القائمة تشغيل 27 منظومة.\n'+systems)
formula=table(['ID','Name','Form','Study','Finding'],old['hypotheses'])
doc('RX-MATHEMATICAL-FORMULATIONS','Historical H1–H6 and N1–N22. No novelty claim. New intervention B19 measures exact phrase accuracy at z versus its cyclic shift with z = softmax(g(question)), h₀ = Wz + embedding(language). Arithmetic answers are never used as decoder labels here.\n'+formula)
results=[r for f in sorted(P.glob('*/results.jsonl'))for r in lines(f)]
with (H/'RX-TRAINING-CURVES.csv').open('w')as f:
 w=csv.writer(f);w.writerow(['run','step','objective','active_targets','dev_nll','dev_exact','segment_seconds','peak_rss_bytes'])
 for p in sorted(P.glob('*/curve.json')):
    sub={r['step']:r for r in results if r['name']==p.parent.name}
    for i,l,n in get(p):
        r=sub.get(i,{});w.writerow([p.parent.name,i,l,n,*[r.get(k)for k in ('dev','hits','seconds','peak')]])
 for p in sorted(P.glob('bridge-*/result.json')):
    for i,l in enumerate(get(p)['curve'],1):w.writerow([p.parent.name,i,l,'','','','',''])
active=sum(r[2]for p in ('long','extended')for r in get(P/f'{p}-1901/curve.json'))
assert active==3465552
selection=get(P/'selected.json')
assert selection['hits']==16 and selection['step']==5120
bench=lines(P/'benchmark.jsonl')
assert [r['raw_exact']for r in bench]==[16,0,None]
raw=[dict(path=r['path'],pilot=r['pilot']['hits'],n=r['pilot']['n'],**{k:r[k]for k in ('old','lost','direct','story','seconds')})for key in ['language','final-language']for r in out(key)['rows']]
assert (raw[4]['old'],raw[4]['lost'],raw[4]['direct'],raw[4]['story'])==(80,50,11,0)
routed=out('routed')['rows']
gates=out('evaluation')['rows']
for g in gates:
 for r in g['results']:
    flags=r.pop('flags')
    if r['group']=='story':
        vals=[statistics.mean(flags[i::6])for i in range(6)]
        rand=random.Random(1901)
        z=sorted(statistics.mean(rand.choices(vals,k=6)) for _ in range(10000))
        r['construction_bootstrap95']=[z[249],z[9749]]
    if r['group']=='old':r['no_call']=r.pop('hits')
bridge=[out('bridge-'+str(s))for s in [1901,1913,1931]]
shield=[get(p)for p in sorted(P.glob('shield-*/result.json'))]
kv=out('continuation')['rows'];parallel=out('parallel');metal=out('metal')['rows']
queue=[]
for w in [1,2,4,8,10,16]:
 a=[r for r in parallel['rows']if r['w']==w]
 queue.append([w,round(statistics.median(r['rate']for r in a),2),*[round(1000*statistics.median(r[k][i]for r in a),1)for k in ('ttft','p')for i in (0,1)],sum(r['same']for r in a)])
refs=[]
sys.path.insert(0,'cognition')
from benchmark import challenge
v=[a for q,k,a in challenge()if k<6][:60]
for k in (4,9):
 for mode in ('routed','all'):
    key=f'comparison-{k}-{mode}'
    a=lines(P/key/'output.jsonl')
    assert len(set(r['id']for r in a))==len(a)
    good=sum(r['text'].strip()==v[int(r['id'])]for r in a)
    refs.append([k,mode,len(a),good+60-len(a),round(out(key)['seconds'],3),out(key)['peak']])
assert [r[3] for r in refs]==[43,3,60,50]
jobs={p.stem:lines(p)[-1]for p in sorted(P.glob('job-*.jsonl'))}
registry=dict(**old,scope='2026-12-14, experimental, no promotion',audit=out('audit')['results'],selected=selection,checkpoints=results,raw=raw,gate=gates,routed=routed,bridge=bridge,shield=shield,kv=kv,parallel=parallel,metal=metal,ref4=out('synergy-4'),reference=refs,probes=get(P/'probes.json'),jobs=jobs,hashes={str(p):sha(p)for p in Path('cognition').iterdir()if p.is_file()})
dump(H/'RX-EXPERIMENT-REGISTRY.json',registry)
with (H/'RX-CHAT-BENCHMARKS.csv').open('w')as f:
 w=csv.writer(f);w.writerow(['engine','bank','hits','n','meaning'])
 for r in raw:
    for k,n in [('pilot',340),('old',344),('story',240)]:w.writerow([r['path'],k,r[k],n,'raw exact'])
 for g in gates:
    for r in g['results']:
        if r['group']!='old':w.writerow([str(g['seed'])+'-'+r['mode'],r['group'],r['hits'],r['n'],'abstention'if r['group']=='negative'else 'calculator'])
 for k,m,n,h,*_ in refs:w.writerow([str(k)+m,'story-first60',h,60,'offline reference experiment'])
 for k,h in registry['probes'].items():w.writerow(['Cognition',k,h,20,'DSL or ticket'])

tr=table(['Run','Step','Params','Dev /29','NLL','s'],[[r['name'].split('-')[0]+' '+str(r['cfg'][1])+'·'+str(r['seed']),r['step'],r['params'],r['hits'],round(r['dev'],3),round(r['seconds'],1)]for r in results if r['step']>=512])
sc=table(['Arm','Width','Context','Mask','Step','Dev NLL'],[[r['cfg'][3],r['cfg'][1],r['cfg'][-1],r['loss'],r['step'],round(r['dev'],3)]for r in results if r['step']==(32 if r['params']>2000000 else 128)and r['seed']==1901])
gtable=table(['Seed','Story /240','95%*','False /160','PRIME+ /344'],[[g['seed'],g['results'][0]['hits'],'–'.join(f'{100*x:.0f}%'for x in g['results'][0]['construction_bootstrap95']),g['results'][3]['calls'],r['old']]for g,r in zip(gates,routed)])
stable=table(['Update','Stop','Old /344','Lost','DIRECT lost','Dev /29'],[[s['name'][7:]]+[s['trace'][-1][k]for k in ('step','old','lost','direct','new')]for s in shield])
btable=table(['Seed','State','Zero','Shift','Oracle'],[[b['seed']]+[z['match']for z in b['rows']]for b in bridge])
qtable=table(['Width','Req/s','First 50','First 95','End 50','End 95','Same /5'],queue)
ktable=table(['PRIME','s','Hits','Changed','Lost','First p95 ms','End p95 ms'],[[r['arm'],round(r['seconds'],3),r['hits'],r['differences'],r['lost'],round(1000*r['ttft'][1],2),round(1000*r['p'][1],2)]for r in kv])
rtable=table(['B','Policy','Calls','Exact /60','Batch s','Peak bytes'],refs)
mtable=table(['Backend','Agree /512','Max error','Median ms'],[[r['dev'],r['agree'],round(r['logit'],7),round(r['forward'][0]*1000,2) if 'forward'in r else '—']for r in metal])
papers=table(['Source','Year','Paper','Record license','Use'],old['source_papers'])
pages={'AR':[],'EN':[]}
def page(ar,en,aa,ee,extra=''):
 for k,title,body in [('AR',ar,aa),('EN',en,ee)]:pages[k].append('## '+title+'\n\n'+body+'\n\n'+extra)
page('حصيلة التجربة','Research decision','RX GENESIS COGNITION   /   1.9   ·   14 DEC 2026\n\nبقي PRIME ذو 1,092,966 معاملاً مرجع الاحتفاظ. أفضل مولّد من موادنا الأصلية وفق التطوير هو Cognition ببذرة 1901 وخطوة 5120. طابق 16 إجابة في صياغات لموضوعات معروفة. أخفق في جميع المسائل القصصية الجديدة. لا موافقة على استبدال المرجع.\n\nالصفوف أدناه تقارن النماذج على مجموعة واحدة من 344 حالة. التحسن في الصف الثالث مصدره التنفيذ الحسابي الصريح مع PRIME.','RX GENESIS COGNITION   /   1.9   ·   14 DEC 2026\n\nPRIME (1,092,966 parameters) remains the protected reference. Cognition seed 1901 step 5120 led development exact match among original public generators. It solved 16 familiar-topic paraphrases and no new arithmetic stories. No replacement qualified.\n\nThe three rows below use the same 344 regression items. The final row adds explicit integer execution to PRIME.',bars('Regression · exact',[('PRIME',116,344),('Cognition',80,344),('PRIME + tool',260,344)]))
page('الأوزان والتدريب','Training and selection','يتشارك المولّد جدول الحروف مع طبقة الإخراج. فيه 3 طبقات بعرض 176 وأربعة رؤوس ونافذة 256 و116 رمزاً مع الخاصة. عولج 10,485,760 موضعاً في 5120 خطوة. أسهم 3,465,552 هدفاً في الخسارة بعد قناع السؤال. الأزمنة تراكمية داخل كل مقطع. لم نكرر التمديد الأخير للبذرتين الأخريين.','Tied input and output, 3 blocks of width 176, four heads, 256 context and 116 symbols including specials. Of 10,485,760 packed positions, 3,465,552 contributed to answer loss. Times accumulate within each segment. Only seed 1901 was extended to 5120. Use the 2560 rows for a matched comparison. AdamW β=(0.9,0.98), peak 0.001, 12-step warmup, inverse-root decay beyond 256, norm clip 1.',tr)
page('اختبار الحجم','Architecture screens','لم تطابق أي بنية إجابة كاملة في هذه الفحوص. الميزانيات غير متساوية بين الأحجام، واختلف القناع. لا تسمح المقارنة بترتيب نهائي. كسب التمديد من 2560 إلى 5120 إجابة واحدة، ولم يظهر تعميم يبرر 20 مليون معامل أو نافذة 1024.','All rows here had zero exact answers. The largest models only received 32 steps. Loss masks and budgets differ, so this cannot rank scaling laws. The extra 2560 steps gained one dev answer and no story matches. The evidence did not justify 20M parameters, 20M supervised targets or a 1024 context.',sc)
page('التعميم والنية','Transfer and intent','ولّدنا 40 زوج أعداد لكل من ستة تراكيب قصصية بأسماء وعبارات مختلفة. أخطأ المولّد في 240/240. النتائج أدناه تخص المصنف مع الحاسبة. التفعيل الخاطئ في أربعة تراكيب سلبية يتجاوز حد 2%. النجمة لفاصل وصفي بإعادة سحب التراكيب 10,000 مرة. لا يمثل تكرار الأرقام تنوعاً لغوياً.','Six story constructions with 40 number pairs each. Raw generation scored 0/240. The table uses the optional classifier plus calculator. False calls on four negative constructions exceed the 2% ceiling. *Percentile intervals resample six construction means 10,000 times with seed 1901. These coarse intervals cannot certify generalization. Rotating operation labels within the ordered batch reduced exact story answers to zero for all seeds.',gtable)
page('اختبار الجسر','Intervening on the bridge','تعلمت وحدة GRU تحويل حالة العملية إلى عبارة قصيرة من ثلاث صيغ. الأعداد من 400. يؤدي تصفير الحالة أو تبديلها إلى تراجع واضح. تسمية العملية لا تحل المسألة. تستخدم المقارنة المثالية فئة صحيحة معطاة مسبقاً.','A 118,040-parameter joint model maps an eight-way state to a phrase via GRU, conditioned on one of three output styles. Exact phrases out of 400 include negative examples. Oracle supplies the correct operation. Zeroing or rotating the state hurts accuracy. This shows dependence on state, not planning or numeric computation. AdamW 0.009, batch 64, 400 steps.',btable)
page('الاحتفاظ والمعرفة','Continual adaptation','في اختبار الانحدار فقد المولّد الجديد 50 نجاحاً محمياً منها 11 مباشرة. الجدول لتحديثات منفصلة للمرجع ومقارنة بنموذج نثر سابق مختلف. توقف كل ذراع عند أول خسارة مرصودة أو 32 خطوة. لم تحقق أي ذراع مكسباً في الصياغات الـ29.','The new generator lost 50 prior successes including 11 DIRECT. Below, separate updates to PRIME stop at the first observed loss or step 32. Prose starts from a different historical checkpoint and its gap cannot be attributed to one step. Rank 8 preserved the reference but gained nothing on dev. The 344 items include known greetings, so retention is not blind transfer.',stable)
page('البرمجة والذاكرة','Code, context and language','لم ينجح أي تعبير من عشرين في تقييم محلي مقيد. وكان استرجاع رقم تذكرة صفراً من عشرين عند كل موضع. في أسئلة الإصدار السابق كانت النتيجة 0/340. تعمل الواجهة بثلاث لغات لكن الرد العراقي على التحية كان غير مترابط. لم يراجع محكم بشري مستقل الإجابات المفتوحة.','Zero of 20 requested linear expressions passed a restricted arithmetic interpreter in a separate isolated Python process. Ticket recall scored 0/20 at each of three placements. The earlier pilot had 0/340 closed matches across science, reasoning, code, planning and related families. The 24 open or long items lack independent human review. Iraqi greeting output was incoherent despite successful transport.',bars('Exact matches',[('Selection',16,29),('Pilot',0,340),('Stories',0,240),('Ticket',0,60),('Code',0,20)]))
page('الكفاءة','Decoding efficiency','أعيد تشغيل PRIME على المجموعة نفسها. حافظ التخزين المؤقت على الإجابات وسرّع التنفيذ 2.06 مرة في هذا القياس. خسر الخروج التكيفي أربع إجابات سابقة. التوافق العددي على 512 موضعاً لا يضمن تطابق محادثات كاملة.','PRIME, one sequential pass per policy. KV achieved 2.06× on this run with identical decoded strings. Adaptive approaches lost four previous hits. Accelerator parity covers only 512 next-token decisions. FP16 was excluded. These measurements do not describe the public character server.',ktable+'\n'+mtable)
page('التزامن','Concurrent scheduling','خمس جولات لكل عرض و30 طلباً لكل جولة. الأرقام بالمللي ثانية وتمثل وسيط مئينات الجولات. إلغاء طلب أبقى نتائج 29 طلباً آخر مطابقة. خادم العرض يقبل طلب تنفيذ واحداً في اللحظة الواحدة.','Five randomized rounds per width with 30 simultaneous requests. Times in ms are medians of per-round percentiles. One cancellation left 29 other answers unchanged. This measures the PRIME scheduler. The demonstration server serializes computation and returns busy on contention.',qtable)
page('التعاون المحلي','Local reference experiments','أول 60 مسألة من بنك القصص. أجابت الأداة عن 40 وأحالت 20. خضعت الإجابات لمطابقة رقمية نصية صارمة. تجاوزت تجربة 9B حد ذاكرة العملية عند تسجيل النتيجة فرفضت، والأرقام منها مستخرجة من سجلات الدفعات فقط.','First 60 stories, strict stripped text, 24-token cap, width 8. The calculator handled 40 correctly. Reference-only output with extra text fails. 4B verification/load/unload took 0.842/0.474/0.079 s, routing 0.003 s. The 9B run failed the final 3 GiB process guard at 5,919,227,904 bytes. Only completed batch logs are shown. No 9B approval or cold total. No external requests or teacher updates.',rtable)
page('حدود الإصدار والاستئناف','Release boundary and replication','بيانات التدريب 1801 زوج أصلي ومجموعة التطوير 29 زوجاً. لم نفتح مصارف التأكيد. بقيت فرضيات الذاكرة الانتقائية والتخطيط العام والمقارنة المتكافئة للمرمزات دون حسم. نجح تكرار أربع خطوات مع حفظ حالة المحسّن والعشوائية. اختُبرت واجهة محلية، ولا يوجد إثبات لأهلية مسابقة.','1,801 authored pairs and 29 development pairs. No sealed confirmation or positive lower bound. Selective memory, matched tokenizer scaling and general planning remain unresolved. Four-step replay matched optimizer and RNG. Browser smoke included isolated digit learning from 126 to 180 of 180 on repeated final-digit categories, with three generation checks unchanged. No competition eligibility claim.','\n    ./install-cognition.sh\n    .venv/bin/python cognition/benchmark.py\n    .venv/bin/python cognition/probe.py\n    .venv/bin/python cognition/replay.py replay-test\n\nRX-EXPERIMENT-REGISTRY.json · RX-TRAINING-CURVES.csv · RX-SYSTEMS-STATUS.md')
for lang,parts in pages.items():dump(P/'render'/(lang+'.json'),parts)

ar=pages['AR'];en=pages['EN']
def sections(*ids):return '\n\n'.join(pages[k][i] for i in ids for k in ('AR','EN'))
doc('RX-GENESIS-COGNITION-ARCHITECTURE',sections(1,2,4)+'\n\nThe shared operation classifier uses normalized CRC32 character n-grams (2–5) with digits hidden, a 2048→48→8 MLP and a 0.8 gate. The public decoder is separate. No persistent entity state or verified long-range memory.')
doc('RX-ORIGINAL-DISCOVERY-REPORT',sections(4)+'\n\nB19 is a controlled engineering test of state use. The learned decoder and intent loss share a pathway. Copying a gold label would trivially solve the phrase task. No scientific priority is claimed.\n'+papers)
doc('RX-GENERALIZATION-REPORT',sections(3,6))
doc('RX-KNOWLEDGE-RETENTION-REPORT',sections(5)+'\n'+table(['Checkpoint','Old','Lost','DIRECT lost'],[[r['path'],r['old'],r['lost'],r['direct']]for r in raw]))
doc('RX-ABLATION-STUDIES',sections(2,4,5))
doc('RX-EFFICIENCY-REPORT',sections(7,8,9))
doc('RX-FAILURE-ANALYSIS',sections(3,5,6,9))
doc('RX-COMPETITION-READINESS','Experimental demonstration only. No official criteria or independent adjudication. No deployment or qualification claim.\n\nنسخة عرض بحثية. لا توجد شهادة أهلية.\n'+sections(10))
doc('RX-NEXT-DEVELOPMENT-PLAN','Owner development is closed. For independent replication, first rerun benchmark and replay. Build new human-written groups for negation, entity binding and unseen operations. Freeze training before independent confirmation. Reject if false calls ≥2%, coverage <90%, any protected loss, gain <5 percentage points, or nonpositive paired lower bound on either locked stage. Require replication and owner approval for operational changes.\n\nهذه اقتراحات للباحثين فقط. لا تبدأ دورة تلقائية. الأولوية لعلاج النفي وربط الكميات قبل توسيع الحجم.')
rows=get('cognition/train.json');dev=get('cognition/dev.json')
assert len(set(map(tuple,rows)))==len(rows)==1801 and not set(map(tuple,rows))&set(map(tuple,dev))
doc('RX-DATA-QUALITY-AND-LICENSES',f"""MIT for authored data and original exports only. No reference completions, private conversations or third-party dumps used to train them. Synthetic sources are selected in scripts/rx_v19_train.py. Training has {len(set(q for q,a in rows))} distinct question strings and {len(set(a for q,a in rows))} distinct answers. Development shares {len(set(q for q,a in rows)&set(q for q,a in dev))} exact questions and {len(set(a for q,a in rows)&set(a for q,a in dev))} exact response strings with training. No identical pair. The character inventory comes from training only. Repeating 81 and 9 is deliberate in the router because digits collapse to one marker. Repetition inflates nominal sample size. Literature links describe inspiration, not permission to redistribute third-party data.

البيانات صناعية محدودة. راجع سجل البصمات قبل إعادة الاستخدام. تراخيص الأوراق تخص النسخ المشار إليها وحدها.
"""+papers)
doc('RESUME',sections(10)+"""
Repository tag v1.9-final. Run from a clean source checkout. See REPRODUCIBILITY.md for the full CPU schedule. The public .pt files hold inference state only. Use a new directory for resume. The owner can instead use a verified recovery tree and its training checkpoint.

    .venv/bin/python cognition/train.py continuation 10485760 runtime/v19/long-1901/2560.pt
    .venv/bin/python cognition/bridge.py bridge-out 1901

Do not promote the output. Private historical jobs require separate data and path configuration. No automatic continuation is scheduled.""")
doc('REVOLUTION-X-V19-HANDOVER','\n\n'.join(ar)+'\n\n'+systems+'\n\n'+formula+'\n\n'+papers+'\n\nتفاصيل البذور والتجارب السلبية في RX-EXPERIMENT-REGISTRY.json. جرّب أوامر RESUME.md في نسخة منفصلة. ترخيص MIT لا يشمل المراجع الخارجية. لا يوجد تحكيم بشري مستقل ولا اعتماد تشغيلي.\n')

