"""Generate bilingual measured reports from the frozen v0.9 ledger."""
import json
from pathlib import Path

def read(path):return json.loads(Path(path).read_text())
def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join('---' for _ in headers)+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
def main():
    root=Path('docs');ledger=read(root/'measurements/v09/registry.json');selection=read('reports/v09/selection.json')
    assert selection['chosen'] is None,'This failure-analysis report requires revising if a candidate passed.'
    base=read('reports/v09/base-development-scored.json');old=read('reports/v08/base-development.json')
    names=['arabic-instruction','arabic-math','code-trace','iraqi-comprehension','logic','python-code']
    labels=['Instructions','Math','Trace','Iraqi','Logic','Code']
    rows=[['Untouched base',*[(str(base['domains'][k]['correct'])+'/16') for k in names], '74/96','48/88','Reference']]
    details=[]
    for c in selection['comparisons']:
        stem=Path(c['report']).stem.removesuffix('-development');p=c['primary'];g=c['regression']
        total=sum(v['candidate'] for v in p['domains'].values());ret=sum(v['candidate'] for v in g['domains'].values())
        losses=', '.join(f"{k}: {v['base']}→{v['candidate']}" for k,v in g['domains'].items() if v['candidate']<v['base'])
        rows.append([stem,*[str(p['domains'][k]['candidate'])+'/16' for k in names],f'{total}/96',f'{ret}/88','Rejected'])
        details.append([stem,f"{100*p['gain']:+.2f}",f"[{100*p['grouped_ci95'][0]:.2f}, {100*p['grouped_ci95'][1]:.2f}]",losses or 'None'])
    scores=table(['Checkpoint',*labels,'Primary','Retained','Decision'],rows)
    gates=table(['Checkpoint','Primary delta (pp)','Descriptive 95% grouped CI (pp)','Protected losses'],details)
    resource_rows=[]
    for run in ledger['runs']:
        resource_rows.append([run['id'],run['config']['seed'],run['last_optimizer_step'],run['trainable_parameters'],run['consumed_training_tokens'],
            f"{run['adapter_delta_l2']:.6f}",f"{run['base_validation_nll']:.4f}→{run['final_validation_nll']:.4f}",
            f"{run['wall_seconds']:.2f}",f"{run['peak_mlx_bytes']/1e9:.3f}",f"{run['min_host_available_bytes']/1e9:.3f}",run['resource_peaks']['host_swap_used_bytes']])
    resources=table(['Run','Seed','Updates','Trainable','Sequence tokens','Adapter L2','Validation NLL','Wall s','Peak MLX GB','Min reclaimable GB','Swap bytes'],resource_rows)
    full=read('reports/v09/scratch-full-test.json');scratch=read('reports/v09/scratch.json');scale=read('reports/v09/scratch-scale.json')
    scrows=[]
    for r in full['runs']:
        original=next(x for x in scratch['runs'] if x['architecture']==r['architecture'] and x['seed']==r['seed'])
        scrows.append([r['architecture'],r['seed'],original['parameters'],original['sequence_tokens'],f"{r['correct']}/{r['n']}",f"{100*r['correct']/r['n']:.2f}",f"{original['seconds']:.3f}"])
    scratch_table=table(['Architecture/objective','Seed','Parameters','Sequence tokens','All held-out','%','Original run seconds'],scrows)
    scale_rows=[]
    for r in scale['runs']:
        scale_rows.append([r['width'],r['seed'],117504 if r['width']==64 else 942336,
            f"{r['confirmation']['correct']}/{r['confirmation']['n']}",f"{100*r['confirmation']['correct']/r['confirmation']['n']:.2f}",
            f"{r['training_and_validation_seconds']:.3f}" if 'training_and_validation_seconds' in r else 'Original frozen checkpoint'])
    scale_table=table(['Width','Seed','Parameters','Fresh confirmation','%','Train/validation s'],scale_rows)
    public_rows=[]
    for name in ('base','nine'):
        r=read(f'reports/v09/public-{name}.json')
        public_rows.append(['Qwen3-4B' if name=='base' else 'Qwen3.5-9B',r['domains']['math500-integer-slice']['correct'],r['domains']['humaneval-supported-slice']['correct'],
            f"{r['generation_seconds']:.2f}",f"{r['peak_mlx_bytes']/1e9:.3f}",r['budget_exhausted']])
    public_table=table(['Foundation','MATH /14','HumanEval /12','Generation s','Peak MLX GB','Budget exhausted /26'],public_rows)
    native=read('reports/v09/native-float32.json')
    cache_table=table(['Prefix tokens','Requests','Native TTFT s','FP32 TTFT s','FP32 cache TTFT s','Native total s','FP32 cache total s','Cache setup s','Cache MB'],[
        [r['prefix_tokens'],r['n'],f"{r['native_ttft_median']:.4f}",f"{r['float32_ttft_median']:.4f}",f"{r['cached_ttft_median']:.4f}",f"{r['native_total_median']:.4f}",f"{r['cached_total_median']:.4f}",f"{r['cache_setup_seconds']:.4f}",f"{r['cache_bytes']/1e6:.1f}"] for r in native['groups']])
    format_audit=read('reports/v09/posthoc-format-audit.json')
    format_table=table(['Checkpoint','Verified code/JSON wrapper recoveries'],[[Path(r['report']).stem,len(r['verified_wrapper_recoveries'])] for r in format_audit['runs']])
    en=f'''# REVOLUTION-X v0.9 — measured research report

Date: 27 November 2026. Hardware: M4 Pro, 24 GiB unified memory. Local-only
research. The starting v0.8 commit is `caf7fee83c1aad41c1535c3f3525df8300af9ff2`,
protected by `safety/pre-v09-caf7fee`. Older `bdeb0ca` remains recoverable.

## Outcome and evidence scope

Seven actual Qwen LoRA runs produced ten graded research checkpoints, with two
seeds for the initial recipe. A separate two-update launcher smoke gives eight
runs / eleven checkpoints and **802 executed optimizer updates** in the ledger.
Every trained run has changed adapter tensors, SHA-256, nonzero L2 and induced
weight-update norms. No foundation weight file changed. **No Qwen adapter passed**
the fixed development gates. The operational model remains the unchanged base.
Best exposed primary score was **78/96 vs 74/96**, but old trace correctness fell
from **15/16 to 12/16** and its grouped 95% gain interval included zero. New
534-case confirmation and 529-case final splits were not generated against a
model; their payloads remain sealed. No accepted general intelligence gain is
claimed. No result from tools, repaired scoring or software tests is counted as
weight intelligence.

There is a narrower positive weight-learning result in independent Scratch:
answer-token-only training improves finite two-digit-addition generalization in
both seeds at the same model/sample plan. A small decoder also outperformed a
near-1M decoder on 391 new pairs under a fixed-token recipe. These are addition
results, not language, architectural novelty or broad reasoning claims.

## Data and implementation repairs

Selected data-v2: **4,107 train / 79 validation / 267 development** cases; a fixed
96-case pilot samples 16 per domain. Training contains 3,000 GSM8K, 320 Arabic
math, 320 trace, 92 Python code, 80 instruction, 80 logic, 187 Iraqi contexts,
and 14 each CALC/DIRECT. Checked targets include rational arithmetic annotations,
independent formulas and executable boundary assertions. Sources: GSM8K MIT,
reused MBPP CC BY 4.0, authored examples MIT. Every selected source and payload
has a recorded digest. The 5,000-row target was not filled with extra repetitions.
20k/50k expansion was not attempted after poor quality/retention results.

Literal Unicode line separators in valid GSM8K JSON strings broke `splitlines()`
record parsing. A new LF-record reader fixes ingestion without changing historical
v0.8 code. All 4,107 training prefixes match official non-thinking inference;
control-tag injection count is zero. The preserved restricted renderer excludes
a redundant empty-think wrapper inserted by the native full-assistant template.
Assistant-only target masking and padding exclusion remain tested.

Initial primary code scoring falsely gave 0/16 because the inherited AST subset
rejected valid small powers, inert annotations and local set mutation. Bounded
extensions plus adversarial rejection tests repaired this **before training**.
Unchanged base generations then score 16/16. This **0→16 change is a grader fix**.
Old retention still uses its frozen v0.8 grader, so the two score families are
not interchangeable. The code pilot is at a baseline ceiling; it cannot show a
code gain for this base. Future harder tasks need a fresh protocol, not a changed
score for these experiments.

Limitations: 3,172 rows labelled English / 935 Arabic; domain sampling does not
prove 50/50 language balance. Lexical/canonical deduplication is implemented,
general semantic embedding deduplication is not. Some held-out expression
families and dialect lexemes are shared across new scenarios. Synthetic labels
lack native-speaker review, and explanation prose is not comprehensively proven.
The sampler visits a small balanced subset with replacement: initial seed 909
has 320 microbatches, 241 distinct training rows and 40,000 sequence tokens;
seed 910 has 240 distinct rows and 39,597 tokens. No full epoch is claimed.

## Controlled Qwen trials and fixed rejection decisions

All scores below use no tools, official inference prompts, greedy generation,
primary general output limit 512 and unchanged old retention limit 1,024. JSON
and exact requests have lower fixed limits. Each checkpoint is paired with the
same baseline cases. Old baseline retention domains are math 16/16, trace15/16,
instructions0/16, CALC0/6, logic0/15, DIRECT7/7, Iraqi7/8 and code3/4.

{scores}

The fixed acceptance rule requires >=5 percentage-point primary gain, no primary
domain loss, no old domain loss and zero individual DIRECT losses. Confirmation
then requires a positive lower 95% paired group-bootstrap bound and no domain
regression; final requires the same. No gates were relaxed after results.
The following exposed-development intervals use 10,000 group resamples and are
**descriptive after adaptive experiments**, not independent confirmation.

{gates}

The initial all-linear SFT recipe uses rank8, direct scale8, final four layers,
1e-5 cosine learning rate, AdamW, clip1, accumulation2, zero dropout, sequence512
and prompt-bin KL0.2. The correction arm replaces generic trace rationales with
executed intermediate values and task-specific contracts; this is a composite
data-quality intervention. Hard replay replaces half of microbatches by 17
qualified full base responses. Q/V changes only target modules. Sign balancing
changes 160 of 320 training traces and independently recomputes proofs/finals.
Soft replay replaces hard replay CE with base top-32+residual KL at every assistant
position, retaining the same data, seed, ratio and all-linear modules.

Later recipes stop first at80 on the planned160 cosine schedule. They resume
only under the preregistered continuation rule, and replicate only after a
passing recipe. All later four controls failed continuation due to domain loss
or total degradation, so they were not blindly extended to160 or seed910.
They consumed320 of the conditional640-update ceiling. Initial and corrected
SFT were measured at80/160; later early stops are quality decisions, not crashes.

Replay qualification used **training tasks only**: base18/36, Qwen3.5-9B teacher20/36.
Seventeen base responses passed supported final-answer/assertion checks and fit
512tokens; one correct longer response was rejected. Replay covers six domains
and lacks instructions/logic/CALC. The teacher is not uniformly stronger; teacher
outputs were not used in these replay arms. Full prose reliability is unverified.
Coarsened soft KL cannot observe redistribution within its residual bin, which
a dedicated test demonstrates. No full-vocabulary preservation claim follows.

## Actual weight updates and resources

{resources}

GB above means decimal bytes/1e9. Every principal run begins at validation NLL
3.4031, but even reductions to ~0.68 accompany serious generation losses.
Resource rows concern training, validation and setup, not separate subsequent
generation evaluation. Checkpoint seconds/token counts are in the registry CSV.
The largest training allocator peak was4.431GB for soft replay. All recorded
training swap peaks were zero; minimum reclaimable host estimate was9.166GB.
Allocator memory is not total unified memory. RSS/available estimates are
recorded separately, with admission/stop limits and a shared Metal lock. Reliable
Celsius/energy observations were unavailable; no macOS protection was disabled.

## Content versus formatting

After frozen selection only, explicit code/JSON wrapper removal was checked
with unchanged assertions and the OS-isolated worker. These diagnostics do not
change any primary score or rejection decision.

{format_table}

The best sign and soft controls have no recovered wrapper cases in this audit;
retention errors therefore cannot be explained away as simple code/JSON wrappers.
The Q/V arm also produced semantically wrong ordering/choice responses. Arbitrary
natural-language content correctness remains unmeasured by this narrow audit.

## Independent Scratch objectives and architecture

Canonical unordered addition pairs `0<=a<=b<=99` are hash-partitioned, avoiding
commuted-pair leakage. The old full/answer variants share initialization, the
same deterministic sample plan, 1,500 updates, batch32 and528,000 padded input
positions. Modern uses established RMSNorm/RoPE/GQA/SwiGLU/weight tying at115,008
parameters; the old decoder has117,504. This joint component change is not a
single-component ablation and is not a new architecture claim. GQA repeats keys
for computation; KV-storage savings were not measured.

{scratch_table}

Original testing used the first200 sorted held-out pairs, biasing first operands.
The all1,056 extension above is disclosed **post hoc**, using already frozen
1,500-step weights without new training/selection. Paired answer-only minus full
CE gain: seed909 **+7.10pp [4.64,9.56]**, seed910 **+12.59pp [10.61,14.68]**.
These intervals describe finite addition pairs, not optimizer-seed uncertainty.
The modern variant lost16.19pp and5.40pp vs old-full and was rejected.

Only after both old-answer seeds exceeded90% on the full test was near-1M scaling
admitted. Its391-pair confirmation excludes the100 validation pairs exposed
in initial monitoring and was frozen before the large-model result.

{scale_table}

Small minus large paired gain on391 pairs: seed909 **+13.30pp [9.21,17.39]**;
seed910 **+4.60pp [2.56,6.91]**. The width64 seed909 retraining exactly reproduced
all original final tensors on this CPU stack. The larger model uses~8times more
parameters and more FLOPs at equal tokens; its training/validation time was~10.60s
vs4.26s for the small reproduction. Timings are desktop observations, not controlled
energy/FLOP benchmarks. Larger5M+ scales were not automatically launched because
this task/recipe did not justify them. This track remains independent of Qwen.

## Public foundations and supported diagnostics

{public_table}

Both models total14/26, with opposite subject tradeoffs. The paired grouped
95% interval for 9B-minus-base is[-16.67,+14.29] percentage points. Per-domain
Wilson intervals are recorded in public-descriptive-statistics.json. Each request receives the
same1,024-token budget and no tools. MATH uses integer-answer cases from the MIT
OpenAI PRM800K MATH-500 split; HumanEval uses full-function prompts and references
admitted by the restricted worker, with12 supported functions. Canonical code
admission is model-independent. Licenses and corpus digests accompany evidence.
These are **modified local diagnostic slices**, not full official MATH/HumanEval
scores or a general9B-vs4B ranking. Upstream pretraining contamination is possible.
No trained candidate reached eligibility for expanded public/final evaluation.

v0.8 historical foundation slices remain preserved: Qwen3-4B scored42/48 GSM8K,
28/32 BBH,20/32 Arabic MMMLU,10/24 MBPP,19/20 IFEval (119/156). Qwen3.5-4B
scored42,4,22,5,18 respectively (91/156);9B scored43,25,24,11,20 (123/156).
Their protocol differs from the new26-case diagnostic. The larger model remains
a comparison/teacher resource; no base replacement was justified. New tokenizer
training was not needed: preserved v0.8 byte, byte-BPE512/768 and unigram768 all
had exact recorded round trips, but no demonstrated task-quality advantage over
bytes. Qwen's tokenizer was never replaced.

## Native precision and prefix-cache efficiency

Fresh48 requests span123/403/953/1,783-token prefixes. Native vsFloat32 token
sequences agree46/48; Float32 full vsFloat32 cache agree48/48. Both native and
Float32 are correct33/48; no correct case gained/lost. **Native equivalence fails**,
so the Float32/cache path is not enabled by default. Preserved v0.8 Float32/cache
240/240 agreement cannot be interpreted as native agreement.

{cache_table}

All timing entries are medians except one setup cost per prefix. Setup and cache
storage matter for reuse; first cold request may affect results. Native allocator
peak3.309GB vsFloat32-phase5.733GB includes cache allocations and is not an
isolated precision-memory comparison. Resource traces show zero swap. These are
system measurements, not improved model intelligence or faster native-safe serving.
Native median token decode rates span95.8–102.1 tokens/s across the four
prefix groups; Float32 spans82.2–92.6 and cached Float3282.3–92.9. These short-
output decode rates exclude prefill/first-token latency, so end-to-end/setup
costs above govern use. Per-request tokens and throughput traces are retained.

## Product, security, compatibility and preservation

- Installed0.9.0 wheel: **111 CPU tests passed,4 explicit Metal tests skipped**;
  a separate installed-wheel Metal session passed all4. Package24 Python/web
  files exactly match both source and installed bytes. Wheel SHA-256:
  `bb22b683839d0cf365f0fe097e1f00a251912d5841379c1ebf96dfcba620d326`.
- Normal launcher:2 actual LoRA updates, L2=0.0216398; legacy adapter files load.
  Eight easy QA cases: base8/8, tuned8/8. This validates integration, not quality.
- Real installed-wheel HTTP:health/UI/CSS/JS200, model math/code pass authored
  checks, explicit calculator returns19 with tool provenance, rate limit429,
  server closed. The Iraqi gloss request incorrectly denies a common phrase's
  Iraqi usage; human certification remains pending. This failure is preserved.
- Public code verifier adds macOS sandbox denial of personal-path reads, writes,
  network, forks and Mach lookup to AST/timeout limits. Trusted read/write/network
  probes are blocked while an admitted function works. An initial deny-default
  profile failed to launch and is recorded. This is not a VM or arbitrary-code
  security guarantee. Historical scorers retain their frozen rules.
- Real research MLX adapter export has56 tensors with bit-exact transpose round
  trips. Tiny random CPU Qwen3 + actual PEFT0.22 loader reproduces the expected
  projection update to max absolute error4.47e-08. It proves names/orientation/
  scale format, **not full4B Linux/CUDA, floating/quantized equivalence or quality**.
- Full Linux/CUDA and Windows execution are unexecuted. CUDA acceptance files,
  pins and existing Docker/CI are prepared; CPU admission is correctly rejected
  when CUDA is required. No external host is available, as deferred by the owner.
  GitHub Actions was prepared, not remotely executed.
- Preservation verification matched **516 prior artifacts and4 foundation shards**.
  No prior adapter/dataset was removed. No public upload, paid service, root or
  local deletion was performed. No remote repository or public website is claimed.

## v0.8 comparison and remaining work

v0.8 fresh development was48/88 with different tasks; its best protected50/88
was unaccepted. v0.9 reuses those88 only for retention and adds a new96-case pilot;
74/96 cannot be compared numerically with48/88 as a version intelligence gain.
Training rows expanded1,044→4,107. Software verification expanded104→111 CPU
passes; this is engineering coverage, not model accuracy. The v0.8 Scratch chat-
like NLL experiment scored0/100 additions; new addition-only training is a different
controlled task, not a direct version-wide capability comparison.

Unexecuted directions include semantic-embedding deduplication, native Iraqi
review, broader independent code/debugging data, general reasoning Scratch,
5M–50M scaling, recurrent/MoE experiments, DPO/RL/adapter composition in this
version, new RAG/planning/context modules, speculative decoding, dynamic batching,
new quantization kernels, full benchmarks, full Linux/CUDA and public hosting.
Existing v0.8 preference/teacher/tokenizer/system work is retained, not silently
relabelled as newly executed. Prioritize broader verified data and replay coverage
before expanding optimizer steps; preserve all gates and generate a fresh study
protocol if the exposed pilot's ceiling/adaptation makes it inadequate.

The local delivery includes source, experimental weights with optimizer/RNG,
evidence, wheel, this bilingual report, plots/CSV and SHA-256 manifests. Foundation
weights are referenced by pinned revisions/digests rather than duplicated. Keep
sealed splits with the owner. Final commit and archive hashes are in the receipt.
Publication and external deployment require the owner's approval and host checks.

## Related primary sources

- [GQA](https://arxiv.org/abs/2305.13245)
- [RoFormer / RoPE](https://arxiv.org/abs/2104.09864)
- [HumanEval source and license](https://github.com/openai/human-eval)
- [PRM800K split and MIT license](https://github.com/openai/prm800k)
- [PEFT checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint)

![Measured quality and compute](measurements/v09/quality-compute.png)
'''
    ar=f'''# تقرير REVOLUTION-X v0.9 — النتائج المقاسة

التاريخ:27 تشرين الثاني2026. الجهاز:M4 Pro بذاكرة موحدة24GiB.
نقطة بدء v0.8 هي `caf7fee83c1aad41c1535c3f3525df8300af9ff2`،
وحُفظت بالوسم `safety/pre-v09-caf7fee` مع بقاء `bdeb0ca`.

## النتيجة والقرار

نُفذت سبع تجارب LoRA فعلية، وأُجري تقييم عشرة Checkpoints؛ للتجربة الأولى
بذرتان909 و910. يضاف اختبار تشغيل معتاد بخطوتين، فيصبح سجل الهندسة ثماني
تشغيلات وأحد عشر Checkpoint و**802 تحديث محسّن فعلياً**.
تغيرت الأوزان المتدربة ببصمات ومعيارL2 موثقين، وبقيت ملفات الأساس مطابقة.
**لم يجتز أي Adapter بوابات القبول**؛ لذلك بقي Qwen3-4B الأساسي معتمداً.
أفضل نتيجة تطوير مكشوفة بلغت78/96 مقابل74/96، لكنها خفضت التتبّع القديم
من15/16 إلى12/16، وفاصل الثقة شمل الصفر. لم تُفتح مجموعتا التأكيد534
والاختبار النهائي529 لتوليد إجابات نموذج؛ ولم تُخفّف شروط القبول.

يوجد تحسن محدود مثبت في أوزان Scratch لمهمة جمع عددين من خانتين، عند
حساب الخسارة على رموز الإجابة. وهو تعلم متخصص، ولا يثبت ذكاءً عاماً أو
تفوقاً لغوياً أو ابتكاراً معمارياً. إصلاح المقيم ونجاح البرمجيات وتسريع
الكاش نتائج منفصلة عن الذكاء المكتسب من الأوزان.

## البيانات والإصلاحات

النسخة المختارة تضم4107 تدريباً و79 تحققاً و267 تطويراً، منها عينة ثابتة
96 حالة بستة مجالات. التدريب:3000 GSM8K إنجليزية،320 رياضيات عربية،320
تتبّع برنامج،92 برمجة،80 تعليمات،80 منطق،187 سياقاً عراقياً،14CALC و14DIRECT.
تحققت حسابات كسرية وصيغ مستقلة واختبارات حدود للبرامج. تراخيص GSM8K وبياناتنا
المؤلفةMIT؛ تبقى أمثلة MBPP المنقولةCC BY4.0 مع نسبتها إلى مصدرها.
لم تُملأ حصة5000 بتكرارات إضافية، ولم يُطلق توسع20k/50k بعد نتائج التراجع.

أصلحنا تقطيع JSONL عند وجود U+2028/U+2029/U+0085 داخل نص JSON صحيح؛
القراءة الجديدة تفصل سجلاتLF فقط. طابقت بادئات4107 أمثلة قالب الاستدلال
الرسمي، ولم توجد رموز تحكم محقونة. بقي إشراف المساعد فقط واستبعاد الحشو.
يحذف عارض التدريب المقيد غلاف التفكير الفارغ الزائد الموجود في قالب المحادثة
الكامل، مع مطابقة بادئة الاستدلال؛ لم يثبت وجود عطل جديد في هذا القرار.

رفض مقيم البرامج القديم قوى صغيرة وعمليات مجموعة محلية وتعليقات نوعية خاملة،
فأعطى أساساً0/16 مضللاً. بعد توسيع مقيد واختبارات رفض، أعيد تقييم **الإجابات
نفسها قبل التدريب** فصارت16/16. هذه زيادة من إصلاح التقييم وليست من الأوزان.
ظل مقيم الاحتفاظ القديم ثابتاً؛ ولا يجوز دمج البروتوكولين كأنهما اختبار واحد.
وصل الأساس سقف البرمجة في العينة الجديدة، لذلك يلزم بروتوكول جديد أصعب لدراسة
تحسن البرمجة مستقبلاً، مع الحفاظ على هذه النتائج.

الحدود:3172 صفاً إنجليزياً مقابل935 عربياً؛ موازنة المجالات لا تثبت موازنة
اللغتين. توجد إزالة تكرار نصية وبصمات مسائل، ولا توجد إزالة دلالية عامة
بالتضمينات. تشترك بعض عائلات التعابير والمفردات العراقية بين سيناريوهات
الاختبارات. لا توجد مراجعة بشرية للهجة ولا إثبات كامل لشروح اللغة الطبيعية.
زار تدريب909 عدد241 مثالاً مختلفاً ضمن320 دفعة مصغرة و40000 رمز تسلسل؛
وزار910 عدد240 مثالاً و39597 رمزاً. لم يمر التدريب على كل الصفوف مرة كاملة.

## درجات كل نقطة حفظ

الاختبارات دون أدوات، بتوليد جشع وقالب الاستدلال الرسمي. الحد العام512
رمزاً للتطوير الجديد و1024 للاحتفاظ القديم، مع حدود أقل للـJSON والإجابات
الحرفية. عناوين المجالات بالإنجليزية لتطابق سجل النتائج.

{scores}

القبول يحتاج زيادة لا تقل عن5 نقاط مئوية، وعدم خسارة أي مجال جديد أو قديم،
وعدم خسارة أي حالةDIRECT. ثم يحتاج التأكيد وفحص نهائي مستقل إلى حد سفلي
موجب لفاصل ثقة95% مع المحافظة على المجالات. الفواصل التالية وصفية لعينة
تطوير استُخدمت تكيفياً، وليست دليلاً تأكيدياً مستقلاً؛ حسابها10000 إعادة سحب
مقترنة حسب المجموعة.

{gates}

التجربة الأولى:LoRA رتبة8 ومضاعفMLX مباشر8 وآخر أربع طبقات وكل الوحدات
الخطية؛ معدل1e-5 مع تناقص جيبي،AdamW،قص معياري1،تراكم2،طول512،وحمايةKL0.2.
التصحيح التالي جمع بين عقود كل مهمة وكتابة قيم وسيطة منفذة للتتبّع، فلا
يمكن عزل أثر كل إصلاح فيه. الاسترجاع الصلب استبدل نصف الدفعات بإجابات الأساس
المؤهلة؛ ثم جرى تغيير الوحدات إلىQ/V فقط؛ ثم تبديل إشارة160 من320 تتبّعاً
وإعادة حساب البراهين؛ ثم استبدال خسارة إجابات الاسترجاع بـKL على كل موضع
إجابة مع ثبات البيانات والبذرة ونسبة الاسترجاع. حُفظت فرضية كل مرحلة قبلها.

توقفت المراحل الأربع الأخيرة عند80 على جدول مخطط160؛ شرط الاستمرار يسمح
بخسارة مجال لا تتجاوز0.10، وهو أضعف من شرط الاعتماد الصارم. لم تجتزه
التجارب، فلم تستمر إلى160 أو بذرة أخرى. استُهلك320 من سقف640 الإضافي؛
التوقف قرار جودة وليس نفاد ذاكرة أو تعطل البرنامج.

أُهّل المعلم9B على36 مسألة تدريبية فقط:20/36 مقابل18/36 للأساس. استُخدمت
17 إجابة كاملة من الأساس نفسه في الاسترجاع، لا من المعلم، لتجنب خلط أثرين.
رُفضت إجابة صحيحة طويلة؛ تغطي المجموعة ستة مجالات وتفتقر للتعليمات والمنطق
وCALC. التحقق يثبت الهدف العددي/الاختبارات المدعومة ولا يثبت كل نثر الشرح.
يحفظKL أعلى32 احتمالاً وحاوية لبقية المفردات؛ لا يرصد إعادة التوزيع داخل
الحاوية المتبقية. أثبت الاختبار هذا القيد، ولا يصح ادعاء حفظ كامل التوزيع.

## الوقت والذاكرة وتغير الأوزان

{resources}

الأحجامGB عشرية. انخفاضNLL من3.4031 إلى قرابة0.68 رافقه تراجع كبير في
التوليد؛ لذلك لم يُعد انخفاض الخسارة نجاحاً. أكبر ذروة موزعMLX للتدريب4.431GB؛
بقيSwap المسجل صفراً، وأقل تقدير ذاكرة قابلة للاستعادة9.166GB. ذروةMLX
ليست كامل الذاكرة الموحدة. سجلاتRSS والذاكرة والوقت موجودة لكل خطوة.
تستخدم التجارب قفلاً مشتركاً وحدود إيقاف؛ لم تتوفر حرارة موثوقة بالدرجات
أو قياس طاقة، ولم تتغير حمايةmacOS أو تُستخدم صلاحياتRoot.

## فصل أخطاء الشكل عن المحتوى

بعد تجميد الاختيار فقط، أزيلت أغلفة صريحة للكود/JSON تشخيصياً ثم اختُبرت
صحة البرنامج داخلSandbox أو تطابقJSON مع احترام النوع. لم تتغير الدرجات.

{format_table}

أفضل نسختي الإشارات وKL لم تستعيدا حالات من إزالة هذه الأغلفة. ظهرت أيضاً
أجوبة ترتيب وخيارات خاطئة دلالياً في تجربةQ/V؛ لا يمكن تفسير التراجع كله
بالتنسيق. هذا التشخيص ضيق ولا يمثل تحكيماً بشرياً عاماً للمحتوى.

## مسار Scratch المستقل

تُقسم أزواج الجمع غير المرتبة0<=a<=b<=99 ببصمة تمنع تسريب تبديل الطرفين.
للنموذج القديم117504 معاملات؛ نسختا خسارة كل الرموز ورموز الإجابة تشتركان
في التهيئة وخطة العينات،1500 تحديث،دفعة32 و528000 موضع إدخال محشو.
المقارنة الحديثة115008 معاملات وتجمعRMSNorm وRoPE وGQA وSwiGLU وربط الأوزان.
هذه تقنيات معروفة وتغيير مركب؛ لا ندّعي ابتكارها. لم تُثبت وفورات تخزينKV
لـGQA لأن التنفيذ يكرر المفاتيح أثناء الحساب.

{scratch_table}

كانت العينة الأصلية أول200 زوج مرتب، فمالت لأرقام أولى صغيرة. وُسّع الفحص
بشفافية **بعدياً** إلى1056 زوجاً محجوزاً باستخدام أوزان1500 الثابتة، بلا
تدريب أو اختيار جديد. تحسن هدف الإجابة على هدف كل الرموز بمقدار7.10 نقاط
[4.64,9.56] للبذرة909،و12.59 [10.61,14.68] للبذرة910. هذه ثقة عبر مسائل
الجمع، ولا تقدّر عدم اليقين عبر جميع بذور التدريب أو الذكاء العام.
المعمارية الحديثة تراجعت16.19 و5.40 نقاط، فلم تُفضّل.

بعد تجاوز نسختي الإجابة90% على الفحص الكامل، سُمح بتجربة قرابة مليون
معامل. جُمّدت391 حالة جديدة من جزء تحقق لم يُستخدم في المراقبة الأولى.

{scale_table}

تفوق الصغير على الكبير في هذه391 بمقدار13.30 نقطة [9.21,17.39] للبذرة909،
و4.60 [2.56,6.91] للبذرة910. أعادت نسخة909 الصغيرة إنتاج كل موترات النهاية
الأصلية حرفياً على بيئةCPU نفسها. الكبير أكثر بنحو8 مرات من المعاملات
وأعلى حسابياً رغم تساوي الرموز؛ وقته نحو10.60 ثانية مقابل4.26 للصغير.
الأزمنة ملاحظات سطح مكتب، وليست تجارب طاقة أوFLOPs مضبوطة. لم يبرر هذا
الهدف توسيع5M وما فوق. هذا نجاح تعلم ضيق، وليس نموذج محادثة عربي.

## النماذج الأساسية والتقييم العام

{public_table}

مجموع كل نموذج14/26؛ تفوق9B في عينة الرياضيات وخسر في البرمجة. فاصل الثقة
المقترن لمكسب9B الإجمالي يمتد من-16.67 إلى+14.29 نقطة مئوية، فتظل النتيجة
غير حاسمة. توجد فواصلWilson لكل مجال في سجل الإحصاء الوصفي. حد التوليد
1024 دون أدوات. الحالات14 أجوبة صحيحة عددية منMATH-500 عبرPRM800K و12
دالةHumanEval يدعمها المقيم، مع تراخيصMIT وملفات مصدر وبصمات. عُدّل شكل
طلبHumanEval إلى دالة كاملة. هذه عينات تشخيصية محلية مدعومة، وليست نتائج
الاختبارات الرسمية الكاملة أو تصنيفاً شاملاً للنموذجين. قد توجد معرفة
سابقة ببيانات المعايير في التدريب الأصلي.

حُفظت مقارنةv0.8 ذات156 سؤالاً:الأساس119/156،وQwen3.5-4B بلغ91/156،
و9B بلغ123/156. بروتوكولها مختلف عن عينة26 الجديدة. لم يثبت مبرر لاستبدال
الأساس. بقيت مقارناتTokenizer السابقة:Bytes وBPE512/768 وUnigram768
بلا أخطاء استرجاع نص مسجلة، ودون دليل تفوق في جودة مهمة مشتركة. لم يُبدّل
Tokenizer الخاص بـQwen.

## الدقة الأصلية والكاش

في48 طلباً جديداً، تطابقت رموزNative وFloat32 في46/48،وتطابقFloat32 الكامل
مع كاشFloat32 في48/48. صحة الإجابة33/48 في كليهما، دون كسب أو خسارة حالات
صحيحة. فشل شرط التطابق مع الدقة الأصلية، ولذلك لم يُفعّل المسار افتراضياً.
تطابق الكاش السابق240/240 داخلFloat32 لا يثبت التطابق معNative.

{cache_table}

الأزمنة وسيط كل مجموعة، مع كلفة إنشاء واحدة لكل بادئة. قد تؤثر البداية
الباردة؛ يجب حساب كلفة الإنشاء والتخزين وعدد مرات الاستخدام. ذروةNative
3.309GB مقابل5.733GB لمرحلةFloat32 تشمل الكاش، ولا تعزل أثر نوع الدقة.
هذه كفاءة نظام، ولا تثبت زيادة ذكاء الأوزان أو سلامة تسريعNative تلقائياً.
وسيط سرعة فك الرموز عبر المجموعات95.8–102.1 رمز/ثانية للدقة الأصلية،
و82.2–92.6 لـFloat32،و82.3–92.9 مع كاشFloat32؛ تستبعد هذه السرعة كلفة
البادئة والرمز الأول، لذلك لا تغني عن قياس زمن الإجابة الكامل.

## المنتج والأمن وحماية الإنجازات

- اجتازت الحزمة المعزولة111 اختبارCPU مع تخطي4Metal صريحة؛ ثم اجتازت
  الاختبارات الأربعة كلها في جلسةMetal مستقلة. تطابقت ملفاتPython والويب
  الـ24 بين المصدر وWheel والتثبيت. البصمة:
  `bb22b683839d0cf365f0fe097e1f00a251912d5841379c1ebf96dfcba620d326`.
- أنتج مسار التدريب المعتاد Adapter بخطوتين وL2=0.0216398؛ سجّل8/8
  مقابل8/8 للأساس في اختبار بسيط. هذا تحقق تكامل فقط.
- اختُبرتHTTP الحزمة مع نموذجMLX فعلي:فحص صحة وواجهة وCSS وJS ناجحة؛
  حساب وبرنامج صحيحان في طلبين مؤلفين؛ الحاسبة الصريحة ترجع19 مع وسم
  مصدر الأداة؛ وحد الطلبات429،وأُغلق الخادم. أخفق الأساس في شرح «دزلي الملف»
  وأنكر شيوعها عراقياً. حُفظ الخطأ، ولا يُعد الاختبار مراجعة لغوية بشرية.
- أضاف مقيم البرمجة العام عزلاًmacOS يمنع القراءة الشخصية والكتابة
  والشبكة والتفرع وMach lookup فوق قيودAST والوقت. مُنعت مجسات قراءة
  المشروع والكتابة المؤقتة والاتصال المحلي، وعملت دالة مسموحة. فشلت
  صيغةdeny-default أولية عند التشغيل ووُثقت. هذا ليسVM أو إثبات أمن شامل.
- حُوّل Adapter فعلي إلىPEFT بـ56 موتر مع تطابق تحويلات حرفي؛ وأثبت نموذج
  Qwen3 عشوائي صغير علىCPU التحميل الفعلي بواسطةPEFT0.22 وتكافؤ إسقاط
  التحديث بخطأ أقصى4.47e-08. لا يثبت تشغيل4B الكامل علىLinux/CUDA أو
  تطابق التكميم، ويلزم تثبيت مراجعة الأساسTransformer قبل نشر خارجي.
- اختباراتLinux/GPU وWindows الكاملة غير منفذة، حسب تأجيل المستخدم لغياب
  المضيف. جهزت متطلباتCUDA وDocker وCI؛ رُفض الرجوع إلىCPU عند طلبCUDA.
  لم يُنفذGitHub Actions عن بعد، ولم تُستخدم خدمة مدفوعة.
- تطابقت516 مادة سابقة وشظايا أوزان الأساس الأربع. لم تُحذف أي نسخة
  سابقة، ولم يحصل نشر عام أو رفع بيانات المشروع لخدمة خارجية.

## المقارنة معv0.8 وما تبقى

كانت عينةv0.8 التطويرية48/88 وأفضل نسخة محمية50/88 غير مقبولة. صارت88
القديمة اختبار احتفاظ وأضيفت96 جديدة؛ لا تعني74/96 مقابل48/88 تحسن إصدار
بإصدار لأن المهام مختلفة. توسعت بيانات التدريب1044→4107 واختباراتCPU
104→111؛ هذه زيادة هندسية. تجربةScratch السابقة0/100 للجمع على تدريب
محادثة مختلف لا تُقارن مباشرة بتدريب جمع مخصص هنا.

ما لم ينفذ:مراجعة عراقية بشرية،إزالة تكرار دلالية عامة،بيانات برمجة وتصحيح
أوسع،Scratch للاستدلال العام،أحجام5M–50M،معماريات تكرارية وMoE،DPO/RL
أو تركيبAdapters جديد،وحداتRAG وتخطيط جديدة،Speculative Decoding،
Dynamic Batching وتكميم جديد،المعايير الكاملة،تشغيلLinux/GPU والنشر العام.
أُبقيت إنجازاتv0.8 السابقة ولم تُنسب إلى هذه المرحلة. الأولوية البحثية
التالية توسيع البيانات المستقلة وتغطية الاسترجاع قبل زيادة الخطوات، مع
بوابات ثابتة وبروتوكول جديد عند تجاوز حدود العينة المكشوفة.

التسليم المحلي يحويSource Code وأوزان البحث وحالةالمحسّن/RNG والأدلة
وWheel والتقريرين والرسوم وCSV والبصمات. أوزان الأساس مشار إليها بالمراجعات
والبصمات دون تكرارها. تُحفظ الاختبارات المقفلة عند المالك. توثق ورقة
التسليمGit commit وبصمات الحزم والاستعادة. لا نشر ولا حذف محلي قبل الموافقة
والتحقق الخارجي. راجع [التقرير الإنجليزي](v09_research_report_en.md) للمصادر
العلمية الأولية والتفاصيل المتناظرة.

![الجودة مقابل الحوسبة](measurements/v09/quality-compute.png)
'''
    for name,text in [('v09_research_report_en.md',en),('v09_measured_ar.md',ar)]:
        with (root/name).open('x') as file:file.write(text)
    print('Generated English and Arabic measured reports')
if __name__=='__main__':main()
