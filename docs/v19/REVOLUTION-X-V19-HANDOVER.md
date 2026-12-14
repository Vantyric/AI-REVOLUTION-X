# REVOLUTION-X-V19-HANDOVER

## حصيلة التجربة

RX GENESIS COGNITION   /   1.9   ·   14 DEC 2026

بقي PRIME ذو 1,092,966 معاملاً مرجع الاحتفاظ. أفضل مولّد من موادنا الأصلية وفق التطوير هو Cognition ببذرة 1901 وخطوة 5120. طابق 16 إجابة في صياغات لموضوعات معروفة. أخفق في جميع المسائل القصصية الجديدة. لا موافقة على استبدال المرجع.

الصفوف أدناه تقارن النماذج على مجموعة واحدة من 344 حالة. التحسن في الصف الثالث مصدره التنفيذ الحسابي الصريح مع PRIME.

<figure dir="ltr"><figcaption>Regression · exact</figcaption><div class="bar"><b>PRIME</b><span><i style="width:33.72%"></i></span><strong>116/344</strong></div><div class="bar"><b>Cognition</b><span><i style="width:23.26%"></i></span><strong>80/344</strong></div><div class="bar"><b>PRIME + tool</b><span><i style="width:75.58%"></i></span><strong>260/344</strong></div></figure>

## الأوزان والتدريب

يتشارك المولّد جدول الحروف مع طبقة الإخراج. فيه 3 طبقات بعرض 176 وأربعة رؤوس ونافذة 256 و116 رمزاً مع الخاصة. عولج 10,485,760 موضعاً في 5120 خطوة. أسهم 3,465,552 هدفاً في الخسارة بعد قناع السؤال. الأزمنة تراكمية داخل كل مقطع. لم نكرر التمديد الأخير للبذرتين الأخريين.


| Run | Step | Params | Dev /29 | NLL | s |
| --- | --- | --- | --- | --- | --- |
| extended 176·1901 | 5120 | 1001440 | 16 | 0.153 | 72.0 |
| extended 176·1913 | 2560 | 1001440 | 8 | 0.254 | 57.0 |
| extended 176·1931 | 2560 | 1001440 | 11 | 0.28 | 57.0 |
| long 176·1901 | 512 | 1001440 | 0 | 1.503 | 16.6 |
| long 176·1901 | 2560 | 1001440 | 15 | 0.168 | 74.0 |
| long 176·1913 | 512 | 1001440 | 0 | 1.582 | 15.9 |
| long 176·1931 | 512 | 1001440 | 0 | 1.5 | 16.1 |


## اختبار الحجم

لم تطابق أي بنية إجابة كاملة في هذه الفحوص. الميزانيات غير متساوية بين الأحجام، واختلف القناع. لا تسمح المقارنة بترتيب نهائي. كسب التمديد من 2560 إلى 5120 إجابة واحدة، ولم يظهر تعميم يبرر 20 مليون معامل أو نافذة 1024.


| Arm | Width | Context | Mask | Step | Dev NLL |
| --- | --- | --- | --- | --- | --- |
| gru | 224 | 256 | answer | 128 | 2.429 |
| transformer | 176 | 256 | answer | 128 | 2.557 |
| shared | 176 | 256 | answer | 128 | 2.613 |
| transformer | 176 | 256 | all | 128 | 2.683 |
| transformer | 176 | 512 | answer | 128 | 2.62 |
| transformer | 256 | 256 | all | 32 | 2.935 |
| transformer | 304 | 256 | all | 32 | 2.999 |
| transformer | 384 | 256 | all | 32 | 2.89 |


## التعميم والنية

ولّدنا 40 زوج أعداد لكل من ستة تراكيب قصصية بأسماء وعبارات مختلفة. أخطأ المولّد في 240/240. النتائج أدناه تخص المصنف مع الحاسبة. التفعيل الخاطئ في أربعة تراكيب سلبية يتجاوز حد 2%. النجمة لفاصل وصفي بإعادة سحب التراكيب 10,000 مرة. لا يمثل تكرار الأرقام تنوعاً لغوياً.


| Seed | Story /240 | 95%* | False /160 | PRIME+ /344 |
| --- | --- | --- | --- | --- |
| 1901 | 160 | 33%–100% | 80 | 260 |
| 1913 | 160 | 33%–100% | 40 | 224 |
| 1931 | 120 | 17%–83% | 40 | 224 |


## اختبار الجسر

تعلمت وحدة GRU تحويل حالة العملية إلى عبارة قصيرة من ثلاث صيغ. الأعداد من 400. يؤدي تصفير الحالة أو تبديلها إلى تراجع واضح. تسمية العملية لا تحل المسألة. تستخدم المقارنة المثالية فئة صحيحة معطاة مسبقاً.


| Seed | State | Zero | Shift | Oracle |
| --- | --- | --- | --- | --- |
| 1901 | 227 | 41 | 40 | 280 |
| 1913 | 253 | 41 | 40 | 400 |
| 1931 | 159 | 26 | 40 | 266 |


## الاحتفاظ والمعرفة

في اختبار الانحدار فقد المولّد الجديد 50 نجاحاً محمياً منها 11 مباشرة. الجدول لتحديثات منفصلة للمرجع ومقارنة بنموذج نثر سابق مختلف. توقف كل ذراع عند أول خسارة مرصودة أو 32 خطوة. لم تحقق أي ذراع مكسباً في الصياغات الـ29.


| Update | Stop | Old /344 | Lost | DIRECT lost | Dev /29 |
| --- | --- | --- | --- | --- | --- |
| answer | 8 | 115 | 1 | 0 | 0 |
| kl | 8 | 115 | 1 | 0 | 0 |
| prose | 1 | 0 | 116 | 26 | 0 |
| rank | 32 | 116 | 0 | 0 | 0 |
| replay | 8 | 115 | 1 | 0 | 0 |
| whole | 8 | 115 | 1 | 0 | 0 |


## البرمجة والذاكرة

لم ينجح أي تعبير من عشرين في تقييم محلي مقيد. وكان استرجاع رقم تذكرة صفراً من عشرين عند كل موضع. في أسئلة الإصدار السابق كانت النتيجة 0/340. تعمل الواجهة بثلاث لغات لكن الرد العراقي على التحية كان غير مترابط. لم يراجع محكم بشري مستقل الإجابات المفتوحة.

<figure dir="ltr"><figcaption>Exact matches</figcaption><div class="bar"><b>Selection</b><span><i style="width:55.17%"></i></span><strong>16/29</strong></div><div class="bar"><b>Pilot</b><span><i style="width:0.00%"></i></span><strong>0/340</strong></div><div class="bar"><b>Stories</b><span><i style="width:0.00%"></i></span><strong>0/240</strong></div><div class="bar"><b>Ticket</b><span><i style="width:0.00%"></i></span><strong>0/60</strong></div><div class="bar"><b>Code</b><span><i style="width:0.00%"></i></span><strong>0/20</strong></div></figure>

## الكفاءة

أعيد تشغيل PRIME على المجموعة نفسها. حافظ التخزين المؤقت على الإجابات وسرّع التنفيذ 2.06 مرة في هذا القياس. خسر الخروج التكيفي أربع إجابات سابقة. التوافق العددي على 512 موضعاً لا يضمن تطابق محادثات كاملة.


| PRIME | s | Hits | Changed | Lost | First p95 ms | End p95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| base | 2.251 | 116 | 0 | 0 | 0.99 | 23.66 |
| kv | 1.093 | 116 | 0 | 0 | 1.0 | 9.87 |
| repeat | 1.925 | 113 | 8 | 4 | 1.37 | 20.47 |
| continue | 1.602 | 113 | 8 | 4 | 0.97 | 17.81 |


| Backend | Agree /512 | Max error | Median ms |
| --- | --- | --- | --- |
| cpu | 512 | 0.0 | 4.48 |
| mps | 512 | 5.25e-05 | 2.57 |
| mlx.core.float32 | 512 | 5.44e-05 | 1.92 |
| mlx.core.float16 | 510 | 0.0870357 | — |


## التزامن

خمس جولات لكل عرض و30 طلباً لكل جولة. الأرقام بالمللي ثانية وتمثل وسيط مئينات الجولات. إلغاء طلب أبقى نتائج 29 طلباً آخر مطابقة. خادم العرض يقبل طلب تنفيذ واحداً في اللحظة الواحدة.


| Width | Req/s | First 50 | First 95 | End 50 | End 95 | Same /5 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 58.51 | 227.4 | 445.6 | 244.0 | 463.9 | 5 |
| 2 | 82.52 | 158.4 | 302.2 | 180.8 | 335.5 | 5 |
| 4 | 102.49 | 105.0 | 241.7 | 130.2 | 277.9 | 5 |
| 8 | 117.49 | 78.1 | 198.9 | 116.6 | 237.6 | 5 |
| 10 | 123.31 | 67.1 | 138.7 | 96.1 | 228.8 | 5 |
| 16 | 135.57 | 4.4 | 95.6 | 102.0 | 213.8 | 5 |


## التعاون المحلي

أول 60 مسألة من بنك القصص. أجابت الأداة عن 40 وأحالت 20. خضعت الإجابات لمطابقة رقمية نصية صارمة. تجاوزت تجربة 9B حد ذاكرة العملية عند تسجيل النتيجة فرفضت، والأرقام منها مستخرجة من سجلات الدفعات فقط.


| B | Policy | Calls | Exact /60 | Batch s | Peak bytes |
| --- | --- | --- | --- | --- | --- |
| 4 | routed | 20 | 43 | 3.512 | 3257917696 |
| 4 | all | 60 | 3 | 12.732 | 3454187366 |
| 9 | routed | 20 | 60 | 3.948 | 6678987695 |
| 9 | all | 60 | 50 | 12.394 | 6803145427 |


## حدود الإصدار والاستئناف

بيانات التدريب 1801 زوج أصلي ومجموعة التطوير 29 زوجاً. لم نفتح مصارف التأكيد. بقيت فرضيات الذاكرة الانتقائية والتخطيط العام والمقارنة المتكافئة للمرمزات دون حسم. نجح تكرار أربع خطوات مع حفظ حالة المحسّن والعشوائية. اختُبرت واجهة محلية، ولا يوجد إثبات لأهلية مسابقة.


    ./install-cognition.sh
    .venv/bin/python cognition/benchmark.py
    .venv/bin/python cognition/probe.py
    .venv/bin/python cognition/replay.py replay-test

RX-EXPERIMENT-REGISTRY.json · RX-TRAINING-CURVES.csv · RX-SYSTEMS-STATUS.md


| ID | System | v1.8 evidence | Historical limit |
| --- | --- | --- | --- |
| 1 | Elastic Brain | continuation | KV opt-in. Adaptive depth lost four successes. |
| 2 | Knowledge Shield | grow / dense | KL reduces forgetting. No updated generator passed. |
| 3 | Error Evolution | student / diagnosis | Error oversampling tested. No consistent edge. |
| 4 | Neural Language | binding / track | Pointer needs explicit matching features. |
| 5 | Skill Fusion | digits | Predetermined compositions only. |
| 6 | Causal Intelligence | lab / discovery | Rule interventions and future state probes only. |
| 7 | Dual Learning | core / student | Isolated gate retains 116 hits on this ledger. |
| 8 | Self-Evolution | interactive | Consent, synthetic training, local opt-in trial. |
| 9 | Hyperspeed | cached / metal | Request cache opt-in. FP16 blocked. |
| 10 | Infinite Memory | lab / context | Bounded evidence. Positional extension failed. |
| 11 | World Simulation | lab / world | Revisions need observations to correct dynamics. |
| 12 | Universal Transfer | transfer / follow | Sensitive to paraphrases and role order. |
| 13 | Truth Engine | budget / evidence | OOD false activation persists. |
| 14 | Scientific Discovery | discovery / laws | Cubic fit failed quartics. |
| 15 | Collective Intelligence | student / mix9 | Selective paths. No general multi-agent proof. |
| 16 | Cognitive Resilience | follow / transfer | Embedding masks help new entities. |
| 17 | Semantic Compiler | core / digits | Two unsigned integers and six operators. |
| 18 | Deep Search | lab / routes | Search ordering reduced visits, with compute overhead. |
| 19 | Active Inquiry | discovery / probes | Sampling strategy matters. No free-form inquiry. |
| 20 | Curriculum Architect | student / follow | Equal steps. Learned curricula at equal time pending. |
| 21 | Intelligence Distillation | student / ref | Teacher filtering did not beat matched labels. |
| 22 | Unified Perception | lab / vision | Synthetic glyph transfer weak. Audio pending. |
| 23 | Long-Horizon Intelligence | lab / world | 64-step ring. No open-world planning. |
| 24 | Neural Tool Intelligence | budget / core | Learned choice in the lab. Live tools stay explicit. |
| 25 | Parallel Intelligence | parallel / loopback | Width 10 enabled, isolated token state. |
| 26 | Hyperperception | lab / evidence | Up to 1,000 structured records. No article synthesis. |
| 27 | Intelligence Synergy | mix9 / random9 | Offline 9B coupling. Live Synergy differs. |



| ID | Name | Form | Study | Finding |
| --- | --- | --- | --- | --- |
| H1 | Adaptive State Evolution | d(t)=1+2·I[pmax(t)≤τ] | continuation | Reuse intermediate h instead of rerunning the first round. Four losses. |
| H2 | Knowledge Geometry | s=exp(−100(1−cos(u,q))) | discovery.geometry | Cosine neighbors over features, E or both. Operation ID only. |
| H3 | Cognitive Compression | BPB=ΣNLL/(bytes·ln2) | scale | Target, byte and time budgets kept separate. |
| H4 | Reversible Learning | P′=P−PxxᵀP/(−1+xᵀPx) | discovery.inverse | Reverse 32 rank-one updates on a 20D ridge estimator. |
| H5 | Emergent Operations | (digit,c′)=f(Ea+Eb,c) | digits | Teach local digit transitions and test long compositions. |
| H6 | Dynamic Intelligence Allocation | argmaxᵢ zᵀwᵢ−λᵢ | budget | Compare learned gain and confidence under shift. |
| N1 | Shared Sparse Knowledge | W′=W⊙topk(abs W) | discovery.sparsity | Top magnitude versus random masks. Dense kernels still used. |
| N2 | Semantic Equivalence Reuse | key(w)=alias.get(w,w) | binding | Gloss versus raw surface and rotated entity. |
| N3 | Parallel Associative Computation | X=pad(x₁,…,xᵦ) | parallel | Compare six batch widths with cancellation. |
| N4 | Adaptive Knowledge Factorization | Wᵣ=UᵣΣᵣVᵣᵀ | student | Truncated SVD versus small student. |
| N5 | Evidence-Guided Parallel Reduction | merge(a,b)=union of max-version ties | lab.evidence | Full ties versus lossy reduction. No parallel speed claim. |
| N6 | Learning Cost Frontier | max accuracy(t) subject to t≤T | scale | Train-only cut at 1.7 seconds versus equal targets. |
| N7 | Power Extension with Change-point Probes | y=x+a·max(0,x−t)^p | discovery.probes | Piecewise linear recovery versus quadratic failure. |
| N8 | Periodic Endpoint Aliasing | miss=I[∀i∈S,yᵢ=0] | discovery.probes | Fixed, scattered and adaptive samples on periodic changes. |
| N9 | Universal Operator | z=Σᵢ vᵢ·roleᵢ | digits / binding | Finite operation transfer. No universal operator claim. |
| N10 | Cognitive Graph | F′=unique(adj[F]) minus visited | lab.routes | Two-front versus fitted search ordering. |
| N11 | Evidence Preservation | R(q)={(i,b) at revision max v} | lab.evidence | Retain all tied sources at maximum revision. |
| N12 | Functional Learning | L=CEnew+2 KL(old ∥ new) | grow-functional | Coefficient 3 instead of 2 and a projection control. |
| N13 | Compositional Binding | z=Σ match(q,w)·sign(op)·v | binding / follow | Unseen names and verbs with and without definitions. |
| N14 | Learned Skill-to-Language Bridge | p(yₜ)=softmax(E·GRU(h,z,y<t)) | binding / copy | Compare recurrent generation against explicit magnitude slot. |
| N15 | Knowledge Conservation | min CE + 3 KL, lost = 0 | grow | KL reduces losses without attaining zero. |
| N16 | Progressive Cognitive Expansion | ΔP = Pbranch − Pparent | dense / core | Close added parameter count, unequal compute and priors. |
| N17 | Dual-State Intelligence | p(y&#124;z,lang,style) | copy / concept | Slot solves limited forms, extra scaffolding required. |
| N18 | Minimal Sufficient Thinking | L0 + αLf + .0144d | discovery.states | Compare widths for fixed α. Cost proxy only. |
| N19 | Semantic Binding Invariance | f(πx) = π f(x) | binding / follow | Identity transfer conditional on grammar, ordering fragile. |
| N20 | Neural Knowledge Consolidation | W = Ur Σr Vrᵀ | student | Rank eight preserves totals. Soft student weaker. |
| N21 | Marginal Intelligence Allocation | U = 2p − 1 − λt − μm | budget | Learned gain better in distribution. Wrong activations remain. |
| N22 | Internal Counterfactual Learning | Δ = f(do(s←−s)) − f(s) | copy | Signs and slots controlled. No general causal interpretation. |



| Source | Year | Paper | Record license | Use |
| --- | --- | --- | --- | --- |
| [2403.08763](https://arxiv.org/abs/2403.08763) | 13 Mar 2024 | Simple and Scalable Strategies to Continually Pre-train Large Language Models | arXiv nonexclusive | Replay and schedule controls |
| [1606.04671](https://arxiv.org/abs/1606.04671) | 15 Jun 2016 | Progressive Neural Networks | CC BY 4.0 | Frozen pathways |
| [2502.02737](https://arxiv.org/abs/2502.02737) | 04 Feb 2025 | SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model | CC BY 4.0 | Data quality and scale |
| [2305.16264](https://arxiv.org/abs/2305.16264) | 25 May 2023 | Scaling Data-Constrained Language Models | arXiv nonexclusive | Exposure counting |
| [2305.07759](https://arxiv.org/abs/2305.07759) | 12 May 2023 | TinyStories: How Small Can Language Models Be and Still Speak Coherent English? | arXiv nonexclusive | Restricted-language evaluation |
| [1807.03819](https://arxiv.org/abs/1807.03819) | 10 Jul 2018 | Universal Transformers | arXiv nonexclusive | Recurrent depth |
| [2006.08381](https://arxiv.org/abs/2006.08381) | 15 Jun 2020 | DreamCoder: Growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning | arXiv nonexclusive | Reusable operations |
| [2312.00752](https://arxiv.org/abs/2312.00752) | 01 Dec 2023 | Mamba: Linear-Time Sequence Modeling with Selective State Spaces | CC BY 4.0 | Future state-space control |
| [2601.18699](https://arxiv.org/abs/2601.18699) | 26 Jan 2026 | Mechanistic Analysis of Catastrophic Forgetting in Large Language Models During Continual Fine-tuning | arXiv nonexclusive | Representation versus behavior |
| [2604.19052](https://arxiv.org/abs/2604.19052) | 21 Apr 2026 | Cell-Based Representation of Relational Binding in Language Models | CC BY 4.0 | Role binding |
| [2502.05171](https://arxiv.org/abs/2502.05171) | 07 Feb 2025 | Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach | arXiv nonexclusive | Additional passes |
| [2606.08644](https://arxiv.org/abs/2606.08644) | 07 Jun 2026 | A retrieval conditioned rebinding circuit for dynamic entity tracking in large language models | CC BY 4.0 | Changing identity links |
| [2203.15556](https://arxiv.org/abs/2203.15556) | 2022 | Training Compute-Optimal Large Language Models | arXiv nonexclusive | Measure size against data budget |
| [1711.00350](https://arxiv.org/abs/1711.00350) | 2017 | Generalization without Systematicity | arXiv nonexclusive | Separate template and composition |
| [1912.09713](https://arxiv.org/abs/1912.09713) | 2019 | Measuring Compositional Generalization | arXiv nonexclusive | Group by construction |


تفاصيل البذور والتجارب السلبية في RX-EXPERIMENT-REGISTRY.json. جرّب أوامر RESUME.md في نسخة منفصلة. ترخيص MIT لا يشمل المراجع الخارجية. لا يوجد تحكيم بشري مستقل ولا اعتماد تشغيلي.

