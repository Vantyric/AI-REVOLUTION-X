# RX-FAILURE-ANALYSIS

## التعميم والنية

ولّدنا 40 زوج أعداد لكل من ستة تراكيب قصصية بأسماء وعبارات مختلفة. أخطأ المولّد في 240/240. النتائج أدناه تخص المصنف مع الحاسبة. التفعيل الخاطئ في أربعة تراكيب سلبية يتجاوز حد 2%. النجمة لفاصل وصفي بإعادة سحب التراكيب 10,000 مرة. لا يمثل تكرار الأرقام تنوعاً لغوياً.


| Seed | Story /240 | 95%* | False /160 | PRIME+ /344 |
| --- | --- | --- | --- | --- |
| 1901 | 160 | 33%–100% | 80 | 260 |
| 1913 | 160 | 33%–100% | 40 | 224 |
| 1931 | 120 | 17%–83% | 40 | 224 |


## Transfer and intent

Six story constructions with 40 number pairs each. Raw generation scored 0/240. The table uses the optional classifier plus calculator. False calls on four negative constructions exceed the 2% ceiling. *Percentile intervals resample six construction means 10,000 times with seed 1901. These coarse intervals cannot certify generalization. Rotating operation labels within the ordered batch reduced exact story answers to zero for all seeds.


| Seed | Story /240 | 95%* | False /160 | PRIME+ /344 |
| --- | --- | --- | --- | --- |
| 1901 | 160 | 33%–100% | 80 | 260 |
| 1913 | 160 | 33%–100% | 40 | 224 |
| 1931 | 120 | 17%–83% | 40 | 224 |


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


## Continual adaptation

The new generator lost 50 prior successes including 11 DIRECT. Below, separate updates to PRIME stop at the first observed loss or step 32. Prose starts from a different historical checkpoint and its gap cannot be attributed to one step. Rank 8 preserved the reference but gained nothing on dev. The 344 items include known greetings, so retention is not blind transfer.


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

## Code, context and language

Zero of 20 requested linear expressions passed a restricted arithmetic interpreter in a separate isolated Python process. Ticket recall scored 0/20 at each of three placements. The earlier pilot had 0/340 closed matches across science, reasoning, code, planning and related families. The 24 open or long items lack independent human review. Iraqi greeting output was incoherent despite successful transport.

<figure dir="ltr"><figcaption>Exact matches</figcaption><div class="bar"><b>Selection</b><span><i style="width:55.17%"></i></span><strong>16/29</strong></div><div class="bar"><b>Pilot</b><span><i style="width:0.00%"></i></span><strong>0/340</strong></div><div class="bar"><b>Stories</b><span><i style="width:0.00%"></i></span><strong>0/240</strong></div><div class="bar"><b>Ticket</b><span><i style="width:0.00%"></i></span><strong>0/60</strong></div><div class="bar"><b>Code</b><span><i style="width:0.00%"></i></span><strong>0/20</strong></div></figure>

## التعاون المحلي

أول 60 مسألة من بنك القصص. أجابت الأداة عن 40 وأحالت 20. خضعت الإجابات لمطابقة رقمية نصية صارمة. تجاوزت تجربة 9B حد ذاكرة العملية عند تسجيل النتيجة فرفضت، والأرقام منها مستخرجة من سجلات الدفعات فقط.


| B | Policy | Calls | Exact /60 | Batch s | Peak bytes |
| --- | --- | --- | --- | --- | --- |
| 4 | routed | 20 | 43 | 3.512 | 3257917696 |
| 4 | all | 60 | 3 | 12.732 | 3454187366 |
| 9 | routed | 20 | 60 | 3.948 | 6678987695 |
| 9 | all | 60 | 50 | 12.394 | 6803145427 |


## Local reference experiments

First 60 stories, strict stripped text, 24-token cap, width 8. The calculator handled 40 correctly. Reference-only output with extra text fails. 4B verification/load/unload took 0.842/0.474/0.079 s, routing 0.003 s. The 9B run failed the final 3 GiB process guard at 5,919,227,904 bytes. Only completed batch logs are shown. No 9B approval or cold total. No external requests or teacher updates.


| B | Policy | Calls | Exact /60 | Batch s | Peak bytes |
| --- | --- | --- | --- | --- | --- |
| 4 | routed | 20 | 43 | 3.512 | 3257917696 |
| 4 | all | 60 | 3 | 12.732 | 3454187366 |
| 9 | routed | 20 | 60 | 3.948 | 6678987695 |
| 9 | all | 60 | 50 | 12.394 | 6803145427 |

