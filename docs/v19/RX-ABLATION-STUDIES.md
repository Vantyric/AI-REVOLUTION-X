# RX-ABLATION-STUDIES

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


## Architecture screens

All rows here had zero exact answers. The largest models only received 32 steps. Loss masks and budgets differ, so this cannot rank scaling laws. The extra 2560 steps gained one dev answer and no story matches. The evidence did not justify 20M parameters, 20M supervised targets or a 1024 context.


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


## اختبار الجسر

تعلمت وحدة GRU تحويل حالة العملية إلى عبارة قصيرة من ثلاث صيغ. الأعداد من 400. يؤدي تصفير الحالة أو تبديلها إلى تراجع واضح. تسمية العملية لا تحل المسألة. تستخدم المقارنة المثالية فئة صحيحة معطاة مسبقاً.


| Seed | State | Zero | Shift | Oracle |
| --- | --- | --- | --- | --- |
| 1901 | 227 | 41 | 40 | 280 |
| 1913 | 253 | 41 | 40 | 400 |
| 1931 | 159 | 26 | 40 | 266 |


## Intervening on the bridge

A 118,040-parameter joint model maps an eight-way state to a phrase via GRU, conditioned on one of three output styles. Exact phrases out of 400 include negative examples. Oracle supplies the correct operation. Zeroing or rotating the state hurts accuracy. This shows dependence on state, not planning or numeric computation. AdamW 0.009, batch 64, 400 steps.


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

