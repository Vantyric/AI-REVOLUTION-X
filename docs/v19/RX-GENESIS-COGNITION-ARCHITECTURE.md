# RX-GENESIS-COGNITION-ARCHITECTURE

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


## Training and selection

Tied input and output, 3 blocks of width 176, four heads, 256 context and 116 symbols including specials. Of 10,485,760 packed positions, 3,465,552 contributed to answer loss. Times accumulate within each segment. Only seed 1901 was extended to 5120. Use the 2560 rows for a matched comparison. AdamW β=(0.9,0.98), peak 0.001, 12-step warmup, inverse-root decay beyond 256, norm clip 1.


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


The shared operation classifier uses normalized CRC32 character n-grams (2–5) with digits hidden, a 2048→48→8 MLP and a 0.8 gate. The public decoder is separate. No persistent entity state or verified long-range memory.
