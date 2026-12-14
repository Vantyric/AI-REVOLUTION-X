# RX-EFFICIENCY-REPORT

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


## Decoding efficiency

PRIME, one sequential pass per policy. KV achieved 2.06× on this run with identical decoded strings. Adaptive approaches lost four previous hits. Accelerator parity covers only 512 next-token decisions. FP16 was excluded. These measurements do not describe the public character server.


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


## Concurrent scheduling

Five randomized rounds per width with 30 simultaneous requests. Times in ms are medians of per-round percentiles. One cancellation left 29 other answers unchanged. This measures the PRIME scheduler. The demonstration server serializes computation and returns busy on contention.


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


## Local reference experiments

First 60 stories, strict stripped text, 24-token cap, width 8. The calculator handled 40 correctly. Reference-only output with extra text fails. 4B verification/load/unload took 0.842/0.474/0.079 s, routing 0.003 s. The 9B run failed the final 3 GiB process guard at 5,919,227,904 bytes. Only completed batch logs are shown. No 9B approval or cold total. No external requests or teacher updates.


| B | Policy | Calls | Exact /60 | Batch s | Peak bytes |
| --- | --- | --- | --- | --- | --- |
| 4 | routed | 20 | 43 | 3.512 | 3257917696 |
| 4 | all | 60 | 3 | 12.732 | 3454187366 |
| 9 | routed | 20 | 60 | 3.948 | 6678987695 |
| 9 | all | 60 | 50 | 12.394 | 6803145427 |

