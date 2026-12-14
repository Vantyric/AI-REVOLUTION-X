# RX 1.9 · MODEL-CARD

Cognition 1.9 · 1,001,440 parameters · seed 1901 · step 5120. Character Transformer with three 176-wide blocks, four heads, tied embeddings, 256 positions. 16/29 exact on **selection** paraphrases. No claim of general reasoning or superiority to protected PRIME. See docs/v19 for failures. The optional intent network has 98,744 parameters and calls ordinary integer arithmetic. It can misroute negated requests.

النموذج مستقل من الصفر. طابقت إجاباته 16 من 29 صياغة استُعملت لاختيار الوزن، وهذا لا يثبت التعميم. لا يحل محل PRIME. الحساب في وضع الأدوات برمجي وقد يُستدعى في طلب منفي. لا تعتمد على الإجابات في قرارات مهمة.
MIT applies to the original software, authored synthetic examples and the two new original weight exports only within their respective scope. 1,801 training pairs, 29 development pairs. Do not treat repeated topic variants or repeated number patterns as independent human trials. No third-party model weights, Wikimedia dumps or private banks in this training set. See THIRD_PARTY_NOTICES.md. For optional historical MLX comparison snapshots review configs/reference-revisions.json and each source license before using scripts/fetch_reference_models.py with huggingface_hub. This downloads several GB and checks shard hashes.

ترخيص MIT للأعمال الأصلية والوزنين الجديدين من بياناتنا فقط. لا يُنقل هذا الترخيص إلى Qwen أو مصادر الغير. المجموعة اصطناعية محدودة ومتقاربة الصياغات. لا تحتاج أي تنزيل لنماذج خارجية لتشغيل المسار المستقل.
