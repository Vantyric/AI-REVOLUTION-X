# RX 1.9 · CHANGELOG

Final 1.9 adds original standalone weights, local streaming, optional routing, a learning lab and reproducible research tables.

أضيف التوليد المستقل والبث والتوجيه الاختياري ومختبر التعلم وتقارير التجارب.
Cognition 1.9 · 1,001,440 parameters · seed 1901 · step 5120. Character Transformer with three 176-wide blocks, four heads, tied embeddings, 256 positions. 16/29 exact on **selection** paraphrases. No claim of general reasoning or superiority to protected PRIME. See docs/v19 for failures. The optional intent network has 98,744 parameters and calls ordinary integer arithmetic. It can misroute negated requests.

النموذج مستقل من الصفر. طابقت إجاباته 16 من 29 صياغة استُعملت لاختيار الوزن، وهذا لا يثبت التعميم. لا يحل محل PRIME. الحساب في وضع الأدوات برمجي وقد يُستدعى في طلب منفي. لا تعتمد على الإجابات في قرارات مهمة.


---

## Legacy archive

# 1.0.0rc1 Research Preview

Added paired LoRA gradient conflict measurement, independent symbolic Scratch studies, verified local document retrieval, pinned foundation verification and a sanitized release history.

# v0.9.0 — local research, 2026-11-27

- Expanded selected verified training snapshot to 4,107 rows; retained all earlier data.
- Fixed Unicode JSONL record handling and bounded program-grading false negatives.
- Ran actual mixed-domain LoRA, corrected-data, hard replay, Q/V, sign and soft-KL controls.
- Added generation-based early stopping, immutable selection and independent split gates.
- Compared Scratch objectives, modern decoder components and conditional near-1M scaling.
- Compared native/Float32/cache behavior and added licensed MATH/HumanEval diagnostics.
- Added bounded OS-isolated public code execution, PEFT export and tiny CPU loader validation.
- Prepared external CUDA admission; tested installed v0.9 wheel locally.

Consult the measured reports for acceptance status; software changes do not approve weights.

# Change history

## 0.8.0 local research

Added an audited data factory with source manifests and deterministic reference
verification. Added fresh validation, development, confirmation and final groups.
Expanded public evaluation with official templates and explicit budget accounting.

Added clipped LoRA updates, coarsened preservation KL, balanced sampling,
curriculum scheduling, optimizer-state checkpoints and a bitwise resume control.
Added verified local response distillation and a small DPO feasibility path.

Added shared-depth Scratch controls, tokenization measurements, generated-answer
checks, cache-state and numerical diagnostics, and visible-test code search.

Added schema-validated arithmetic calls, bounded API request rates, format retries,
Arabic note normalization, a reviewed wheel and release/reproduction documentation.
Measurements and adoption decisions are recorded in the v0.8 report.

## 0.7.0

Measured mixed-domain LoRA, fresh confirmation, public model slices, Metal cache,
Scratch GRU controls and approved-adapter loading. Preserved earlier checkpoints.

## 0.6.0 and earlier

Added the local web/API package, portable backend preparation, routing research,
corrected assistant masking and separate Scratch experiments. Original commits
and reports remain available under their protected rollback points.
