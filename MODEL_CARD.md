---
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: mlx
license: apache-2.0
language:
  - ar
  - en
tags:
  - lora
  - mlx
  - research
pipeline_tag: text-generation
---

# 1.0 Research Preview selection

The pinned Qwen3-4B-Instruct-2507-4bit remains operational. Both v1.0 experimental LoRA adapters failed the fixed selection rules. The independent learned symbol-copy models address a restricted task and ship as research weights.

# v0.9 research status

Operational serving retains the unchanged Qwen3-4B-Instruct-2507-4bit reference.
No local research adapter is automatically approved. The v0.9 report records
all weight changes, protected-domain losses and fixed acceptance decisions.
Principal updates target all linear modules of the last four layers (1,835,008
trainable values); a Q/V-only control has 327,680 values. Rank is 8, direct MLX
scale is 8. PEFT export therefore uses alpha=64, A/B transposes and exact target
paths. The upstream Transformers base revision must be pinned before external
loading. Quantized MLX and floating HF outputs are not proven equivalent.

Research Scratch weights are separate MIT synthetic two-digit-addition models,
with 117,504 or 942,336 parameters; the modern comparison has 115,008. They
are not Arabic chat models or general reasoning systems. See
[measured v0.9 outcomes](docs/v09_research_report_en.md).

# REVOLUTION-X v0.8 research adapters

The operational foundation is Qwen3-4B-Instruct-2507, provisioned through the
MLX Community 4-bit conversion. Qwen owns the pretrained foundation. The local
adapter runs update small low-rank factors on that foundation. The project
records a separate SHA-256 for every trained checkpoint and optimizer state.

The principal local SFT recipe adapts four Q/V layer pairs with rank eight,
direct MLX multiplier eight, zero dropout, gradient accumulation two, clipping
at norm one, cosine learning rate decay and AdamW. Two seeds test variation.
A coarsened base-distribution KL penalty has a matched zero-coefficient arm.
Curriculum and verified response-distillation arms are separately labeled.
The small DPO arm uses training-only verified preferences.

Use the v0.8 measured report and experiment registry for acceptance decisions.
Generation scores, domain losses, resource use and negative outcomes determine
status. No experimental adapter is approved through this card alone. The serving
loader requires an operator-controlled manifest and a matching evidence report.

Potential uses include local reproducible research, instruction-following
experiments, Arabic data audits and computational-efficiency comparisons.
The data lacks comprehensive native-speaker review and broad safety evaluation.
The toy Scratch checkpoints belong to an independent training track and have
separate evidence. They do not contain Qwen weights.

The project code is MIT. These additive Qwen adapter artifacts retain Apache-2.0
base attribution. Data-source notices and the exact training manifests must
accompany any approved distribution. Public publication and hosting remain
subject to the repository owner's authorization.
