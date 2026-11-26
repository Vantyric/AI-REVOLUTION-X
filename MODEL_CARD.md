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
