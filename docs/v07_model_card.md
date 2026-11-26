---
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: mlx
language:
  - ar
  - en
tags:
  - qlora
  - research
  - arabic
---

# REVOLUTION-X v0.7 research adapters

The local base is the MLX 4-bit conversion of Qwen3-4B-Instruct-2507, revision
`50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`. Its upstream license is Apache-2.0.
The project source is MIT. Review the separate terms and attribution for inputs
before redistributing derived artifacts. The training inputs include MIT GSM8K,
CC BY 4.0 sanitized MBPP, and original Arabic and English examples. Evaluation
also uses MIT BBH and MMMLU and Apache-2.0 Google IFEval. See the linked dataset
cards in the [reproduction protocol](v07_protocol.md).

## Measured scope

The selected mixed SFT checkpoint preserved DIRECT at 24/24 and improved
CALC intent from 0/24 to 18/24 on the 120-item, 24-group local test. The combined
paired gain was +14.17 percentage points (grouped 95% interval +10.0 to +17.5).
Python tracing fell from 8/24 to 7/24. The constrained MBPP execution slice
changed from 10/24 to 11/24. Extended BBH fell from 21/32 to 20/32. These mixed
results failed the deployment gate. Release scope is research, with no default
activation in chat. The calculator is a separate deterministic component.

## Reproduction and boundaries

The experiment uses LoRA rank 8 on the last four layers, two training seeds,
corrected target masking, and fingerprinted inference inputs. Quantization and
native chat formatting can affect generation. Compare to the pinned base
under the same protocol and report group-level uncertainty. Hosted evaluation,
Linux CUDA full-model acceptance, and public distribution are deferred.
Do not present this model card as a published Hub repository or as proof
of broad intelligence improvements.
