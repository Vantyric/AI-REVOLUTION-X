# Research ledger for the local v0.8 program

Reviewed on 26 November 2026. Entries name testable interventions. Local results
are linked to machine-readable reports as each run completes. The implemented
small-scale experiments establish no architectural novelty.

| Primary source | Technique and local hypothesis | Resources and compatibility | Experiment and status |
|---|---|---|---|
| [LoRA, Hu et al.](https://arxiv.org/abs/2106.09685) | Freeze quantized base weights and update small factors. Test whether balanced verified SFT improves protected skills. | Installed MLX-LM supports quantized linear LoRA. Train four Q/V layer pairs at rank eight. | Two seeds and checkpoints, `rx_v08_train.py`. |
| [Rank-stabilized LoRA, Kalajdzievski](https://arxiv.org/abs/2312.03732) | Rank-dependent scale can affect learning. MLX uses the multiplier directly, so alpha/r must be converted explicitly. | No extra base copy. A matched scale/rank ablation is required. | Reviewed. Main rank-eight run uses an explicit multiplier of eight. It is ordinary LoRA. |
| [DPO, Rafailov et al.](https://arxiv.org/abs/2305.18290) | Prefer independently verified answers over failing controls relative to the original model log probabilities. | Sequential reference caching avoids a second resident model. Two differentiable response passes increase work. | Small training-only preference feasibility arm. |
| [ALBERT, Lan et al.](https://arxiv.org/abs/1909.11942) | Share block parameters to lower storage. | CPU toy causal decoders. Direct layer sharing works in PyTorch. ALBERT itself is an encoder. | Two seeds, fixed-width and parameter-matched controls in `reports/v08/architecture-lab.json`. |
| [Recurrent depth, Geiping et al.](https://arxiv.org/abs/2502.05171) | Reusing a block can alter the parameter/compute tradeoff. | Tiny shared-depth decoder is feasible. Frontier-scale pretraining is outside this experiment. | Shared depth two tested. Dynamic halting and scale-dependent reasoning are untested. |
| [ISO-LoRA, Zhu et al.](https://arxiv.org/abs/2609.12123) | Optimizer geometry can affect utilization of a fixed adapter rank. | Spectral optimizer needs an independently checked MLX implementation and comparable update budget. | Recent work reviewed. Implementation deferred while the base SFT and forgetting controls are measured. |
| [MLX-LM official implementation](https://github.com/ml-explore/mlx-lm) | Inspect actual template, caching, quantization and adapter support. | Installed MLX 0.32.4 / MLX-LM 0.32.2. LoRA and DoRA modules exist. This release has no packaged DPO trainer. | Local trainer implements explicit assistant masking, gradient clipping, coarsened preservation KL and optimizer checkpoints. |
| [Qwen3.5-9B official model card](https://huggingface.co/Qwen/Qwen3.5-9B) | Qualify a local teacher by task-specific verified accuracy. | Apache-2.0 weights. Run separately from the student within the 24 GB machine. | Teacher rejection sampling records task outcomes and retains source attribution. |

The preservation term compares the base distribution and current distribution
at training-only prompt prefixes. It retains 32 token bins and one residual bin.
This is a coarsened next-token KL measurement and does not constrain the entire
conditional distribution at every reasoning step. Its ablation is necessary.

Response distillation uses final-answer or executable-assertion verification.
A passing final answer cannot validate every sentence of the generated
explanation. The exported data records this limitation. Preference learning
uses answer correctness as the preference source. Large-scale RL, GRPO,
logit distillation between different tokenizers, EWC, mixture of experts,
state-space kernels and full 4B fine-tuning remain untested.
