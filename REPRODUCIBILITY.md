# v0.9 reproduction

Start from `caf7fee83c1aad41c1535c3f3525df8300af9ff2`, preserved by
`safety/pre-v09-caf7fee`. Source, training weights, optimizer/RNG state and
evidence have separate local review archives with SHA-256 manifests.
Use [v0.9 reproduction](docs/v09_reproduction.md),
[fixed protocol](docs/v09_protocol.md) and the final delivery receipt.
The independent Scratch run reproduces the recorded seed-909 tensors exactly
on the measured CPU stack. A tiny CPU Qwen3 model loads the PEFT export and
verifies projection equivalence; full Linux/CUDA execution is deferred.

# Reproducibility

The v0.8 starting point is Git commit 8dbc90c, protected by
safety/pre-v08-8dbc90c. Older bdeb0ca and c35e12e remain in history.

Use docs/v08_protocol.md for the frozen gates and docs/v08_reproduction.md for
local execution. Experiment reports include source, model, data, dependency,
checkpoint and resource fingerprints. Preserve both the JSON registry and the
per-request generation journals when reviewing a result.

SFT compares two independent seeds. Preservation ablation and the curriculum
arm retain explicit optimizer budgets. Curriculum ordering changes the sampled
token count and is reported with that count. Distillation changes only verified
training responses. DPO is a small feasibility trial. A successful loss curve
must still pass generation evaluation.

The final independent test requires a frozen candidate and a passed confirmation.
Historical v0.7 confirmation sets are exposed research artifacts. Public slices
can have upstream pretraining contamination and do not substitute for the local
gates. Family-group bootstrap controls correlation among synthetic variants.

The tested resume control is bitwise equal on the recorded Mac and software
versions. Cross-platform bitwise identity is unverified. Report any differences
when reproducing on different MLX kernels, hardware, templates or quantization.
