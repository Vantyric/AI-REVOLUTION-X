# Training

Read the [v0.9 reproducibility guide](docs/v09_reproduction.md) for the audited
launcher, assistant-only masking, retained checkpoints and validation gates.
`scripts/train_adapter.sh` creates experimental weights and
`scripts/eval_adapter.sh` compares a base with a local adapter.

The v1.0 [gradient protocol](configs/v10/gradient-conflict.json) compares
two actual Qwen LoRA runs with matched seeds, token streams and optimizer steps.
Use the recorded data in the research evidence and the commands in the study
report. Scratch experiments train independent PyTorch weights. The symbol
permutation results apply to a restricted task with an explicit operation
interface, and the architecture prior is part of the experiment.

The checkpoint directories include optimizer and RNG state. Use the matching
historical trainer for resume. Promotion requires independent generation
evidence and the operator-controlled approved-adapter manifest.
