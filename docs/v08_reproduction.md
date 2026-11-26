# Reproducing v0.8 locally

Use the source commit and the tested package versions in the experiment registry.
Provision the original MLX foundation and the two pinned Qwen3.5 snapshots as
separate local artifacts. Never treat a code archive as an archive of weights.
The private `runtime/v08/paths.json` maps the labels base, four and nine to
operator-provisioned directories. The source release excludes that file.

```bash
export PYTHONPATH=src
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python scripts/rx_v08_data.py --output runtime/v08/data-reproduction
python scripts/rx_v08_eval.py --model "$MODEL" \
  --data runtime/v08/public-fair.json --output reports/v08/reproduction-public.json
python scripts/rx_v08_train.py --model "$MODEL" --data runtime/v08/data-v3 \
  --output runtime/adapters/v08-reproduction-808 --seed 808 \
  --updates 80 --save-every 40 --preserve 0.2
```

The data builder reads the original local GSM8K and MBPP source payloads in
`runtime/v07-corpora`. Their expected SHA-256 values appear in the v0.8 manifest.
It refuses to replace any output directory. Set the original model mapping
before building because token-budget screening uses its tokenizer.

The public fair suite is constructed from the historical v0.7 public IDs and
licensed MBPP/IFEval slices. It changes the output allowance to 1,024 tokens
and uses the official non-thinking templates. Its output allowance, scorer and
prompt hash distinguish this measurement from the historical scores. The
checkpoint gate uses the independently created v0.8 development split.

The training script saves a `step-N.state.json`, adapter weights, optimizer
state, and MLX random state at completed optimizer boundaries. Resume with the
same arguments, output directory and `--resume` pointing at that state JSON.
Dataset and script hashes must match. A stopped experiment retains recoverable
weights. A checkpointed control can compare its final adapter SHA-256 with an
uninterrupted control. Optimizer-state restoration does not promise identical
behavior across different MLX versions or hardware.

Use `rx_v08_distill.py prepare` followed by `collect --model "$TEACHER"` for
training-only teacher qualification. The generated preference pairs carry a
machine-checkable reason. Use `--mode dpo` only with this preference manifest.
The student-distillation data retains the same original training records and
replaces only teacher answers that pass verification.

`rx_v08_scratch.py`, `rx_v08_tokenizers.py`, and `rx_v08_cache_diagnose.py`
produce separate reports. Keep previous experiment directories when changing a
recipe. Final locked data requires a frozen selection and a passed confirmation.
The public comparison and controls cannot automatically activate adapters.
