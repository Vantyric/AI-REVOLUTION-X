# CPU verification — 2026-11-23

These are **measured execution outputs in the present Linux CPU container**, not measurements of the MacBook Pro M4 Pro.

- Python/PyTorch unit tests: **17 passed** (`PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q`).
- `python -m compileall -q src scripts tests`: passed.
- `bash -n scripts/*.sh`: passed.
- Local editable package install (`pip install -e . --no-deps --no-build-isolation`): passed; CLI doctor/help executed.
- `revolution-x doctor` reports `platform=linux`, `architecture=x86_64`, `mps_available=false`, `mlx_lm_installed=false`; these values do **not** describe the Mac.
- Arabic source preservation: all 120 prompt/answer records exactly match the original ZIP generator.
- English demo splits: 160/20/20; Arabic demo splits: 80/20/20. Manifest consistency and disjoint questions validated.
- Scratch weight training: CPU, 21,728 parameters, 150 steps, seed 1234, batch 8, context 24, no pretrained model.
- Measured initial sampled train NLL at step 1: **5.5278**; train at step 150: **3.0488**.
- Measured validation NLL: **3.03386**; test NLL: **3.05100**; test perplexity: **21.13648**.
- Trained checkpoint and optimizer state: `artifacts/revolution_x_scratch_cpu_demo_v0.1.pt`. SHA-256: `076c7f4a228266c17d34a28b380dad61423a3cb177e3df4a086c9fdfdc68301c`.
- Generated sample: produced mostly nonsense bytes. **Not** verified arithmetic competence.
- Qwen3-4B MLX baseline execution: **not run** (no Apple Silicon, no MLX weights).
- Real QLoRA on Mac: **not run** (hardware access not available). No LoRA checkpoint claimed.

See `measured_scratch_cpu_2026-11-23.json` for the full machine-generated training record, exact command, and data hashes.
