# Installation and operation

The measured research environment uses Python 3.12 on macOS arm64. Install the
project's mac and scratch extras in an isolated environment. Exact local package
versions are recorded in requirements/macos-v08.lock. Provision the licensed
model snapshots separately and verify their hashes before inference.

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[mac,scratch,test]'
.venv/bin/python -m pytest -q
.venv/bin/python -m revolution_x.serving --port 8000
```

The default server provides the explicit calculator path. Set RX_BACKEND=mlx
and RX_MODEL to a local MLX snapshot for model-backed answers. RX_API_TOKEN
configures authentication. RX_OUTPUT_TOKENS bounds generation. Approved
adapters load only from an operator-set approval manifest with matching hashes.
The web interface and API use the same backend.

The portable extra provides Transformers and PyTorch. Provision a compatible
full Transformers safetensors snapshot for that backend. A quantized MLX
snapshot cannot serve as a full Transformers checkpoint. The CUDA compose
configuration mounts the snapshot read-only and requires CUDA at startup.
The full external acceptance test is deferred. Windows installation and GPU
execution have not been measured in this local release.

Code and model repositories store artifacts. Persistent inference requires a
running process and allocated hardware. No hosting subscription is active.

## Verified Apple Silicon foundation

From a source checkout with the MLX dependencies installed:

```sh
python -m pip install '.[mac]'
PYTHONPATH=src python scripts/rx_v10_provision.py --download-to models/qwen3-4b
RX_BACKEND=mlx RX_MODEL=models/qwen3-4b revolution-x-serve --port 8000
```

For an existing snapshot use `--verify-local` in place of `--download-to`.
After provisioning, set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` for offline
operation. Set `RX_DOCUMENT_DIR` as described in [User guide](USER_GUIDE.md)
to enable local document retrieval.
