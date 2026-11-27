# Hardware requirements

The measured MLX machine is a MacBook Pro with M4 Pro, 12 CPU cores, 16 GPU
cores and 24 GiB unified memory. The pinned 4-bit 4B snapshot is a multi-GB
download. Leave space for Python dependencies, checkpoints and training evidence.
The laptop experiments gate on reclaimable host memory and allocator limits.
See the measured report for actual peaks.

Calculator and document indexing run on CPU. Document generation requires an
enabled inference backend. Scratch experiments use CPU PyTorch. The portable
Transformers backend supports a locally provisioned compatible snapshot and can
require CUDA using `RX_REQUIRE_CUDA=1`. Full Linux/CUDA acceptance needs a
separate suitable host and is pending.
