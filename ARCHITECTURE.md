# Architecture and trust boundaries

The operational foundation remains the pinned Qwen3-4B-Instruct-2507 MLX
snapshot. Software release numbers do not approve experimental model weights.
The CLI/API use operator-selected local models. The approved-adapter loader
requires a matching evidence manifest. Clients cannot select filesystem paths.

```mermaid
flowchart LR
  A[Licensed corpora and authored tasks] --> B[Verification and split contracts]
  B --> C[MLX LoRA experiments]
  C --> D[Fresh development and retained capability gates]
  D --> E[Sealed confirmation and final evaluation]
  E --> F[Operator controlled model registry]
  F --> G[Local chat API and CLI]
  H[Independent byte Scratch data] --> I[CPU architecture and objective experiments]
  I --> J[Exact unseen pair generation tests]
```

v0.9 adds an LF-aware JSONL reader, full-response replay experiments and a
separate Scratch implementation with RMSNorm, rotary positions, grouped query
projections, SwiGLU and tied embeddings. These are established components,
not claims of architectural novelty. At width 64 the modern variant is close
in parameter count to the existing decoder; its attention expands grouped
keys/values during computation and does not demonstrate a cache-storage gain.

The research Python executor allows a bounded AST, checked primitives and
local list/set operations in an isolated subprocess. Public-code diagnostics
add a macOS profile blocking network, file writes, process forks, Mach lookup
and personal-file reads, with only the worker sources exempted. This does not
provide arbitrary Python execution. Unsupported syntax fails closed.

MLX experiments serialize through one Metal lock and guard allocator memory,
reclaimable memory, swap and RSS. Native and Float32 inference are measured
separately; caches and precision changes remain opt-in. Full Linux/CUDA
acceptance requires the separately prepared external host kit.

Original research: [GQA](https://arxiv.org/abs/2305.13245),
[RoFormer](https://arxiv.org/abs/2104.09864). The v0.9 report distinguishes
training changes, evaluation repairs, inference effects and unmeasured work.

## v1.0 optional document retrieval

```mermaid
flowchart LR
    Operator["Operator's UTF-8 text directory"] --> Index["Bounded lexical index"]
    Question["Explicit document request"] --> Index
    Index --> Excerpts["Numbered untrusted excerpts"]
    Excerpts --> Model["Local model"]
    Model --> Response["Answer plus supplied excerpt provenance"]
```

Document mode and arithmetic are separate request choices. Document text is
passed to the model as context. The document request never enables a tool.
