# RX 1.9 · ARCHITECTURE

Cognition 1.9 · 1,001,440 parameters · seed 1901 · step 5120. Character Transformer with three 176-wide blocks, four heads, tied embeddings, 256 positions. 16/29 exact on **selection** paraphrases. No claim of general reasoning or superiority to protected PRIME. See docs/v19 for failures. The optional intent network has 98,744 parameters and calls ordinary integer arithmetic. It can misroute negated requests.

النموذج مستقل من الصفر. طابقت إجاباته 16 من 29 صياغة استُعملت لاختيار الوزن، وهذا لا يثبت التعميم. لا يحل محل PRIME. الحساب في وضع الأدوات برمجي وقد يُستدعى في طلب منفي. لا تعتمد على الإجابات في قرارات مهمة.
Independent streams generated characters. Each turn stands alone. Tools tries an integer operation before generation. Research shows the predicted intent and an uncalibrated score. Learning offers one isolated 80-step digit classifier trial per process with consent. Use even or high. Trials stay under runtime/sessions and are never loaded automatically. Synergy and Reference need explicit confirmation. Reference requires a separately licensed compatible small local Qwen3 safetensors directory in RX_REFERENCE and optional Transformers. This path is unverified in the public build. The historical MLX downloads are separate. Do not expose this single-user service to a network.

اختر Independent للتوليد، أو Tools لتجربة 81 + 9، أو Research لفحص النية. الرسائل مستقلة وقد لا يولد النموذج نصاً مفيداً. اكتب «طور نفسك» لعرض خيار اختبار الزوجية ثم وافق فقط إذا أردت تدريب مصنّف صغير معزول. لا تتغير أوزان المحادثة. المرجع اختياري وغير مرفق. الزر يوقف استقبال البث وقد تُكمل العمليات القصيرة عملها قبل كشف الانقطاع.


---

## Legacy archive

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
