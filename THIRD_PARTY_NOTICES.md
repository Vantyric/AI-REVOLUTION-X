# Third-party attribution

| Component | Origin and terms | Role |
|---|---|---|
| Qwen3-4B-Instruct-2507 | Qwen, Apache-2.0 | Operational pretrained foundation |
| Qwen3.5-4B and Qwen3.5-9B | Qwen, Apache-2.0 | Measured alternatives and local teacher |
| MLX model conversions | MLX Community, preserve upstream Apache-2.0 notices | Provisioned local quantized snapshots |
| GSM8K | OpenAI, MIT | Official training examples with checked arithmetic annotations and separate public test slice |
| MBPP | Austin et al., Google Research, CC BY 4.0 | Official split IDs, code and reference assertions |
| BIG-Bench Hard | Suzgun et al., MIT | Public ordering slice |
| IFEval | Google Research, Apache-2.0 | Local deterministic constraint subset |
| MMMLU | OpenAI, MIT | Arabic public question slice |

Source URLs and SHA-256 values are recorded in data manifests and the v0.7
protocol. The project MIT license covers original project code. Distributing
base weights or derivatives requires their own notices. Generated teacher
responses retain their question-source lineage and teacher revision. A passing
verifier establishes only the documented result or code assertions.

MBPP attribution: Jacob Austin et al., Google Research, *Program Synthesis with
Large Language Models*. The selected training/evaluation rows and executable
reference assertions originate from
[the MBPP dataset](https://huggingface.co/datasets/google-research-datasets/mbpp)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Local derivatives
add chat instructions, filtering, verified targets and split metadata. Source
task identifiers and dataset hashes are preserved in the data manifests.

Dependencies are installed separately under their respective licenses. The
source review archive excludes pretrained weights, local databases and private
model paths. Scratch model weights are trained within this project from the
specified synthetic corpus. The architecture uses established Transformer
components and depth sharing from prior research.

v0.9 adds public diagnostic slices from [OpenAI HumanEval](https://github.com/openai/human-eval)
and the [OpenAI PRM800K MATH test split](https://github.com/openai/prm800k), both
under their included MIT notices. Full upstream files, download URLs, exact
SHA-256 values and local protocol changes accompany the research evidence.
MLX-to-PEFT adapter format export retains Qwen's Apache-2.0 attribution; no
foundation tensor is included. The independent Scratch checkpoints use original
synthetic addition data under MIT. RMSNorm/RoPE/GQA/SwiGLU and weight tying are
established methods, not claimed inventions of this project.
