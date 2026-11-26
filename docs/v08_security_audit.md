# Targeted security and reliability audit

The API accepts a text prompt and a boolean tool flag. Clients cannot select
filesystem paths, models, adapters, shell commands or executable modules.
The server validates content type, JSON shape, Unicode, body length, prompt
length, context size and output budget. Bearer-token comparison is constant-time.
The CLI binds to loopback. Operator-provisioned reverse proxy and authentication
are required for an external service.

The v0.8 application adds a bounded global request window with a default of
60 authenticated valid requests per minute. `RX_MAX_REQUESTS_PER_MINUTE` accepts
1 through 600. Rate-limit replies carry Retry-After. The concurrent model lock
returns service-unavailable rather than queuing unbounded model work. Logs omit
raw prompts and exception bodies. Browser responses include a restrictive CSP.

The structured calculator accepts exactly a calculate operation with an
expression string. It runs a bounded arithmetic AST with no module, file or
shell access. Malformed model control tags trigger one format retry, then an
error. Model text cannot authorize a tool. Generated Python is assessed in the
existing restricted-AST subprocess with a timeout and CPU limit. This supports
only the explicitly documented Python subset.

The memory database contains explicit local notes. The data factory reads only
named corpora and authored synthetic data. It never reads the notes database or
user conversations. Arabic normalization is covered by retrieval and deletion
regression tests. Prompt injection in natural-language notes remains a model
behavior risk. Delimiting notes does not establish complete resistance.

## Dependency advisory review

On 26 November 2026 the local environment contains PyTorch 2.15.0, MLX 0.32.4
and Jinja2 3.1.6. A targeted review checked the following original advisories.
This review is scoped to named advisories and does not establish complete
vulnerability-database coverage.

| Advisory | Affected boundary from original source | Local observation |
|---|---|---|
| [PyTorch file-read advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83) | Patch listed as 2.15.0 | Installed 2.15.0 |
| [PyTorch weights-only advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p) | Affected through 2.9.1, fixed from 2.10.0 | Installed 2.15.0 |
| [MLX NumPy loader advisory](https://github.com/ml-explore/mlx/security/advisories/GHSA-w6vg-jg77-2qg6) | Affected through 0.29.3, patch 0.29.4 | Installed 0.32.4 |
| [Jinja attr advisory](https://github.com/pallets/jinja/security/advisories/GHSA-cpwx-vrp4-4pq7) | Affected through 3.1.5 in the source advisory | Installed 3.1.6 |

Transformers runs with local files, safetensors and remote-code trust disabled.
Scratch .pt checkpoints loaded during research are generated within this
project. Their SHA-256 hashes are recorded. Tensor-only checkpoints and trusted
provenance remain relevant even with the reviewed library versions. Upstream
model-loading guidance is linked in the research ledger. No exploit payloads or
untrusted checkpoints were executed during this audit.

Release preparation scans the proposed source archive for credentials, private
runtime files, personal absolute paths and unexpected binaries. A publication
requires the repository owner and visibility to be confirmed. Full Linux/GPU
acceptance remains deferred by the user. Complete adversarial language-model
safety evaluation, native-speaker review and broad dependency scanning remain
open research/release work.
