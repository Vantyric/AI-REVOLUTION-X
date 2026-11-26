# Local API contract

GET /healthz reports readiness, backend name and project version. The bundled
web UI is served from /. POST /v1/answer accepts a JSON object containing prompt
and an optional use_tools boolean. A configured RX_API_TOKEN requires a Bearer
authorization header for answers.

A successful reply contains answer, source, backend and elapsed seconds. Source
identifies model output, an explicit calculator result or a model-format retry.
The model and adapter are configured by the operator. Client messages cannot
choose paths or activate checkpoints.

The server bounds bodies to 16,384 bytes, prompts to 4,000 characters and model
inputs to 2,048 tokens. The operator may set RX_OUTPUT_TOKENS from 1 to 2,048.
The global request allowance defaults to 60 per minute and can be set from
1 to 600 through RX_MAX_REQUESTS_PER_MINUTE. Rate limiting returns status 429
with Retry-After. Model contention returns 503. Invalid repeated control-tag
output returns 502 without disclosing the raw invalid content.

The service CLI binds to loopback. External access needs a provisioned deployment,
authentication and a TLS endpoint. The Linux/CUDA acceptance kit uses the same
API with a read-only local model volume. External full-model tests are pending.
