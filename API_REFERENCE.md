# API reference

The local HTTP service offers `GET /healthz`, the bundled UI and
`POST /v1/answer`. Send JSON with `prompt` and optional boolean flags
`use_tools` or `use_documents`. Choose at most one of those modes. Ordinary
model prompts accept up to 4,000 characters and 2,048 input tokens. Document
questions accept up to 1,200 characters, leaving space for retrieved text.
The body limit is 16 KiB. Use a Bearer token when the operator sets `RX_API_TOKEN`.
Rate limiting returns HTTP 429 and `Retry-After`.

```sh
curl -fsS -H 'Content-Type: application/json' \
  --data '{"prompt":"21 * 4","use_tools":true}' \
  http://127.0.0.1:8000/v1/answer
```

Responses contain `answer`, `source`, `backend` and `seconds`. Document mode
adds `passages`, with backend-assigned numbers, basenames and one-based sections.
These are the excerpts supplied for grounding. The model's textual citation
claims require their own verification. See [User guide](USER_GUIDE.md).
