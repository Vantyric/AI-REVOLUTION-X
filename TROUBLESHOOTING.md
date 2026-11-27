# Troubleshooting

- If the terminal launcher cannot load MLX, verify Apple Silicon and install
  the `mac` extra in the active virtual environment.
- If model verification fails, compare the named file to the pinned manifest.
  Provision the revision in a fresh directory and verify it before serving.
- A document option appears when the server has both a document directory and a
  model backend. No lexical match returns 422. Try a precise name from the source.
- A 401 response requires the configured Bearer token. A 429 response includes
  `Retry-After`. When a model is busy, wait and retry the request.
- Validation failures can include a sample longer than the audited token limit.
  Correct or exclude the sample and record a new dataset manifest.
- Keep the original source, config and state hashes when resuming an experiment.
  Immutable outputs require new paths for reruns.
