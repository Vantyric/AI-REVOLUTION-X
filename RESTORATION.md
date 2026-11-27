# Restoration

Verify SHA-256 against the delivery manifest before installation or extraction.
Keep the source commit, tag, research weights and evidence together. The base
can be provisioned from the pinned upstream snapshot. Use the snapshot manifest
in `configs/v10/foundation-mlx.json` to verify every model/config/tokenizer file.

The local independent recovery point is `safety/pre-v10-f8ec218`. Restore to a
new directory using the archived source and weight manifests. Preserve the
original private optimizer and RNG artifacts. For reproducibility, the payloads
held for independent language-model confirmation belong in a private archive.

A public Release recovery requires a new checkout and dependency environment,
external downloads of release assets and the upstream foundation, and tests
of actual generation and resume. Local extraction tests alone do not establish
GitHub recovery. Keep local originals until external restoration has been
verified and the cleanup list is approved.
