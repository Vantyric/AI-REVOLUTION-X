# RX 1.9 · SECURITY

Keep the server on loopback. Do not proxy to LAN or paste sensitive data. Verify the release SHA-256 list before running code. Report issues privately via GitHub security reporting if enabled and never post secrets or private examples.

أبقِ الخادم محلياً وتحقق من البصمات قبل التنفيذ. لا تشارك الأسرار أو بيانات الاختبار الخاصة في البلاغات.


---

## Legacy archive

# Document retrieval

Opt-in retrieval limits input formats, sizes and paths. The operator selects the corpus. Source text is handled as untrusted context with reserved delimiters escaped. Retrieval mode supplies no executable tools. Read the user guide for disclosure boundaries.

# v0.9 code verification

The new public code diagnostic combines an AST allowlist, isolated Python flags,
time/operation bounds and a macOS sandbox profile that denies network, writes,
process forks and personal-path reads. Trusted probes demonstrated blocked
project reads, temporary writes and loopback connections; a valid worker still
runs. The initial deny-default profile failed to launch and is recorded.
This is a restricted verifier, not a general arbitrary-code execution service
or a complete security audit. Preserve the frozen primary/retention grader
semantics when reproducing reported scores. Linux needs a separately reviewed
OS/container sandbox before generated-code execution.

# Security

Report a reproducible issue privately through the repository's security advisory
channel once enabled. Include the affected revision and a sanitized reproduction.
Do not attach tokens, model caches or private prompts. The serving interface takes
plain text and optionally evaluates a bounded arithmetic expression. Production
deployments need the reverse proxy controls in the deployment guide.
