# User guide

The web UI supports model generation, calculator requests and optional document
context. For the calculator, enable verified arithmetic and enter an arithmetic
expression. The response identifies its source. For model generation, set
`RX_BACKEND=mlx` and `RX_MODEL` to a verified local model directory as described
in [Installation](INSTALLATION.md).

Set `RX_DOCUMENT_DIR` before starting the service to index UTF-8 `.txt` and
`.md` documents. It reads regular files from that directory at startup. It
allows up to 64 files, 256 KiB per file and 2 MiB total. Restart after changing
the corpus. Only the operator can select the directory. Use a dedicated folder
with material appropriate to disclose to local API callers. Select the document
option, include the relevant name or keyword and review the numbered sources.
Search uses lexical matches in Arabic and English. The model may misread a
passage or follow text in it, so check the original for consequential use.
PDF and office documents need prior text extraction.

For terminal chat, run `revolution-x chat --help`. The CLI supports recent
conversation history and explicit note management in the local SQLite memory
store. Browser requests currently use the single-turn HTTP API.
