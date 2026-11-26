# Architecture experiments

The Qwen adaptation path retains its pretrained tokenizer, quantization and
architecture. LoRA modifies selected attention projections. The product can
load approved additive adapters without destructively merging base snapshots.

The independent Scratch lab builds a two-pass causal decoder with tied token
embeddings and output weights, learned positional embeddings, pre-norm attention
blocks and GELU feed-forward layers. The shared arm calls the same block twice.
The baseline owns two independent blocks. Both execute the same depth at the
same width in the fixed-compute comparison.

The width-64 independent model has 120,576 parameters. Sharing at width 64 uses
70,592 parameters. A separately labeled width-88 shared model has 122,408
parameters. Wider matrices change arithmetic work. Parameter matching is
approximate and cannot establish equal FLOPs. Every arm receives the same token
stream and optimizer steps within each seed.

Checkpoint hashes, held-out NLL and generated addition correctness are retained.
Byte/BPE/Unigram tokenizer studies apply only to this independent track. None
replaces the tokenizer of the pretrained Qwen models. Established layer sharing
and Transformer components are attributed in the research ledger.
