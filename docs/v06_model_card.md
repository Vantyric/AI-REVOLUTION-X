# Model card

**Base:** Qwen3-4B-Instruct-2507 (Qwen, Apache-2.0), MLX community 4-bit revision
`50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` in local experiments.

**Experimental weights:** rank-8 LoRA over four layers. Training and evaluation
are described in the [reproduction guide](v06_reproduction.md). The adapters
target a four-label routing task in English and Iraqi Arabic with replay from
the prior training set. Classifying a request as LOOKUP does not execute a search.
The model can choose the wrong category or produce unsupported output. Treat
results as limited to the specified datasets, prompt policy and package versions.

**Serving defaults:** the operator provisions a base model explicitly. Adapter
weights are saved per experiment and the application does not activate them.

See [measured findings](v06_measured_ar.md). The larger learning rate improved
observed routing on the second confirmation split from 18/40 to 29/40.
Its 95% paired grouped interval crossed zero and the adapter lost seven
DIRECT cases which the base answered correctly. Training artifacts remain
research candidates. The explicit MLX routing CLI requires a local base and
adapter directory, and emits only the classification label.
