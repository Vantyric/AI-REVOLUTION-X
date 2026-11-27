# v0.9 additions

The primary generation comparison uses a frozen 96-case six-domain pilot and
an unchanged 88-case v0.8 retention suite. Different code graders are intentional:
the new primary scorer admits bounded powers/local mutation; the historical
retention scorer retains its exact rules. Repaired grading is not a weight gain.
New 534/529 confirmation/final splits require a frozen passing selection.
Adaptive development confidence intervals are descriptive.

Additional public diagnostics use 14 MATH integer answers and 12 supported
HumanEval functions, greedy 1,024-token limits, no tools, and a bounded AST
worker plus macOS OS sandbox. Full official MATH/HumanEval pass@1 is unmeasured.
Existing v0.8 public results below remain historical, with their own protocol.

Scratch reports all 1,056 canonical held-out addition pairs and a later fresh
391-pair comparison. The full-test extension is disclosed post hoc. Inference
checks compare native vs Float32 vs Float32 prefix-cache outputs on 48 fresh
requests, in addition to preserved v0.8 cache trials. Refer to the
[measured report](docs/v09_research_report_en.md) for counts, resources and limits.

# Benchmark definitions

The public descriptive suite contains 48 GSM8K, 32 BBH ordering, 32 Arabic
MMMLU, 24 supported MBPP and 20 locally scored IFEval examples. Its per-case
output allowance and scoring protocol accompany every report. These are local
slices. The full official benchmarks have not been executed.

The fresh v0.8 development suite contains 88 cases across Arabic math, Python
tracing, strict Arabic instructions, CALC/DIRECT intent, ordering, Iraqi phrase
comprehension and executable Python. A new confirmation has 231 cases and the
final test has 230. Scenario-family grouping is part of uncertainty estimation.

Strict format correctness and post-hoc content diagnostics are labeled separately.
The latter cannot select checkpoints. Programming execution uses the documented
restricted subset and does not establish correctness of arbitrary software.
Visible-test candidate search reserves additional assertions for final scoring.

Efficiency tables report each domain relative to nominal parameter size, observed
peak allocator memory, training sequence tokens and wall time. They do not define
a universal intelligence score. Resource plots show uncertainty and tradeoffs.
Energy and temperature are unavailable.

See the measured report, registry JSON/CSV and reproducible figures for values.
