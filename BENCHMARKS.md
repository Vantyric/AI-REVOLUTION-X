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
