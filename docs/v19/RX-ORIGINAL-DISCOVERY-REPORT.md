# RX-ORIGINAL-DISCOVERY-REPORT

## اختبار الجسر

تعلمت وحدة GRU تحويل حالة العملية إلى عبارة قصيرة من ثلاث صيغ. الأعداد من 400. يؤدي تصفير الحالة أو تبديلها إلى تراجع واضح. تسمية العملية لا تحل المسألة. تستخدم المقارنة المثالية فئة صحيحة معطاة مسبقاً.


| Seed | State | Zero | Shift | Oracle |
| --- | --- | --- | --- | --- |
| 1901 | 227 | 41 | 40 | 280 |
| 1913 | 253 | 41 | 40 | 400 |
| 1931 | 159 | 26 | 40 | 266 |


## Intervening on the bridge

A 118,040-parameter joint model maps an eight-way state to a phrase via GRU, conditioned on one of three output styles. Exact phrases out of 400 include negative examples. Oracle supplies the correct operation. Zeroing or rotating the state hurts accuracy. This shows dependence on state, not planning or numeric computation. AdamW 0.009, batch 64, 400 steps.


| Seed | State | Zero | Shift | Oracle |
| --- | --- | --- | --- | --- |
| 1901 | 227 | 41 | 40 | 280 |
| 1913 | 253 | 41 | 40 | 400 |
| 1931 | 159 | 26 | 40 | 266 |


B19 is a controlled engineering test of state use. The learned decoder and intent loss share a pathway. Copying a gold label would trivially solve the phrase task. No scientific priority is claimed.

| Source | Year | Paper | Record license | Use |
| --- | --- | --- | --- | --- |
| [2403.08763](https://arxiv.org/abs/2403.08763) | 13 Mar 2024 | Simple and Scalable Strategies to Continually Pre-train Large Language Models | arXiv nonexclusive | Replay and schedule controls |
| [1606.04671](https://arxiv.org/abs/1606.04671) | 15 Jun 2016 | Progressive Neural Networks | CC BY 4.0 | Frozen pathways |
| [2502.02737](https://arxiv.org/abs/2502.02737) | 04 Feb 2025 | SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model | CC BY 4.0 | Data quality and scale |
| [2305.16264](https://arxiv.org/abs/2305.16264) | 25 May 2023 | Scaling Data-Constrained Language Models | arXiv nonexclusive | Exposure counting |
| [2305.07759](https://arxiv.org/abs/2305.07759) | 12 May 2023 | TinyStories: How Small Can Language Models Be and Still Speak Coherent English? | arXiv nonexclusive | Restricted-language evaluation |
| [1807.03819](https://arxiv.org/abs/1807.03819) | 10 Jul 2018 | Universal Transformers | arXiv nonexclusive | Recurrent depth |
| [2006.08381](https://arxiv.org/abs/2006.08381) | 15 Jun 2020 | DreamCoder: Growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning | arXiv nonexclusive | Reusable operations |
| [2312.00752](https://arxiv.org/abs/2312.00752) | 01 Dec 2023 | Mamba: Linear-Time Sequence Modeling with Selective State Spaces | CC BY 4.0 | Future state-space control |
| [2601.18699](https://arxiv.org/abs/2601.18699) | 26 Jan 2026 | Mechanistic Analysis of Catastrophic Forgetting in Large Language Models During Continual Fine-tuning | arXiv nonexclusive | Representation versus behavior |
| [2604.19052](https://arxiv.org/abs/2604.19052) | 21 Apr 2026 | Cell-Based Representation of Relational Binding in Language Models | CC BY 4.0 | Role binding |
| [2502.05171](https://arxiv.org/abs/2502.05171) | 07 Feb 2025 | Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach | arXiv nonexclusive | Additional passes |
| [2606.08644](https://arxiv.org/abs/2606.08644) | 07 Jun 2026 | A retrieval conditioned rebinding circuit for dynamic entity tracking in large language models | CC BY 4.0 | Changing identity links |
| [2203.15556](https://arxiv.org/abs/2203.15556) | 2022 | Training Compute-Optimal Large Language Models | arXiv nonexclusive | Measure size against data budget |
| [1711.00350](https://arxiv.org/abs/1711.00350) | 2017 | Generalization without Systematicity | arXiv nonexclusive | Separate template and composition |
| [1912.09713](https://arxiv.org/abs/1912.09713) | 2019 | Measuring Compositional Generalization | arXiv nonexclusive | Group by construction |

