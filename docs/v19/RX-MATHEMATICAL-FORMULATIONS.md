# RX-MATHEMATICAL-FORMULATIONS

Historical H1–H6 and N1–N22. No novelty claim. New intervention B19 measures exact phrase accuracy at z versus its cyclic shift with z = softmax(g(question)), h₀ = Wz + embedding(language). Arithmetic answers are never used as decoder labels here.

| ID | Name | Form | Study | Finding |
| --- | --- | --- | --- | --- |
| H1 | Adaptive State Evolution | d(t)=1+2·I[pmax(t)≤τ] | continuation | Reuse intermediate h instead of rerunning the first round. Four losses. |
| H2 | Knowledge Geometry | s=exp(−100(1−cos(u,q))) | discovery.geometry | Cosine neighbors over features, E or both. Operation ID only. |
| H3 | Cognitive Compression | BPB=ΣNLL/(bytes·ln2) | scale | Target, byte and time budgets kept separate. |
| H4 | Reversible Learning | P′=P−PxxᵀP/(−1+xᵀPx) | discovery.inverse | Reverse 32 rank-one updates on a 20D ridge estimator. |
| H5 | Emergent Operations | (digit,c′)=f(Ea+Eb,c) | digits | Teach local digit transitions and test long compositions. |
| H6 | Dynamic Intelligence Allocation | argmaxᵢ zᵀwᵢ−λᵢ | budget | Compare learned gain and confidence under shift. |
| N1 | Shared Sparse Knowledge | W′=W⊙topk(abs W) | discovery.sparsity | Top magnitude versus random masks. Dense kernels still used. |
| N2 | Semantic Equivalence Reuse | key(w)=alias.get(w,w) | binding | Gloss versus raw surface and rotated entity. |
| N3 | Parallel Associative Computation | X=pad(x₁,…,xᵦ) | parallel | Compare six batch widths with cancellation. |
| N4 | Adaptive Knowledge Factorization | Wᵣ=UᵣΣᵣVᵣᵀ | student | Truncated SVD versus small student. |
| N5 | Evidence-Guided Parallel Reduction | merge(a,b)=union of max-version ties | lab.evidence | Full ties versus lossy reduction. No parallel speed claim. |
| N6 | Learning Cost Frontier | max accuracy(t) subject to t≤T | scale | Train-only cut at 1.7 seconds versus equal targets. |
| N7 | Power Extension with Change-point Probes | y=x+a·max(0,x−t)^p | discovery.probes | Piecewise linear recovery versus quadratic failure. |
| N8 | Periodic Endpoint Aliasing | miss=I[∀i∈S,yᵢ=0] | discovery.probes | Fixed, scattered and adaptive samples on periodic changes. |
| N9 | Universal Operator | z=Σᵢ vᵢ·roleᵢ | digits / binding | Finite operation transfer. No universal operator claim. |
| N10 | Cognitive Graph | F′=unique(adj[F]) minus visited | lab.routes | Two-front versus fitted search ordering. |
| N11 | Evidence Preservation | R(q)={(i,b) at revision max v} | lab.evidence | Retain all tied sources at maximum revision. |
| N12 | Functional Learning | L=CEnew+2 KL(old ∥ new) | grow-functional | Coefficient 3 instead of 2 and a projection control. |
| N13 | Compositional Binding | z=Σ match(q,w)·sign(op)·v | binding / follow | Unseen names and verbs with and without definitions. |
| N14 | Learned Skill-to-Language Bridge | p(yₜ)=softmax(E·GRU(h,z,y<t)) | binding / copy | Compare recurrent generation against explicit magnitude slot. |
| N15 | Knowledge Conservation | min CE + 3 KL, lost = 0 | grow | KL reduces losses without attaining zero. |
| N16 | Progressive Cognitive Expansion | ΔP = Pbranch − Pparent | dense / core | Close added parameter count, unequal compute and priors. |
| N17 | Dual-State Intelligence | p(y&#124;z,lang,style) | copy / concept | Slot solves limited forms, extra scaffolding required. |
| N18 | Minimal Sufficient Thinking | L0 + αLf + .0144d | discovery.states | Compare widths for fixed α. Cost proxy only. |
| N19 | Semantic Binding Invariance | f(πx) = π f(x) | binding / follow | Identity transfer conditional on grammar, ordering fragile. |
| N20 | Neural Knowledge Consolidation | W = Ur Σr Vrᵀ | student | Rank eight preserves totals. Soft student weaker. |
| N21 | Marginal Intelligence Allocation | U = 2p − 1 − λt − μm | budget | Learned gain better in distribution. Wrong activations remain. |
| N22 | Internal Counterfactual Learning | Δ = f(do(s←−s)) − f(s) | copy | Signs and slots controlled. No general causal interpretation. |

