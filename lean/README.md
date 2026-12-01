# Lean formalization of the AdaBoost counterexample

The formalization uses the 2,500-example construction in [arXiv v3](https://arxiv.org/abs/2604.07055v3). Compile it from this directory with Lean 4.35.0 and the pinned Mathlib dependency.

```sh
lake exe cache get
lake build
```

## Main results

[AdaBoost/Main.lean](AdaBoost/Main.lean) states the final results.

- `AdaBoost.published_counterexample` gives the explicit 2,500-row, eight-column sign matrix, its exact weak-learning margin of (1/5), and phasewise nonconvergence to any finite cycle from uniform weights under every maximizing tie rule.
- `AdaBoost.published_negation_closed_counterexample` gives the corresponding sixteen-column negation-closed matrix and the same conclusions.
- `AdaBoost.published_open_product_neighborhood` gives an open neighborhood of the exact product start on the compact matrices. The conclusion applies to positive product probability distributions in that neighborhood.
- `AdaBoost.published_burst_statistics` and `AdaBoost.published_augmented_burst_statistics` give the irrational limiting winner frequency and the eventual bounds on consecutive wins for the two compact matrices.

## Proof map

| Part of the paper | Lean files |
| --- | --- |
| Update, trajectories, margin, product structure, row duplication | [Basic](AdaBoost/Basic.lean), [Product](AdaBoost/Product.lean), [Duplication](AdaBoost/Duplication.lean) |
| Five-step maps, reflection and common cycle | [Structural](AdaBoost/Structural.lean), [AlgebraBranch](AdaBoost/AlgebraBranch.lean), [Algebra](AdaBoost/Algebra.lean) |
| Exact directions and irrational ratio of the contraction logarithms | [AlgebraSpectrum](AdaBoost/AlgebraSpectrum.lean), [AlgebraSpectrumRoots](AdaBoost/AlgebraSpectrumRoots.lean), [AlgebraModFive](AdaBoost/AlgebraModFive.lean) |
| Sector invariance and strict whole-burst comparisons | [ConcreteCone](AdaBoost/ConcreteCone.lean), [SpectralCone](AdaBoost/SpectralCone.lean), [Locking](AdaBoost/Locking.lean), [BurstLock](AdaBoost/BurstLock.lean) |
| The 140-step prefix, exact chart landing and open product neighborhood | [PrefixWitness](AdaBoost/PrefixWitness.lean), [ConcretePrefix](AdaBoost/ConcretePrefix.lean), [Entry](AdaBoost/Entry.lean), [EntryStability](AdaBoost/EntryStability.lean), [Robustness](AdaBoost/Robustness.lean) |
| Local asymptotics, irrational winner frequency and nonconvergence | [LogLaw](AdaBoost/LogLaw.lean), [Competition](AdaBoost/Competition.lean), [Cycle](AdaBoost/Cycle.lean), [CertifiedTail](AdaBoost/CertifiedTail.lean) |
| Burst-frequency limit and eventual run-length bounds | [RunLengths](AdaBoost/RunLengths.lean) |

All interval arithmetic in the proof uses exact rationals. The finite programs operate on enclosures with Lean soundness lemmas that relate them to the real updates. The prefix uses dyadic enclosures at 224-bit precision, with 28 five-step segments and the terminal bounds checked by kernel reduction. The proof computes quadratic remainders of the rational branch maps by algebraic expansion. For irrationality, it uses the nonintegrality of the A multiplier and integrality of the B multiplier to rule out equality of positive powers.
