# Lean formalization of the AdaBoost counterexample

Both proofs use Lean 4.35.0 and the pinned Mathlib dependency. From this directory, fetch the cache and build either target.

```sh
lake exe cache get
lake build                   # Product construction (arXiv v3)
lake build Minimum           # Seven examples and the matching lower bound
```

## Why the weights do not cycle

On the [seven-row matrix](Minimum/SevenMatrix.lean), the weights of rows 2
and 6 (numbered from zero) each exceed 2% infinitely often, yet their
product gets arbitrarily small. This happens from uniform weights
[however ties are broken](Minimum/SevenMain.lean).

No [finite limiting cycle](Minimum/SevenReturns.lean) allows this. Each
AdaBoost step leaves every example with at least half its previous weight.
So if a weight is positive at one phase of the cycle, it must be positive
at every phase. Both weights would then stay bounded away from zero.

Eventually the chosen columns follow two five-step patterns. Repeating
either pattern increases one of the two weights by at least half, so the
patterns must keep switching. A [ratio of weights](Minimum/SevenInvariant.lean)
defined for each pattern stays constant on repeats and drops by at least
10% at each switch. At the end of each block, the product is at most
100 times the current ratio.

The [lower bound](Minimum/GlobalMain.lean) covers every finite sign matrix
with positive margin and no perfect column. For each matrix with at most
six rows, one fixed tie order gives convergence to a finite cycle from
uniform weights. One order suffices because a counterexample must work
for every tie rule. [Seven remains minimal](Minimum/SevenMinimum.lean)
if we require margin exactly 1/5, closure under negation, or both.

Run `lake env lean -s65536 Minimum/SevenAudit.lean` to inspect the definitions,
theorems and axioms. The build checks the [certificate data](Minimum/data/).
Ten finite checks trust the Lean compiler through `native_decide`. An optional
[replay](Minimum/SevenShort.lean) rechecks five small cases.

## Product construction ([arXiv v3](https://arxiv.org/abs/2604.07055v3))

[AdaBoost/Main.lean](AdaBoost/Main.lean) states the final results.

- `AdaBoost.published_counterexample` gives the explicit 2,500-row, eight-column sign matrix, its exact weak-learning margin of (1/5), and phasewise nonconvergence to any finite cycle from uniform weights under every maximizing tie rule.
- `AdaBoost.published_negation_closed_counterexample` gives the corresponding sixteen-column negation-closed matrix and the same conclusions.
- `AdaBoost.published_open_product_neighborhood` gives an open neighborhood of the exact product start on the compact matrices. The conclusion applies to positive product probability distributions in that neighborhood.
- `AdaBoost.published_burst_statistics` and `AdaBoost.published_augmented_burst_statistics` give the irrational limiting winner frequency and the eventual bounds on consecutive wins for the two compact matrices.

### Proof map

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
