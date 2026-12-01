import AdaBoost.CertifiedTail
import AdaBoost.SpectralCone
import AdaBoost.AlgebraSpectrumRoots
import AdaBoost.PrefixOriginal
import AdaBoost.Robustness
import AdaBoost.RunLengths

/-! Assemble the checked finite and analytic parts of the published construction. -/

namespace AdaBoost

open CertifiedTail ConcretePrefix Filter
open scoped Topology

noncomputable section

set_option maxRecDepth 8000 in
/-- The concrete certificate for the two normalized tail maps. -/
def publishedEstimates : Estimates where
  θA := Algebra.slopeA
  ηB := Algebra.slopeB
  χB := Algebra.slopeBE
  cA := Algebra.multiplierA
  cB := Algebra.multiplierB
  A := ConcreteCone.boundsA
  B := ConcreteCone.boundsB
  theta := ConcreteCone.thetaA_mem
  eta := ConcreteCone.etaB_mem
  chi := ConcreteCone.chiB_mem
  radiusA := rfl
  radiusB := rfl
  apertureA := rfl
  apertureB := rfl
  certA := ConcreteCone.spectral_certificateA
  certB := ConcreteCone.spectral_certificateB
  minA := by norm_num [ConcreteCone.boundsA, ConeBounds.m]
  minB := by norm_num [ConcreteCone.boundsB, ConeBounds.m]
  maxA := by norm_num [ConcreteCone.boundsA, ConeBounds.M]
  maxB := by norm_num [ConcreteCone.boundsB, ConeBounds.M]
  irrational := Algebra.multiplier_log_ratio_irrational

theorem realization_original (D : Estimates) {w : ℕ → CompactRow → ℝ}
    {j : ℕ → CompactColumn} (tr : Trajectory M0 w j) (hstart : w 0 = start) :
    Nonempty (BurstRealization w) := by
  obtain ⟨v, k, tr', hstart', h⟩ := original_endpoint_of_augmented tr hstart
  obtain ⟨ha, hb⟩ := sectors_at_entry D tr' hstart'
  have hc := Entry.endpoint_chart tr' hstart'
  dsimp only at hc
  rw [h] at ha hb hc
  exact realization_of_entry D (follows_original D tr) ha hb hc

/-- Noncycling for every maximizing tie rule on the explicit 2,500-row matrix. -/
theorem uniform_counterexample_of_estimates (D : Estimates) :
    UniformStartNoncycling counterexampleMatrix := by
  apply uniformStartNoncycling_of_realization
  exact fun _ _ h₀ ht => realization_original D ht h₀

/-- The same conclusion for the doubled, negation-closed column set. -/
theorem augmented_counterexample_of_estimates (D : Estimates) :
    UniformStartNoncycling augmentedCounterexampleMatrix := by
  apply uniformStartNoncycling_augmented_of_realization
  exact fun _ _ h₀ ht => realization_augmented D ht h₀

/-- Theorem 1. The explicit 2,500-example sign matrix with eight columns has
margin 1/5. From the exact uniform start every maximizing trajectory fails
to converge phasewise to a finite cycle. -/
theorem published_counterexample :
    SignMatrix counterexampleMatrix ∧
      weakLearningMargin counterexampleMatrix = 1 / 5 ∧
      UniformStartNoncycling counterexampleMatrix :=
  ⟨fun i j => signMatrix_uniformMatrix (expandedRowEquiv i) j,
    margin_counterexampleMatrix.weakLearningMargin_eq,
    uniform_counterexample_of_estimates publishedEstimates⟩

/-- Negation-closed corollary. This matrix has sixteen columns on the same
2,500 examples, with exactly the same margin and nonconvergence property. -/
theorem published_negation_closed_counterexample :
    SignMatrix augmentedCounterexampleMatrix ∧
      (∀ j, ∃ k, ∀ i, augmentedCounterexampleMatrix i k = -augmentedCounterexampleMatrix i j) ∧
      weakLearningMargin augmentedCounterexampleMatrix = 1 / 5 ∧
      UniformStartNoncycling augmentedCounterexampleMatrix :=
  ⟨fun i j => signMatrix_uniformAugmentedMatrix (expandedRowEquiv i) j,
    fun j => by
      obtain ⟨k, hk⟩ := uniformAugmentedMatrix_negationClosed j
      exact ⟨k, fun i => hk (expandedRowEquiv i)⟩,
    margin_augmentedCounterexampleMatrix.weakLearningMargin_eq,
    augmented_counterexample_of_estimates publishedEstimates⟩

/-- The product-start robustness assertion holds on both compact matrices. -/
theorem published_open_product_neighborhood :
    ∃ U : Set ProductStart, IsOpen U ∧ (a0, b0) ∈ U ∧
      ∀ ab ∈ U, NoncyclingProductStart ab :=
  open_noncycling_product_start publishedEstimates

private theorem exists_uniform_trajectory_of_expanded {J : Type*} [Fintype J] [Nonempty J]
    {M : ExpandedRow → J → ℝ} (hs : SignMatrix M) (hm : MixedColumns M) :
    ∃ w j, w 0 = uniform (Fin 2500) ∧ Trajectory (fun i => M (expandedRowEquiv i)) w j := by
  have hm' : MixedColumns (fun i => M (expandedRowEquiv i)) := by
    intro j
    obtain ⟨⟨p, hp⟩, ⟨n, hn⟩⟩ := hm j
    exact ⟨⟨expandedRowEquiv.symm p, by simpa using hp⟩,
      ⟨expandedRowEquiv.symm n, by simpa using hn⟩⟩
  exact exists_trajectory (fun i j => hs (expandedRowEquiv i) j) hm'
    uniform_distribution uniform_positive

theorem published_trajectory_exists :
    ∃ w j, w 0 = uniform (Fin 2500) ∧ Trajectory counterexampleMatrix w j :=
  exists_uniform_trajectory_of_expanded signMatrix_uniformMatrix
    (mixedColumns_duplicate multiplicity_positive mixedColumns_M0)

theorem published_augmented_trajectory_exists :
    ∃ w j, w 0 = uniform (Fin 2500) ∧ Trajectory augmentedCounterexampleMatrix w j :=
  exists_uniform_trajectory_of_expanded signMatrix_uniformAugmentedMatrix
    (mixedColumns_duplicate multiplicity_positive (mixedColumns_augment mixedColumns_M0))

/-- The common limiting proportion of A bursts, determined by the two exact
algebraic half-step multipliers. -/
def publishedFrequency : ℝ :=
  competitionFrequency (Real.log Algebra.multiplierA) (Real.log Algebra.multiplierB)

/-- The number of A-bursts has an irrational limiting proportion, and the
eventual lengths of consecutive A and B wins are one and at most two. -/
def PublishedBurstStatistics (winner : ℕ → Bool) : Prop :=
  Irrational publishedFrequency ∧
    Tendsto (fun n : ℕ => (winCount winner n : ℝ) / n) atTop (𝓝 publishedFrequency) ∧
    ∀ᶠ n in atTop, (winner n = true → winner (n+1) = false) ∧
      (winner n = false → winner (n+1) = false → winner (n+2) = true)

private theorem statistics_of_entry {w : ℕ → CompactRow → ℝ} {win : ℕ → Bool}
    (steps : FollowsBursts publishedEstimates w win)
    {s : ChartA} {u : ChartB} (hs : SectorA publishedEstimates s)
    (hu : SectorB publishedEstimates u)
    (state0 : w 140 = product (phaseAState false s) (phaseBState false u)) :
    PublishedBurstStatistics win := by
  obtain ⟨r, hwin, hca, hcb, lawA, lawB⟩ :=
    realization_with_radial_bounds publishedEstimates steps hs hu state0
  have hℓA := Real.log_neg lawA.rate_pos lawA.rate_lt_one
  have hℓB := Real.log_neg lawB.rate_pos lawB.rate_lt_one
  have hBand := competition_ratio_bounded lawA.positive lawB.positive
    lawA.min_pos lawB.min_pos lawA.max_lt_one lawB.max_lt_one
    (L := 1) (U := 1) (by norm_num) le_rfl lawA.ratio lawB.ratio r.selectA r.selectB
  obtain ⟨C, hC⟩ := competition_frequency lawA.positive lawB.positive hℓA hℓB
    hBand lawA.log_bound lawB.log_bound
  have hfreq : competitionFrequency (Real.log r.cA) (Real.log r.cB) = publishedFrequency := by
    rw [hca, hcb]
    rfl
  have hlimit := winner_frequency_tendsto hC
  have hirr := competitionFrequency_irrational hℓA hℓB r.irrational
  have hrun := published_run_lengths lawA lawB r.selectA r.selectB
  rw [hfreq] at hirr
  rw [hfreq, hwin] at hlimit
  rw [hwin] at hrun
  exact ⟨hirr, hlimit, hrun⟩

theorem published_burst_statistics {w : ℕ → CompactRow → ℝ}
    {j : ℕ → CompactColumn} (tr : Trajectory M0 w j) (h0 : w 0 = start) :
    PublishedBurstStatistics (fun n => decide (j (boundaryTime n) = .inl 0)) := by
  obtain ⟨v, k, tr', h0', hv⟩ := original_endpoint_of_augmented tr h0
  obtain ⟨ha, hb⟩ := sectors_at_entry publishedEstimates tr' h0'
  have hchart := Entry.endpoint_chart tr' h0'
  dsimp only at hchart
  rw [hv] at ha hb hchart
  exact statistics_of_entry (follows_original publishedEstimates tr) ha hb hchart

theorem published_augmented_burst_statistics {w : ℕ → CompactRow → ℝ}
    {j : ℕ → Column} (tr : Trajectory (augment M0) w j) (h0 : w 0 = start) :
    PublishedBurstStatistics (fun n => decide (j (boundaryTime n) = .inl (.inl 0))) := by
  obtain ⟨ha, hb⟩ := sectors_at_entry publishedEstimates tr h0
  exact statistics_of_entry (follows_augmented publishedEstimates tr) ha hb (Entry.endpoint_chart tr h0)

end

end AdaBoost
