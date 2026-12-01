import AdaBoost.Product

open scoped BigOperators
open Filter

namespace AdaBoost

section Duplication

variable {I J : Type*} [Fintype I]

/-- Each row has as many copies as specified by its multiplicity. -/
abbrev DuplicatedRow (m : I → ℕ) := Σ i, Fin (m i)

def duplicate (m : I → ℕ) (M : I → J → ℝ) : DuplicatedRow m → J → ℝ :=
  fun i j => M i.1 j

def aggregate {m : I → ℕ} (w : DuplicatedRow m → ℝ) : I → ℝ :=
  fun i => ∑ k : Fin (m i), w ⟨i, k⟩

theorem distribution_aggregate {m : I → ℕ} {w : DuplicatedRow m → ℝ}
    (hw : Distribution w) : Distribution (aggregate w) := by
  refine ⟨fun i => Finset.sum_nonneg fun k _ => hw.1 ⟨i, k⟩, ?_⟩
  exact (Fintype.sum_sigma w).symm.trans hw.2

@[simp] theorem edge_duplicate {m : I → ℕ} (M : I → J → ℝ)
    (w : DuplicatedRow m → ℝ) (j : J) :
    edge (duplicate m M) w j = edge M (aggregate w) j := by
  simp [edge, duplicate, aggregate, Fintype.sum_sigma, Finset.sum_mul]

theorem aggregate_update {m : I → ℕ} (M : I → J → ℝ)
    (w : DuplicatedRow m → ℝ) (j : J) :
    aggregate (update (duplicate m M) w j) = update M (aggregate w) j := by
  funext i
  simp [aggregate, update, duplicate, Finset.sum_div]

theorem signMatrix_duplicate {m : I → ℕ} {M : I → J → ℝ} (h : SignMatrix M) :
    SignMatrix (duplicate m M) := fun i j => h i.1 j

theorem mixedColumns_duplicate {m : I → ℕ} {M : I → J → ℝ}
    (hm : ∀ i, 0 < m i) (h : MixedColumns M) :
    MixedColumns (duplicate m M) := by
  intro j
  obtain ⟨⟨p, hp⟩, ⟨n, hn⟩⟩ := h j
  exact ⟨⟨⟨p, ⟨0, hm p⟩⟩, hp⟩, ⟨⟨n, ⟨0, hm n⟩⟩, hn⟩⟩

theorem trajectory_aggregate {m : I → ℕ} {M : I → J → ℝ}
    {w : ℕ → DuplicatedRow m → ℝ} {j : ℕ → J}
    (hw : Trajectory (duplicate m M) w j) :
    Trajectory M (fun t => aggregate (w t)) j := by
  refine ⟨fun t => distribution_aggregate (hw.distribution t), ?_, ?_, ?_⟩
  · intro t k
    simpa only [edge_duplicate] using hw.maximizing t k
  · intro t
    simpa only [Regular, edge_duplicate] using hw.regular t
  · intro t
    rw [hw.step t, aggregate_update]

theorem continuous_aggregate {m : I → ℕ} :
    Continuous (aggregate (m := m)) := by
  apply continuous_pi
  intro i
  unfold aggregate
  exact continuous_finsetSum _ fun (k : Fin (m i)) _ =>
    continuous_apply (⟨i, k⟩ : DuplicatedRow m)

/-- A finite cycle of the expanded dynamics projects to a finite cycle of the
compact dynamics. -/
theorem finiteCycle_aggregate {m : I → ℕ} {w : ℕ → DuplicatedRow m → ℝ}
    (hw : FiniteCycle w) : FiniteCycle (fun t => aggregate (w t)) := by
  obtain ⟨h, hh, v, hv⟩ := hw
  exact ⟨h, hh, fun i => aggregate (v i),
    fun i => (continuous_aggregate.tendsto (v i)).comp (hv i)⟩

/-- Every compact weight vector has a lift when all multiplicities are positive. -/
noncomputable def liftDistribution {m : I → ℕ} (w : I → ℝ) : DuplicatedRow m → ℝ :=
  fun i => w i.1 / (m i.1 : ℝ)

theorem aggregate_lift {m : I → ℕ} (hm : ∀ i, 0 < m i) (w : I → ℝ) :
    aggregate (liftDistribution (m := m) w) = w := by
  funext i
  have hm' : (m i : ℝ) ≠ 0 := by exact_mod_cast (hm i).ne'
  simp only [aggregate, liftDistribution, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  exact mul_div_cancel₀ _ hm'

theorem distribution_lift {m : I → ℕ} (hm : ∀ i, 0 < m i) {w : I → ℝ}
    (hw : Distribution w) : Distribution (liftDistribution (m := m) w) := by
  refine ⟨fun i => div_nonneg (hw.1 i.1) (Nat.cast_nonneg _), ?_⟩
  rw [Fintype.sum_sigma]
  exact congrArg (fun a : I → ℝ => ∑ i, a i) (aggregate_lift hm w) |>.trans hw.2

theorem hasMargin_duplicate {m : I → ℕ} (hm : ∀ i, 0 < m i)
    {M : I → J → ℝ} {γ : ℝ} (hM : HasMargin M γ) :
    HasMargin (duplicate m M) γ := by
  refine ⟨?_, ?_⟩
  · intro w hw
    simp only [edge_duplicate]
    exact hM.1 _ (distribution_aggregate hw)
  · obtain ⟨w, hw, he⟩ := hM.2
    refine ⟨liftDistribution w, distribution_lift hm hw, ?_⟩
    simpa only [edge_duplicate, aggregate_lift hm] using he

theorem aggregate_uniform (m : I → ℕ) :
    aggregate (uniform (DuplicatedRow m)) =
      fun i => (m i : ℝ) / (Fintype.card (DuplicatedRow m) : ℝ) := by
  funext i
  simp [uniform, aggregate, Finset.sum_const, nsmul_eq_mul, div_eq_mul_inv]

end Duplication

def multiplicity (p : CompactRow) : ℕ := aNumerator p.1 * bNumerator p.2

abbrev ExpandedRow := DuplicatedRow multiplicity

theorem multiplicity_positive (p : CompactRow) : 0 < multiplicity p := by
  obtain ⟨i, k⟩ := p
  fin_cases i <;> fin_cases k <;> decide

theorem card_ExpandedRow : Fintype.card ExpandedRow = 2500 := by
  rw [Fintype.card_sigma, Fintype.sum_prod_type]
  norm_num [Fin.sum_univ_succ, multiplicity, aNumerator, bNumerator, Fintype.card_fin]

/-- The signed matrix with exactly 2,500 rows and eight columns. -/
def uniformMatrix : ExpandedRow → CompactColumn → ℝ := duplicate multiplicity M0

/-- The signed matrix with exactly 2,500 rows and sixteen columns, paired by negation. -/
def uniformAugmentedMatrix : ExpandedRow → CompactColumn ⊕ CompactColumn → ℝ :=
  duplicate multiplicity (augment M0)

theorem signMatrix_uniformMatrix : SignMatrix uniformMatrix :=
  signMatrix_duplicate signMatrix_M0

theorem signMatrix_uniformAugmentedMatrix : SignMatrix uniformAugmentedMatrix :=
  signMatrix_duplicate (signMatrix_augment signMatrix_M0)

theorem margin_uniformMatrix : HasMargin uniformMatrix (1 / 5) :=
  hasMargin_duplicate multiplicity_positive margin_M0

theorem margin_uniformAugmentedMatrix : HasMargin uniformAugmentedMatrix (1 / 5) :=
  hasMargin_duplicate multiplicity_positive margin_augment_M0

theorem uniformAugmentedMatrix_negationClosed :
    ∀ j : CompactColumn ⊕ CompactColumn, ∃ k : CompactColumn ⊕ CompactColumn,
      ∀ i, uniformAugmentedMatrix i k = -uniformAugmentedMatrix i j := by
  intro j
  obtain ⟨k, hk⟩ := augment_negationClosed M0 j
  exact ⟨k, fun i => hk i.1⟩

theorem aggregate_uniform_eq_start : aggregate (uniform ExpandedRow) = start := by
  rw [aggregate_uniform, card_ExpandedRow]
  funext p
  simp only [start, product, multiplicity, Nat.cast_mul, a0, b0, Nat.cast_ofNat]
  ring

theorem noncycling_uniform_of_compact
    (h : ∀ w j, w 0 = start → Trajectory M0 w j → ¬FiniteCycle w)
    {w : ℕ → ExpandedRow → ℝ} {j : ℕ → CompactColumn}
    (h0 : w 0 = uniform ExpandedRow) (hw : Trajectory uniformMatrix w j) :
    ¬FiniteCycle w := by
  intro hc
  apply h (fun t => aggregate (w t)) j _ (trajectory_aggregate hw) (finiteCycle_aggregate hc)
  rw [h0, aggregate_uniform_eq_start]

theorem noncycling_uniformAugmented_of_compact
    (h : ∀ w j, w 0 = start → Trajectory (augment M0) w j → ¬FiniteCycle w)
    {w : ℕ → ExpandedRow → ℝ} {j : ℕ → CompactColumn ⊕ CompactColumn}
    (h0 : w 0 = uniform ExpandedRow) (hw : Trajectory uniformAugmentedMatrix w j) :
    ¬FiniteCycle w := by
  intro hc
  apply h (fun t => aggregate (w t)) j _ (trajectory_aggregate hw) (finiteCycle_aggregate hc)
  rw [h0, aggregate_uniform_eq_start]

/-- Index the 2,500 explicit duplicate rows by the usual finite interval. -/
noncomputable def expandedRowEquiv : Fin 2500 ≃ ExpandedRow :=
  (Fintype.equivFinOfCardEq card_ExpandedRow).symm

noncomputable def counterexampleMatrix : Fin 2500 → CompactColumn → ℝ :=
  fun i => uniformMatrix (expandedRowEquiv i)

noncomputable def augmentedCounterexampleMatrix : Fin 2500 → CompactColumn ⊕ CompactColumn → ℝ :=
  fun i => uniformAugmentedMatrix (expandedRowEquiv i)

section Relabeling

variable {I₁ I₂ J : Type*} [Fintype I₁] [Fintype I₂]

/-- Renumbering rows of a matrix and its state jointly preserves all edges. -/
theorem edge_relabelRows (e : I₁ ≃ I₂) (M : I₂ → J → ℝ) (w : I₁ → ℝ) (j : J) :
    edge (fun i => M (e i)) w j = edge M (w ∘ e.symm) j := by
  unfold edge
  rw [← e.sum_comp]
  simp

theorem distribution_relabelRows (e : I₁ ≃ I₂) {w : I₁ → ℝ} (hw : Distribution w) :
    Distribution (w ∘ e.symm) := by
  exact ⟨fun i => hw.1 (e.symm i), (e.symm.sum_comp w).trans hw.2⟩

/-- Retyping rows by an equivalence leaves the weak-learning margin unchanged. -/
theorem hasMargin_relabelRows (e : I₁ ≃ I₂) {M : I₂ → J → ℝ} {γ : ℝ}
    (hM : HasMargin M γ) : HasMargin (fun i => M (e i)) γ := by
  refine ⟨?_, ?_⟩
  · intro w hw
    simpa only [edge_relabelRows] using hM.1 (w ∘ e.symm) (distribution_relabelRows e hw)
  · obtain ⟨w, hw, he⟩ := hM.2
    refine ⟨w ∘ e, distribution_relabelRows e.symm hw, ?_⟩
    simpa [edge_relabelRows, Function.comp_assoc] using he

theorem trajectory_relabelRows (e : I₁ ≃ I₂) {M : I₂ → J → ℝ}
    {w : ℕ → I₁ → ℝ} {j : ℕ → J} (hw : Trajectory (fun i => M (e i)) w j) :
    Trajectory M (fun t => w t ∘ e.symm) j := by
  refine ⟨fun t => distribution_relabelRows e (hw.distribution t), ?_, ?_, ?_⟩
  · intro t k
    simpa only [edge_relabelRows] using hw.maximizing t k
  · intro t
    simpa only [Regular, edge_relabelRows] using hw.regular t
  · intro t
    funext i
    simp only [Function.comp_apply, hw.step t, update, edge_relabelRows, e.apply_symm_apply]

theorem finiteCycle_relabelRows (e : I₁ ≃ I₂) {w : ℕ → I₁ → ℝ}
    (hw : FiniteCycle w) : FiniteCycle (fun t => w t ∘ e.symm) := by
  obtain ⟨h, hh, v, hv⟩ := hw
  refine ⟨h, hh, fun i => v i ∘ e.symm, fun i => ?_⟩
  have hc : Continuous (fun w : I₁ → ℝ => w ∘ e.symm) :=
    continuous_pi fun k => continuous_apply (e.symm k)
  exact (hc.tendsto (v i)).comp (hv i)

theorem uniform_relabelRows (e : I₁ ≃ I₂) : uniform I₁ ∘ e.symm = uniform I₂ := by
  funext i
  simp [uniform, Fintype.card_congr e]

end Relabeling

theorem margin_counterexampleMatrix : HasMargin counterexampleMatrix (1 / 5) :=
  hasMargin_relabelRows expandedRowEquiv margin_uniformMatrix

theorem margin_augmentedCounterexampleMatrix : HasMargin augmentedCounterexampleMatrix (1 / 5) :=
  hasMargin_relabelRows expandedRowEquiv margin_uniformAugmentedMatrix

theorem noncycling_counterexampleMatrix_of_compact
    (h : ∀ w j, w 0 = start → Trajectory M0 w j → ¬FiniteCycle w)
    {w : ℕ → Fin 2500 → ℝ} {j : ℕ → CompactColumn}
    (h0 : w 0 = uniform (Fin 2500)) (hw : Trajectory counterexampleMatrix w j) :
    ¬FiniteCycle w := by
  intro hc
  apply noncycling_uniform_of_compact h _ (trajectory_relabelRows expandedRowEquiv hw)
    (finiteCycle_relabelRows expandedRowEquiv hc)
  rw [h0, uniform_relabelRows]

theorem noncycling_augmentedCounterexampleMatrix_of_compact
    (h : ∀ w j, w 0 = start → Trajectory (augment M0) w j → ¬FiniteCycle w)
    {w : ℕ → Fin 2500 → ℝ} {j : ℕ → CompactColumn ⊕ CompactColumn}
    (h0 : w 0 = uniform (Fin 2500)) (hw : Trajectory augmentedCounterexampleMatrix w j) :
    ¬FiniteCycle w := by
  intro hc
  apply noncycling_uniformAugmented_of_compact h _ (trajectory_relabelRows expandedRowEquiv hw)
    (finiteCycle_relabelRows expandedRowEquiv hc)
  rw [h0, uniform_relabelRows]

end AdaBoost
