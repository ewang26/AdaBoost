import Mathlib

open scoped BigOperators
open Filter

namespace AdaBoost

variable {I J : Type*} [Fintype I]

/-- Membership in the probability simplex. -/
def Distribution (w : I → ℝ) : Prop :=
  (∀ i, 0 ≤ w i) ∧ ∑ i, w i = 1

/-- Membership in the relative interior, for a probability distribution. -/
def Positive (w : I → ℝ) : Prop := ∀ i, 0 < w i

/-- Every entry is a sign. -/
def SignMatrix (M : I → J → ℝ) : Prop :=
  ∀ i j, M i j = 1 ∨ M i j = -1

/-- Each column has at least one positive entry and at least one negative entry. -/
def MixedColumns (M : I → J → ℝ) : Prop :=
  ∀ j, (∃ i, M i j = 1) ∧ (∃ i, M i j = -1)

/-- The edge of a weak hypothesis at a given state. -/
def edge (M : I → J → ℝ) (w : I → ℝ) (j : J) : ℝ :=
  ∑ i, w i * M i j

/-- This condition allows all ties, even if the choice depends on the full history. -/
def Maximizing (M : I → J → ℝ) (w : I → ℝ) (j : J) : Prop :=
  ∀ k, edge M w k ≤ edge M w j

/-- Regular updates have strictly positive denominators for a sign matrix. -/
def Regular (M : I → J → ℝ) (w : I → ℝ) (j : J) : Prop :=
  |edge M w j| < 1

/-- The exact AdaBoost update. Its intended domain is given by `Regular`. -/
noncomputable def update (M : I → J → ℝ) (w : I → ℝ) (j : J) : I → ℝ :=
  fun i => w i / (1 + edge M w j * M i j)

/-- A trajectory records both the states and the maximizing choices. -/
structure Trajectory (M : I → J → ℝ) (w : ℕ → I → ℝ) (j : ℕ → J) : Prop where
  distribution : ∀ t, Distribution (w t)
  maximizing : ∀ t, Maximizing M (w t) (j t)
  regular : ∀ t, Regular M (w t) (j t)
  step : ∀ t, w (t + 1) = update M (w t) (j t)

/-- Convergence along every residue class of a common positive period. -/
def FiniteCycle (w : ℕ → I → ℝ) : Prop :=
  ∃ h : ℕ, 0 < h ∧ ∃ v : Fin h → I → ℝ,
    ∀ i : Fin h, Tendsto (fun k : ℕ => w (k * h + i.val)) atTop (nhds (v i))

/-- Lower and upper witnesses for the exact weak-learning margin. -/
def HasMargin (M : I → J → ℝ) (γ : ℝ) : Prop :=
  (∀ w, Distribution w → ∃ j, γ ≤ edge M w j) ∧
  ∃ w, Distribution w ∧ ∀ j, edge M w j ≤ γ

/-- Exact uniform initial condition. -/
noncomputable def uniform (I : Type*) [Fintype I] : I → ℝ :=
  fun _ => 1 / (Fintype.card I : ℝ)

theorem uniform_distribution [Nonempty I] : Distribution (uniform I) := by
  have hc : (Fintype.card I : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  refine ⟨fun _ => by unfold uniform; positivity, ?_⟩
  simp [uniform, Finset.sum_const, nsmul_eq_mul, hc]

theorem uniform_positive [Nonempty I] : Positive (uniform I) := by
  intro i
  unfold uniform
  positivity

theorem denominator_pos {M : I → J → ℝ} {w : I → ℝ} {j : J}
    (hM : SignMatrix M) (hr : Regular M w j) (i : I) :
    0 < 1 + edge M w j * M i j := by
  obtain ⟨hl, hu⟩ := abs_lt.mp hr
  rcases hM i j with h | h <;> rw [h] <;> nlinarith

theorem regular_of_positive {M : I → J → ℝ} {w : I → ℝ} {j : J}
    (hM : SignMatrix M) (hm : MixedColumns M) (hw : Distribution w)
    (hp : Positive w) : Regular M w j := by
  obtain ⟨⟨p, hpM⟩, ⟨n, hnM⟩⟩ := hm j
  apply abs_lt.mpr
  constructor
  · have hh : ∑ i, -w i < ∑ i, w i * M i j := by
      apply Finset.sum_lt_sum
      · intro i _
        rcases hM i j with h | h <;> rw [h] <;> nlinarith [hw.1 i]
      · exact ⟨p, Finset.mem_univ p, by rw [hpM]; nlinarith [hp p]⟩
    simpa only [Finset.sum_neg_distrib, hw.2, edge] using hh
  · have hh : ∑ i, w i * M i j < ∑ i, w i := by
      apply Finset.sum_lt_sum
      · intro i _
        rcases hM i j with h | h <;> rw [h] <;> nlinarith [hw.1 i]
      · exact ⟨n, Finset.mem_univ n, by rw [hnM]; nlinarith [hp n]⟩
    simpa only [hw.2, edge] using hh

theorem update_positive {M : I → J → ℝ} {w : I → ℝ} {j : J}
    (hM : SignMatrix M) (hr : Regular M w j) (hp : Positive w) :
    Positive (update M w j) :=
  fun i => div_pos (hp i) (denominator_pos hM hr i)

private theorem update_rationalized {M : I → J → ℝ} {w : I → ℝ} {j : J}
    (hM : SignMatrix M) (hr : Regular M w j) (i : I) :
    update M w j i =
      (w i - (w i * M i j) * edge M w j) / (1 - edge M w j ^ 2) := by
  obtain ⟨hl, hu⟩ := abs_lt.mp hr
  have hq : 0 < 1 - edge M w j ^ 2 := by
    nlinarith [mul_pos (by linarith : 0 < 1 - edge M w j)
      (by linarith : 0 < 1 + edge M w j)]
  unfold update
  rw [div_eq_div_iff (denominator_pos hM hr i).ne' hq.ne']
  rcases hM i j with h | h <;> rw [h] <;> ring

theorem update_distribution {M : I → J → ℝ} {w : I → ℝ} {j : J}
    (hM : SignMatrix M) (hr : Regular M w j) (hw : Distribution w) :
    Distribution (update M w j) := by
  refine ⟨fun i => div_nonneg (hw.1 i) (denominator_pos hM hr i).le, ?_⟩
  simp only [update_rationalized hM hr]
  rw [← Finset.sum_div, Finset.sum_sub_distrib, ← Finset.sum_mul, hw.2,
    ← edge, ← pow_two]
  apply div_self
  obtain ⟨hl, hu⟩ := abs_lt.mp hr
  nlinarith [mul_pos (by linarith : 0 < 1 - edge M w j)
    (by linarith : 0 < 1 + edge M w j)]

/-- A regular update balances the selected column. -/
theorem edge_update_self {M : I → J → ℝ} {w : I → ℝ} {j : J}
    (hM : SignMatrix M) (hr : Regular M w j) (hw : Distribution w) :
    edge M (update M w j) j = 0 := by
  have hterm (i : I) : update M w j i * M i j =
      (w i * M i j - w i * edge M w j) / (1 - edge M w j ^ 2) := by
    rw [update_rationalized hM hr, div_mul_eq_mul_div]
    congr 1
    rcases hM i j with h | h <;> rw [h] <;> ring
  unfold edge
  simp_rw [hterm]
  rw [← Finset.sum_div, Finset.sum_sub_distrib, ← Finset.sum_mul, hw.2,
    ← edge, one_mul, sub_self, zero_div]

/-- Append the negative of every column. -/
def augment (M : I → J → ℝ) : I → (J ⊕ J) → ℝ :=
  fun i j => j.elim (M i) (fun k => -M i k)

@[simp] theorem edge_augment_inl (M : I → J → ℝ) (w : I → ℝ) (j : J) :
    edge (augment M) w (.inl j) = edge M w j := rfl

@[simp] theorem edge_augment_inr (M : I → J → ℝ) (w : I → ℝ) (j : J) :
    edge (augment M) w (.inr j) = -edge M w j := by
  simp [edge, augment, mul_neg, Finset.sum_neg_distrib]

@[simp] theorem update_augment_inl (M : I → J → ℝ) (w : I → ℝ) (j : J) :
    update (augment M) w (.inl j) = update M w j := rfl

theorem signMatrix_augment {M : I → J → ℝ} (hM : SignMatrix M) :
    SignMatrix (augment M) := by
  intro i j
  cases j with
  | inl j => exact hM i j
  | inr j => rcases hM i j with h | h <;> simp [augment, h]

theorem mixedColumns_augment {M : I → J → ℝ} (hM : MixedColumns M) :
    MixedColumns (augment M) := by
  intro j
  cases j with
  | inl j => exact hM j
  | inr j =>
    obtain ⟨⟨p, hp⟩, ⟨n, hn⟩⟩ := hM j
    exact ⟨⟨n, by simp [augment, hn]⟩, ⟨p, by simp [augment, hp]⟩⟩

theorem augment_negationClosed (M : I → J → ℝ) :
    ∀ j : J ⊕ J, ∃ k : J ⊕ J, ∀ i, augment M i k = -augment M i j := by
  intro j
  cases j with
  | inl j => exact ⟨.inr j, fun _ => rfl⟩
  | inr j => exact ⟨.inl j, fun i => by simp [augment]⟩

theorem hasMargin_augment {M : I → J → ℝ} {γ : ℝ} (hγ : 0 ≤ γ)
    (hlower : ∀ w, Distribution w → ∃ j, γ ≤ edge M w j)
    (hupper : ∃ w, Distribution w ∧ ∀ j, edge M w j = γ) :
    HasMargin (augment M) γ := by
  refine ⟨?_, ?_⟩
  · intro w hw
    obtain ⟨j, h⟩ := hlower w hw
    exact ⟨.inl j, h⟩
  · obtain ⟨w, hw, h⟩ := hupper
    refine ⟨w, hw, fun j => ?_⟩
    cases j with
    | inl j => simp [h]
    | inr j => simp only [edge_augment_inr, h]; linarith

/-- If some original edge dominates every negated edge, a maximizing choice is original. -/
theorem maximizing_augment_original {M : I → J → ℝ} {w : I → ℝ} {j : J ⊕ J}
    (hj : Maximizing (augment M) w j)
    (h : ∃ k, ∀ l, -edge M w l < edge M w k) :
    ∃ k, j = .inl k ∧ Maximizing M w k := by
  cases j with
  | inl j => exact ⟨j, rfl, fun k => hj (.inl k)⟩
  | inr j =>
    obtain ⟨k, hk⟩ := h
    have hle := hj (.inl k)
    rw [edge_augment_inl, edge_augment_inr] at hle
    exact (not_lt_of_ge hle (hk j)).elim

theorem maximizing_eq_of_strict {M : I → J → ℝ} {w : I → ℝ} {j k : J}
    (hj : Maximizing M w j) (hk : ∀ l, l ≠ k → edge M w l < edge M w k) :
    j = k := by
  by_contra h
  exact (not_lt_of_ge (hj k)) (hk j h)

/-- A positive initial distribution on a finite mixed sign matrix has a regular
maximizing trajectory. -/
theorem exists_trajectory [Fintype J] [Nonempty J] {M : I → J → ℝ} {w₀ : I → ℝ}
    (hM : SignMatrix M) (hm : MixedColumns M) (hd : Distribution w₀) (hp : Positive w₀) :
    ∃ w j, w 0 = w₀ ∧ Trajectory M w j := by
  classical
  have chooseMax (a : I → ℝ) : ∃ j, Maximizing M a j := by
    obtain ⟨j, _, hj⟩ := Finset.exists_max_image Finset.univ (edge M a) Finset.univ_nonempty
    exact ⟨j, fun k => hj k (Finset.mem_univ k)⟩
  let chooseColumn (a : I → ℝ) := Classical.choose (chooseMax a)
  let evolve (a : I → ℝ) := update M a (chooseColumn a)
  let w (n : ℕ) : I → ℝ := Nat.rec w₀ (fun _ a => evolve a) n
  let j (n : ℕ) : J := chooseColumn (w n)
  have hs (n : ℕ) : w (n + 1) = update M (w n) (j n) := rfl
  have hstates (n : ℕ) : Distribution (w n) ∧ Positive (w n) := by
    induction n with
    | zero => exact ⟨hd, hp⟩
    | succ n ih =>
      have hr : Regular M (w n) (j n) := regular_of_positive hM hm ih.1 ih.2
      rw [hs n]
      exact ⟨update_distribution hM hr ih.1, update_positive hM hr ih.2⟩
  exact ⟨w, j, rfl, ⟨fun t => (hstates t).1, fun t => Classical.choose_spec (chooseMax (w t)),
    fun t => regular_of_positive hM hm (hstates t).1 (hstates t).2, hs⟩⟩

/-- The best edge is the maximum of the finite set of column edges. -/
noncomputable def maxEdge [Fintype J] [Nonempty J]
    (M : I → J → ℝ) (w : I → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (edge M w)

/-- The infimum of maximal edges over probability distributions. -/
noncomputable def weakLearningMargin [Fintype J] [Nonempty J]
    (M : I → J → ℝ) : ℝ :=
  sInf {r | ∃ w, Distribution w ∧ maxEdge M w = r}

theorem HasMargin.weakLearningMargin_eq [Fintype J] [Nonempty J]
    {M : I → J → ℝ} {γ : ℝ} (h : HasMargin M γ) : weakLearningMargin M = γ := by
  have hl (w : I → ℝ) (hw : Distribution w) : γ ≤ maxEdge M w := by
    obtain ⟨j, hj⟩ := h.1 w hw
    exact hj.trans (Finset.le_sup' (edge M w) (Finset.mem_univ j))
  obtain ⟨a, ha, hea⟩ := h.2
  have hu : maxEdge M a ≤ γ := Finset.sup'_le _ _ fun j _ => hea j
  apply IsLeast.csInf_eq
  refine ⟨⟨a, ha, le_antisymm hu (hl a ha)⟩, ?_⟩
  intro _ hr
  obtain ⟨w, hw, rfl⟩ := hr
  exact hl w hw

theorem continuous_edge (M : I → J → ℝ) (j : J) :
    Continuous (fun w : I → ℝ => edge M w j) := by
  unfold edge
  exact continuous_finsetSum _ fun i _ => (continuous_apply i).mul continuous_const

theorem continuousAt_update {M : I → J → ℝ} {w : I → ℝ} {j : J}
    (hM : SignMatrix M) (h : Regular M w j) :
    ContinuousAt (fun a : I → ℝ => update M a j) w := by
  apply continuousAt_pi.mpr
  intro i
  apply (continuous_apply i).continuousAt.div
  · exact (continuous_const.add ((continuous_edge M j).mul continuous_const)).continuousAt
  · exact (denominator_pos hM h i).ne'

@[simp] theorem update_augment_inr (M : I → J → ℝ) (w : I → ℝ) (j : J) :
    update (augment M) w (.inr j) = update M w j := by
  funext i
  simp only [update, edge_augment_inr, augment, Sum.elim_inr, neg_mul_neg]

theorem Trajectory.shift {M : I → J → ℝ} {w : ℕ → I → ℝ} {j : ℕ → J}
    (hw : Trajectory M w j) (n : ℕ) :
    Trajectory M (fun t => w (n + t)) (fun t => j (n + t)) :=
  ⟨fun t => hw.distribution (n + t), fun t => hw.maximizing (n + t),
    fun t => hw.regular (n + t), fun t => hw.step (n + t)⟩

theorem trajectory_of_always_original {M : I → J → ℝ} {w : ℕ → I → ℝ}
    {j : ℕ → J ⊕ J} (hw : Trajectory (augment M) w j)
    (hj : ∀ t, ∃ k, j t = .inl k) :
    ∃ k : ℕ → J, Trajectory M w k := by
  classical
  choose k hk using hj
  refine ⟨k, ⟨hw.distribution, ?_, ?_, ?_⟩⟩
  · intro t l
    have hm := hw.maximizing t (.inl l)
    rwa [hk t, edge_augment_inl, edge_augment_inl] at hm
  · intro t
    simpa only [hk t, Regular, edge_augment_inl] using hw.regular t
  · intro t
    simpa only [hk t, update_augment_inl] using hw.step t

end AdaBoost
