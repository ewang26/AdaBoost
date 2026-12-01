import AdaBoost.ConcretePrefix
import AdaBoost.Algebra
import AdaBoost.AlgebraInterval
import AdaBoost.Structural

/-!
The end of the strict prefix, expressed in the physical and normalized charts.
Slope enclosures are explicit hypotheses so this module can be checked
independently of the identification of the exact spectral directions.
-/

namespace AdaBoost.Entry

open AdaBoost ConcretePrefix Interval Algebra

def cyclePBounds : Interval :=
  ⟨0.6371168378188473629192706693, 0.6371168378188473629192706694⟩

def cycleDBounds : Interval :=
  ⟨0.2579953829559566683838452398, 0.2579953829559566683838452400⟩

theorem cycleP_enclosed : cyclePBounds.Contains cycleP := by
  constructor <;>
    norm_num [cyclePBounds] <;>
    have hp₀ := cycleP_mem.1 <;>
    have hp₁ := cycleP_mem.2 <;>
    unfold cyclePLower at hp₀ <;> unfold cyclePUpper at hp₁ <;> linarith

theorem cycleD_enclosed : cycleDBounds.Contains cycleD := by
  constructor <;> norm_num [cycleDBounds] <;> linarith [cycleD_bounds.1, cycleD_bounds.2]

def thetaABounds : Interval := ⟨0.580405272518281104, 0.580405291461442916⟩
def etaBBounds : Interval := ⟨0.705067523141833, 0.705067554266809⟩
def chiBBounds : Interval := ⟨1.01349886578531906, 1.01349888527878103⟩

def marginalBoundsA (i : Fin 4) : Interval :=
  Interval.sum fun k : Fin 5 => endpointBounds[(rows.symm (i, k)).val]

def marginalBoundsB (k : Fin 5) : Interval :=
  Interval.sum fun i : Fin 4 => endpointBounds[(rows.symm (i, k)).val]

private def fromCycleP (w : Interval) : Interval :=
  ((Interval.point 1).sub w).sub cyclePBounds

def xABox : Interval := fromCycleP (marginalBoundsA 1)
def xBBox : Interval := fromCycleP (marginalBoundsB 1)
def tABox : Interval :=
  (((marginalBoundsA 3).sub cycleDBounds).div xABox).sub thetaABounds
def tBBox : Interval :=
  ((((marginalBoundsB 3).sub cycleDBounds).add
    ((marginalBoundsB 4).mul (Interval.point (1 / 2)))).div xBBox).sub etaBBounds
def zBBox : Interval := ((marginalBoundsB 4).div xBBox).sub chiBBounds

def inside (i : Interval) (a b : ℚ) : Prop := a < i.lo ∧ i.hi < b

instance (i : Interval) (a b : ℚ) : Decidable (inside i a b) := by
  unfold inside
  infer_instance

set_option maxRecDepth 20000 in
set_option maxHeartbeats 0 in
private theorem entry_computation :
    inside xABox 0.0000000213810 0.0000000213811 ∧
    inside xBBox 0.0000000131657 0.0000000131659 ∧
    inside tABox (-0.000000154) (-0.000000134) ∧
    inside tBBox 0.0000484 0.0000485 ∧
    inside zBBox 0.000394 0.000395 := by
  decide +kernel

private theorem strict_between {b : Interval} {x : ℝ} {l u : ℚ}
    (h : b.Contains x) (h' : inside b l u) : (l : ℝ) < x ∧ x < (u : ℝ) :=
  ⟨(by exact_mod_cast h'.1 : (l : ℝ) < (b.lo : ℝ)).trans_le h.1,
   h.2.trans_lt (by exact_mod_cast h'.2)⟩

/-- Endpoint enclosures in Proposition 14. The three directions must lie within
the displayed rational slope intervals. All other inputs are checked here. -/
theorem endpoint_bounds {w : ℕ → (Fin 4 × Fin 5) → ℝ} {j : ℕ → Column}
    (tr : Trajectory (augment M0) w j) (hstart : w 0 = start)
    {θA ηB χB : ℝ}
    (hθ : thetaABounds.Contains θA) (hη : etaBBounds.Contains ηB) (hχ : chiBBounds.Contains χB) :
    let a := marginalA (w 140)
    let b := marginalB (w 140)
    let xA := 1 - a 1 - cycleP
    let xB := 1 - b 1 - cycleP
    0.0000000213810 < xA ∧ xA < 0.0000000213811 ∧
    0.0000000131657 < xB ∧ xB < 0.0000000131659 ∧
    -0.000000154 < (a 3 - cycleD) / xA - θA ∧
      (a 3 - cycleD) / xA - θA < -0.000000134 ∧
    0.0000484 < (b 3 - cycleD + b 4 * (1 / 2)) / xB - ηB ∧
      (b 3 - cycleD + b 4 * (1 / 2)) / xB - ηB < 0.0000485 ∧
    0.000394 < b 4 / xB - χB ∧ b 4 / xB - χB < 0.000395 := by
  dsimp only
  have ma i : (marginalBoundsA i).Contains (marginalA (w 140) i) := by
    apply Interval.sum_contains
    intro k
    simpa only [Equiv.apply_symm_apply] using endpoint_enclosed tr hstart (rows.symm (i, k))
  have mb k : (marginalBoundsB k).Contains (marginalB (w 140) k) := by
    apply Interval.sum_contains
    intro i
    simpa only [Equiv.apply_symm_apply] using endpoint_enclosed tr hstart (rows.symm (i, k))
  have hxA : xABox.Contains (1 - marginalA (w 140) 1 - cycleP) := by
    simpa only [xABox, fromCycleP, Rat.cast_one] using
      sub_contains (sub_contains (contains_point 1) (ma 1)) cycleP_enclosed
  have hxB : xBBox.Contains (1 - marginalB (w 140) 1 - cycleP) := by
    simpa only [xBBox, fromCycleP, Rat.cast_one] using
      sub_contains (sub_contains (contains_point 1) (mb 1)) cycleP_enclosed
  obtain ⟨cA, cB, ctA, ctB, czB⟩ := entry_computation
  have nzA : xABox.avoidsZero := Or.inl ((by norm_num : (0 : ℚ) < 0.0000000213810).trans cA.1)
  have nzB : xBBox.avoidsZero := Or.inl ((by norm_num : (0 : ℚ) < 0.0000000131657).trans cB.1)
  have htA := sub_contains (div_contains (sub_contains (ma 3) cycleD_enclosed) hxA nzA) hθ
  have htB := sub_contains (div_contains (add_contains (sub_contains (mb 3) cycleD_enclosed)
    (mul_contains (mb 4) (contains_point (1 / 2)))) hxB nzB) hη
  have hzB := sub_contains (div_contains (mb 4) hxB nzB) hχ
  obtain ⟨ha₀, ha₁⟩ := strict_between hxA cA
  obtain ⟨hb₀, hb₁⟩ := strict_between hxB cB
  obtain ⟨hta₀, hta₁⟩ := strict_between htA ctA
  obtain ⟨htb₀, htb₁⟩ := strict_between htB ctB
  obtain ⟨hzb₀, hzb₁⟩ := strict_between hzB czB
  norm_num at ha₀ ha₁ hb₀ hb₁ hta₀ hta₁ htb₀ htb₁ hzb₀ hzb₁ ⊢
  exact ⟨ha₀, ha₁, hb₀, hb₁, hta₀, hta₁, htb₀, htb₁, hzb₀, hzb₁⟩

set_option maxRecDepth 4096 in
private theorem lastA_column :
    columns (choices[129]'(by rw [choices_length]; decide)) = .inl (.inl 1) := by decide

set_option maxRecDepth 4096 in
private theorem lastB_column :
    columns (choices[139]'(by rw [choices_length]; decide)) = .inl (.inr 1) := by decide

set_option maxRecDepth 4096 in
private theorem B_last_ten :
    ∀ k : Fin 10, ∃ i : Fin 4,
      columns (choices[130 + k.val]'(by rw [choices_length]; omega)) = .inl (.inr i) := by
  decide

/-- Both marginal chart constraints hold exactly at the entry time. -/
theorem endpoint_chart_of_choices {w : ℕ → CompactRow → ℝ} {j : ℕ → Column}
    (tr : Trajectory (augment M0) w j) {a₀ : Fin 4 → ℝ} {b₀ : Fin 5 → ℝ}
    (hda : Distribution a₀) (hdb : Distribution b₀) (hstart : w 0 = product a₀ b₀)
    (chosen : ∀ k : Fin choices.length, j k.val = columns (choices[k.val])) :
    let a := marginalA (w 140)
    let b := marginalB (w 140)
    w 140 = product (simplexA (1 - a 1) (a 3)) (simplexB (1 - b 1) (b 3) (b 4)) := by
  dsimp only
  have prodform := trajectory_augmented_product_form signMatrix_LA signMatrix_LB
    hda hdb tr hstart
  have hA : j 129 = .inl (.inl 1) :=
    (chosen ⟨129, by rw [choices_length]; decide⟩).trans lastA_column
  have hB : j 139 = .inl (.inr 1) :=
    (chosen ⟨139, by rw [choices_length]; decide⟩).trans lastB_column
  have frozen (n : ℕ) (hn : n ≤ 10) : marginalA (w (130 + n)) = marginalA (w 130) := by
    induction n with
    | zero => rfl
    | succ n ih =>
      have hsmall : n < 10 := by omega
      obtain ⟨i, hi⟩ := B_last_ten ⟨n, hsmall⟩
      have h := chosen ⟨130 + n, by rw [choices_length]; omega⟩
      have atB : j (130 + n) = .inl (.inr i) := h.trans hi
      exact (augmented_marginals_stepB signMatrix_LB tr (prodform _) atB).1.trans (ih (by omega))
  have aRegular : Regular LA (marginalA (w 129)) 1 := by
    simpa only [hA, Regular, edge_augment_inl, M0, edge_block_inl] using tr.regular 129
  have bRegular : Regular LB (marginalB (w 139)) 1 := by
    simpa only [hB, Regular, edge_augment_inl, M0, edge_block_inr] using tr.regular 139
  have aBalanced : edge LA (marginalA (w 140)) 1 = 0 := by
    have eqA := (augmented_marginals_stepA signMatrix_LA tr (prodform _) hA).1
    rw [frozen 10 le_rfl, show marginalA (w 130) = _ from eqA]
    exact edge_update_self signMatrix_LA aRegular (distribution_marginalA (tr.distribution 129))
  have bBalanced : edge LB (marginalB (w 140)) 1 = 0 := by
    have eqB := (augmented_marginals_stepB signMatrix_LB tr (prodform _) hB).2
    rw [show marginalB (w 140) = _ from eqB]
    exact edge_update_self signMatrix_LB bRegular (distribution_marginalB (tr.distribution 139))
  calc
    w 140 = product (marginalA (w 140)) (marginalB (w 140)) := prodform 140
    _ = _ := congrArg₂ product
      (simplexA_of_balanced (distribution_marginalA (tr.distribution 140)) aBalanced)
      (simplexB_of_balanced (distribution_marginalB (tr.distribution 140)) bBalanced)

theorem endpoint_chart {w : ℕ → CompactRow → ℝ} {j : ℕ → Column}
    (tr : Trajectory (augment M0) w j) (hstart : w 0 = start) :
    let a := marginalA (w 140)
    let b := marginalB (w 140)
    w 140 = product (simplexA (1 - a 1) (a 3)) (simplexB (1 - b 1) (b 3) (b 4)) :=
  endpoint_chart_of_choices tr distribution_a0 distribution_b0 hstart
    (all_trajectories_choose_prefix tr hstart)

end AdaBoost.Entry
