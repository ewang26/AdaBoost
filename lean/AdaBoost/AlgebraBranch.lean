import AdaBoost.Algebra
import AdaBoost.Structural

/-!
# The rational branch maps are the actual five AdaBoost updates

A homogeneous update multiplies each component by the mass of the opposite
sign class. Normalizing its output is one AdaBoost step. At each claimed
projective cancellation, the uncancelled vector has nonzero total mass,
which also proves the cancellation is valid.
-/

open scoped BigOperators

namespace AdaBoost.Algebra

noncomputable section

set_option maxHeartbeats 3000000
set_option maxRecDepth 5000

private def total (v : Fin 5 → ℝ) : ℝ := ∑ i, v i

private def plusMass (v : Fin 5 → ℝ) (j : Fin 4) : ℝ :=
  ∑ i, if LB i j = 1 then v i else 0

private def minusMass (v : Fin 5 → ℝ) (j : Fin 4) : ℝ :=
  ∑ i, if LB i j = 1 then 0 else v i

private def normalized (v : Fin 5 → ℝ) : Fin 5 → ℝ := fun i => v i / total v

private def homogeneous (v : Fin 5 → ℝ) (j : Fin 4) : Fin 5 → ℝ :=
  fun i => v i * (if LB i j = 1 then minusMass v j else plusMass v j)

private def Good (v : Fin 5 → ℝ) : Prop :=
  Distribution v ∧ ∀ i : Fin 4, 0 < v i.castSucc

private theorem regular_of_good {v : Fin 5 → ℝ} (hv : Good v) (j : Fin 4) :
    Regular LB v j := by
  obtain ⟨⟨ipos, hipos⟩, ⟨ineg, hineg⟩⟩ := mixedColumns_LA j
  apply abs_lt.mpr
  constructor
  · have hh : ∑ i, -v i < ∑ i, v i * LB i j := by
      apply Finset.sum_lt_sum
      · intro i _
        rcases signMatrix_LB i j with h | h <;> rw [h] <;> nlinarith [hv.1.1 i]
      · refine ⟨ipos.castSucc, Finset.mem_univ _, ?_⟩
        rw [LB_castSucc, hipos]
        nlinarith [hv.2 ipos]
    simpa only [Finset.sum_neg_distrib, hv.1.2, edge] using hh
  · have hh : ∑ i, v i * LB i j < ∑ i, v i := by
      apply Finset.sum_lt_sum
      · intro i _
        rcases signMatrix_LB i j with h | h <;> rw [h] <;> nlinarith [hv.1.1 i]
      · refine ⟨ineg.castSucc, Finset.mem_univ _, ?_⟩
        rw [LB_castSucc, hineg]
        nlinarith [hv.2 ineg]
    simpa only [hv.1.2, edge] using hh

private theorem good_update {v : Fin 5 → ℝ} (hv : Good v) (j : Fin 4) :
    Good (update LB v j) :=
  ⟨update_distribution signMatrix_LB (regular_of_good hv j) hv.1,
    fun i => div_pos (hv.2 i) (denominator_pos signMatrix_LB (regular_of_good hv j) _)⟩

private theorem sum_masses (v : Fin 5 → ℝ) (j : Fin 4) :
    plusMass v j + minusMass v j = total v := by
  unfold plusMass minusMass total
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  split_ifs <;> simp

private theorem sum_signed (v : Fin 5 → ℝ) (j : Fin 4) :
    ∑ i, v i * LB i j = plusMass v j - minusMass v j := by
  unfold plusMass minusMass
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rcases signMatrix_LB i j with h | h <;> rw [h] <;> norm_num

private theorem edge_normalized (v : Fin 5 → ℝ) (j : Fin 4) :
    edge LB (normalized v) j = (plusMass v j - minusMass v j) / total v := by
  unfold edge normalized
  simp_rw [div_mul_eq_mul_div]
  rw [← Finset.sum_div, sum_signed]

private theorem total_homogeneous (v : Fin 5 → ℝ) (j : Fin 4) :
    total (homogeneous v j) = 2 * plusMass v j * minusMass v j := by
  have hterm (i : Fin 5) :
      homogeneous v j i =
        (if LB i j = 1 then v i else 0) * minusMass v j +
        (if LB i j = 1 then 0 else v i) * plusMass v j := by
    unfold homogeneous
    split_ifs <;> simp
  unfold total
  simp_rw [hterm, Finset.sum_add_distrib, ← Finset.sum_mul]
  change plusMass v j * minusMass v j + minusMass v j * plusMass v j = _
  ring

private theorem homogeneous_transition {v w : Fin 5 → ℝ} {j : Fin 4} {scale : ℝ}
    (hv : total v ≠ 0) (hg : Good (normalized v))
    (h : homogeneous v j = fun i => scale * w i) :
    total w ≠ 0 ∧ Good (normalized w) ∧ update LB (normalized v) j = normalized w := by
  have hreg := regular_of_good hg j
  rw [Regular, edge_normalized] at hreg
  have hsum := sum_masses v j
  have hp : plusMass v j ≠ 0 := by
    intro hz
    rw [hz, zero_add] at hsum
    rw [hz, zero_sub, neg_div, hsum, div_self hv, abs_neg, abs_one] at hreg
    exact (lt_irrefl _ hreg)
  have hn : minusMass v j ≠ 0 := by
    intro hz
    rw [hz, add_zero] at hsum
    rw [hz, sub_zero, hsum, div_self hv, abs_one] at hreg
    exact (lt_irrefl _ hreg)
  have ht : total (homogeneous v j) ≠ 0 := by
    rw [total_homogeneous]
    exact mul_ne_zero (mul_ne_zero (by norm_num) hp) hn
  have heqTotal : total (homogeneous v j) = scale * total w := by
    rw [h, total, total, Finset.mul_sum]
  have hprod : scale * total w ≠ 0 := heqTotal ▸ ht
  have hs : scale ≠ 0 := left_ne_zero_of_mul hprod
  have hw : total w ≠ 0 := right_ne_zero_of_mul hprod
  have hnorm : normalized (homogeneous v j) = normalized w := by
    funext i
    change homogeneous v j i / total (homogeneous v j) = w i / total w
    rw [heqTotal, congrFun h i]
    exact mul_div_mul_left _ _ hs
  have hUpdate : update LB (normalized v) j = normalized (homogeneous v j) := by
    funext i
    simp only [update, edge_normalized, normalized, homogeneous, total_homogeneous]
    rcases signMatrix_LB i j with hSign | hSign
    · simp only [hSign, ite_true, mul_one]
      have hden : 1 + (plusMass v j - minusMass v j) / total v = 2 * plusMass v j / total v := by
        apply (eq_div_iff hv).2
        rw [add_mul, div_mul_cancel₀ _ hv, one_mul, ← hsum]
        ring
      rw [hden]
      field_simp [hv, hp, hn]
    · have hne : (-1 : ℝ) ≠ 1 := by norm_num
      simp only [hSign, hne, ite_false, mul_neg, mul_one]
      have hden : 1 + -((plusMass v j - minusMass v j) / total v) = 2 * minusMass v j / total v := by
        apply (eq_div_iff hv).2
        rw [add_mul, neg_mul, div_mul_cancel₀ _ hv, one_mul, ← hsum]
        ring
      rw [hden]
      field_simp [hv, hp, hn]
  have hStep := hUpdate.trans hnorm
  exact ⟨hw, hStep ▸ good_update hg j, hStep⟩

private def projective0 (p d e : ℝ) : Fin 5 → ℝ :=
  ![2*p - 1,
    2 - 2*p,
    -2*d - 2*e + 1,
    2*d,
    2*e]

private def projective1 (p d e : ℝ) : Fin 5 → ℝ :=
  ![1 - 2*p,
    -2*p,
    2*d + 2*e - 1,
    -2*d,
    -2*e]

private def projective2 (p d e : ℝ) : Fin 5 → ℝ :=
  ![(2*p - 1)*(d + e + p),
    2*p*(-d - e + p),
    -(d + e + p)*(2*d + 2*e - 1),
    2*d*(-d - e + p),
    2*e*(-d - e + p)]

private def projective3 (p d e : ℝ) : Fin 5 → ℝ :=
  ![(2*p - 1)*(d + e + p)*(-2*d^2 - 6*d*e - 4*d*p + d - 4*e^2 - 2*e*p + e + 2*p^2 + p),
    2*p*(-d - e + p)*(-2*d^2 - 2*d*e + 4*d*p - d + 2*e*p - e + 2*p^2 - p),
    -(d + e + p)*(2*d + 2*e - 1)*(-2*d^2 - 2*d*e + 4*d*p - d + 2*e*p - e + 2*p^2 - p),
    2*d*(-d - e + p)*(-2*d^2 - 6*d*e - 4*d*p + d - 4*e^2 - 2*e*p + e + 2*p^2 + p),
    2*e*(-d - e + p)*(-2*d^2 - 2*d*e + 4*d*p - d + 2*e*p - e + 2*p^2 - p)]

private def projective4 (p d e : ℝ) : Fin 5 → ℝ :=
  ![(2*p - 1)*(d + e + p)*(-2*d^2 - 6*d*e - 4*d*p + d - 4*e^2 - 2*e*p + e + 2*p^2 + p),
    2*(-2*d^2 - 2*d*e + 4*d*p - d + 2*e*p - e + 2*p^2 - p)*(-2*d^2 - 6*d*e - 3*d*p + d - 4*e^2 - e*p + e + p^2 + p),
    -(d + e + p)*(2*d + 2*e - 1)*(-2*d^2 - 2*d*e + 4*d*p - d + 2*e*p - e + 2*p^2 - p),
    2*d*(-d - e + p)*(-2*d^2 - 6*d*e - 4*d*p + d - 4*e^2 - 2*e*p + e + 2*p^2 + p),
    2*e*(-d - e + p)*(-2*d^2 - 2*d*e + 4*d*p - d + 2*e*p - e + 2*p^2 - p)]

private def projective5 (p d e : ℝ) : Fin 5 → ℝ :=
  ![(2*p - 1)*(d + e + p)*(-2*d^2 - 6*d*e - 4*d*p + d - 4*e^2 - 2*e*p + e + 2*p^2 + p)*(8*d^4 + 32*d^3*e - 2*d^3 + 40*d^2*e^2 - 24*d^2*e*p - 24*d^2*p^2 + 6*d^2*p - d^2 + 16*d*e^3 - 32*d*e^2*p + 6*d*e^2 - 24*d*e*p^2 + 12*d*e*p - 2*d*e + 10*d*p^2 - 2*d*p - 8*e^3*p + 4*e^3 - 8*e^2*p^2 + 6*e^2*p - e^2 + 4*e*p^2 - 2*e*p + 2*p^3 - p^2),
    2*(-2*d^2 - 2*d*e + 4*d*p - d + 2*e*p - e + 2*p^2 - p)*(-2*d^2 - 6*d*e - 3*d*p + d - 4*e^2 - e*p + e + p^2 + p)*(8*d^4 + 32*d^3*e - 2*d^3 + 40*d^2*e^2 - 24*d^2*e*p - 24*d^2*p^2 + 6*d^2*p - d^2 + 16*d*e^3 - 32*d*e^2*p + 6*d*e^2 - 24*d*e*p^2 + 12*d*e*p - 2*d*e + 10*d*p^2 - 2*d*p - 8*e^3*p + 4*e^3 - 8*e^2*p^2 + 6*e^2*p - e^2 + 4*e*p^2 - 2*e*p + 2*p^3 - p^2),
    -(d + e + p)*(2*d + 2*e - 1)*(-2*d^2 - 2*d*e + 4*d*p - d + 2*e*p - e + 2*p^2 - p)*(8*d^4 + 32*d^3*e - 8*d^3*p + 2*d^3 + 40*d^2*e^2 - 56*d^2*e*p + 16*d^2*e - 48*d^2*p^2 + 22*d^2*p - 3*d^2 + 16*d*e^3 - 72*d*e^2*p + 26*d*e^2 - 72*d*e*p^2 + 44*d*e*p - 6*d*e - 8*d*p^3 + 22*d*p^2 - 6*d*p - 24*e^3*p + 12*e^3 - 32*e^2*p^2 + 22*e^2*p - 3*e^2 + 12*e*p^2 - 6*e*p + 8*p^4 + 2*p^3 - 3*p^2),
    2*d*(-d - e + p)*(-2*d^2 - 6*d*e - 4*d*p + d - 4*e^2 - 2*e*p + e + 2*p^2 + p)*(8*d^4 + 32*d^3*e - 8*d^3*p + 2*d^3 + 40*d^2*e^2 - 56*d^2*e*p + 16*d^2*e - 48*d^2*p^2 + 22*d^2*p - 3*d^2 + 16*d*e^3 - 72*d*e^2*p + 26*d*e^2 - 72*d*e*p^2 + 44*d*e*p - 6*d*e - 8*d*p^3 + 22*d*p^2 - 6*d*p - 24*e^3*p + 12*e^3 - 32*e^2*p^2 + 22*e^2*p - 3*e^2 + 12*e*p^2 - 6*e*p + 8*p^4 + 2*p^3 - 3*p^2),
    2*e*(-d - e + p)*(-2*d^2 - 2*d*e + 4*d*p - d + 2*e*p - e + 2*p^2 - p)*(8*d^4 + 32*d^3*e - 8*d^3*p + 2*d^3 + 40*d^2*e^2 - 56*d^2*e*p + 16*d^2*e - 48*d^2*p^2 + 22*d^2*p - 3*d^2 + 16*d*e^3 - 72*d*e^2*p + 26*d*e^2 - 72*d*e*p^2 + 44*d*e*p - 6*d*e - 8*d*p^3 + 22*d*p^2 - 6*d*p - 24*e^3*p + 12*e^3 - 32*e^2*p^2 + 22*e^2*p - 3*e^2 + 12*e*p^2 - 6*e*p + 8*p^4 + 2*p^3 - 3*p^2)]

private theorem projective_step_0 (p d e : ℝ) :
    homogeneous (projective0 p d e) 0 = fun k => (2*(p - 1)) * projective1 p d e k := by
  funext z
  fin_cases z <;>
    norm_num [homogeneous, plusMass, minusMass, LB, projective0, projective1,
      Fin.sum_univ_succ] <;> ring_nf <;> simp

private theorem projective_step_1 (p d e : ℝ) :
    homogeneous (projective1 p d e) 2 = fun k => (2) * projective2 p d e k := by
  funext z
  fin_cases z <;>
    norm_num [homogeneous, plusMass, minusMass, LB, projective1, projective2,
      Fin.sum_univ_succ] <;> ring_nf <;> simp

private theorem projective_step_2 (p d e : ℝ) :
    homogeneous (projective2 p d e) 3 = fun k => (1) * projective3 p d e k := by
  funext z
  fin_cases z <;>
    norm_num [homogeneous, plusMass, minusMass, LB, projective2, projective3,
      Fin.sum_univ_succ] <;> ring_nf <;> simp

private theorem projective_step_3 (p d e : ℝ) :
    homogeneous (projective3 p d e) 0 = fun k => (2*p*(-d - e + p)*(-2*d^2 - 2*d*e + 4*d*p - d + 2*e*p - e + 2*p^2 - p)) * projective4 p d e k := by
  funext z
  fin_cases z <;>
    norm_num [homogeneous, plusMass, minusMass, LB, projective3, projective4,
      Fin.sum_univ_succ] <;> ring_nf <;> simp

private theorem projective_step_4 (p d e : ℝ) :
    homogeneous (projective4 p d e) 1 = fun k => (1) * projective5 p d e k := by
  funext z
  fin_cases z <;>
    norm_num [homogeneous, plusMass, minusMass, LB, projective4, projective5,
      Fin.sum_univ_succ] <;> ring_nf <;> simp

private theorem total_projective0 (p d e : ℝ) : total (projective0 p d e) = 2 := by
  simp [total, projective0, Fin.sum_univ_succ]
  ring

private theorem normalized_projective0 (p d e : ℝ) :
    normalized (projective0 p d e) = simplexB p d e := by
  funext i
  simp only [normalized, total_projective0]
  fin_cases i <;> simp [projective0, simplexB] <;> ring

private theorem good_simplexB (p d e : ℝ) (hp : 1 / 2 < p) (hp' : p < 1)
    (hd : 0 < d) (he : 0 ≤ e) (hde : d + e < 1 / 2) : Good (simplexB p d e) := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro i
    fin_cases i <;> simp [simplexB] <;> linarith
  · simp [simplexB, Fin.sum_univ_succ]
  · intro i
    fin_cases i <;> norm_num [simplexB] <;> linarith

private theorem total_projective5_p (p d e : ℝ) :
    total (projective5 p d e) = denominatorBP p d e * (2*(8*d^4 + 32*d^3*e - 2*d^3 + 40*d^2*e^2 - 24*d^2*e*p - 24*d^2*p^2 + 6*d^2*p - d^2 + 16*d*e^3 - 32*d*e^2*p + 6*d*e^2 - 24*d*e*p^2 + 12*d*e*p - 2*d*e + 10*d*p^2 - 2*d*p - 8*e^3*p + 4*e^3 - 8*e^2*p^2 + 6*e^2*p - e^2 + 4*e*p^2 - 2*e*p + 2*p^3 - p^2)) := by
  simp [total, projective5, denominatorBP, Fin.sum_univ_succ]
  ring

private theorem total_projective5_d (p d e : ℝ) :
    total (projective5 p d e) = denominatorBD p d e * (2*(8*d^4 + 32*d^3*e - 8*d^3*p + 2*d^3 + 40*d^2*e^2 - 56*d^2*e*p + 16*d^2*e - 48*d^2*p^2 + 22*d^2*p - 3*d^2 + 16*d*e^3 - 72*d*e^2*p + 26*d*e^2 - 72*d*e*p^2 + 44*d*e*p - 6*d*e - 8*d*p^3 + 22*d*p^2 - 6*d*p - 24*e^3*p + 12*e^3 - 32*e^2*p^2 + 22*e^2*p - 3*e^2 + 12*e*p^2 - 6*e*p + 8*p^4 + 2*p^3 - 3*p^2)) := by
  simp [total, projective5, denominatorBD, Fin.sum_univ_succ]
  ring

private theorem chart_projective5 (p d e : ℝ) (h : total (projective5 p d e) ≠ 0) :
    (1 - normalized (projective5 p d e) 1,
      normalized (projective5 p d e) 3, normalized (projective5 p d e) 4) =
    branch0B (p,d,e) := by
  have hp : denominatorBP p d e ≠ 0 := by
    intro hz
    apply h
    rw [total_projective5_p, hz, zero_mul]
  have hd : denominatorBD p d e ≠ 0 := by
    intro hz
    apply h
    rw [total_projective5_d, hz, zero_mul]
  have hde : denominatorBE p d e = denominatorBD p d e := by
    unfold denominatorBE denominatorBD
    ring
  simp only [normalized, branch0B, Prod.mk.injEq, hde]
  refine ⟨?_, ?_, ?_⟩
  · field_simp [h, hp]
    simp [total, projective5, numeratorBP, denominatorBP, Fin.sum_univ_succ]
    ring
  · rw [div_eq_div_iff h hd]
    simp [total, projective5, numeratorBD, denominatorBD, Fin.sum_univ_succ]
    ring
  · rw [div_eq_div_iff h hd]
    simp [total, projective5, numeratorBE, denominatorBD, Fin.sum_univ_succ]
    ring

/-- The phase-zero branch in the nonnegative B chart, including the A face. -/
theorem word0B_eq_branch (p d e : ℝ) (hp : 1 / 2 < p) (hp' : p < 1)
    (hd : 0 < d) (he : 0 ≤ e) (hde : d + e < 1 / 2) :
    updateWord LB word0 (simplexB p d e) =
      simplexB (branch0B (p,d,e)).1 (branch0B (p,d,e)).2.1 (branch0B (p,d,e)).2.2 := by
  have hv0 : total (projective0 p d e) ≠ 0 := by rw [total_projective0]; norm_num
  have hg0 : Good (normalized (projective0 p d e)) := by
    rw [normalized_projective0]
    exact good_simplexB p d e hp hp' hd he hde
  obtain ⟨hv1, hg1, hs0⟩ := homogeneous_transition hv0 hg0 (projective_step_0 p d e)
  obtain ⟨hv2, hg2, hs1⟩ := homogeneous_transition hv1 hg1 (projective_step_1 p d e)
  obtain ⟨hv3, hg3, hs2⟩ := homogeneous_transition hv2 hg2 (projective_step_2 p d e)
  obtain ⟨hv4, hg4, hs3⟩ := homogeneous_transition hv3 hg3 (projective_step_3 p d e)
  obtain ⟨hv5, _, hs4⟩ := homogeneous_transition hv4 hg4 (projective_step_4 p d e)
  have h5 : updateWord LB word0 (simplexB p d e) = normalized (projective5 p d e) := by
    simp only [updateWord, word0, List.foldl_cons, List.foldl_nil,
      ← normalized_projective0 p d e, hs0, hs1, hs2, hs3, hs4]
  have hbal : edge LB (normalized (projective5 p d e)) 1 = 0 := by
    rw [← hs4]
    exact edge_update_self signMatrix_LB (regular_of_good hg4 1) hg4.1
  have hdist : Distribution (normalized (projective5 p d e)) := by
    rw [← hs4]
    exact (good_update hg4 1).1
  have H := simplexB_of_balanced hdist hbal
  have C := chart_projective5 p d e hv5
  rw [h5, H]
  simpa only using congrArg (fun v : ℝ × ℝ × ℝ => simplexB v.1 v.2.1 v.2.2) C

/-- The corresponding phase-zero branch of gadget A. -/
theorem word0A_eq_branch (p d : ℝ) (hp : 1 / 2 < p) (hp' : p < 1)
    (hd : 0 < d) (hd' : d < 1 / 2) :
    updateWord LA word0 (simplexA p d) =
      simplexA (branch0A (p,d)).1 (branch0A (p,d)).2 := by
  have h := word0B_eq_branch p d 0 hp hp' hd le_rfl (by simpa using hd')
  rw [branch0B_face] at h
  dsimp only at h
  rw [simplexB_zero_eq_face, simplexB_zero_eq_face, updateWord_LB_face] at h
  funext i
  simpa only [extendFace, Fin.snoc_castSucc] using congrFun h i.castSucc

end

end AdaBoost.Algebra
