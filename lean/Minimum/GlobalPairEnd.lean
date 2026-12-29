import Minimum.GlobalPair
import Minimum.GlobalMatched

/-! Convergence from the finite estimates for successive words. -/
namespace AdaBoost.Grid
open Extras GlobalPrefix GlobalConvergence Filter
open scoped Topology
variable {n : ℕ} {X : Array ℕ} {w : ℕ → R n} {j : ℕ → Cols X} {r L C B q : ℝ}

theorem finiteCycle_of_matched (tr : Trajectory (matrix n X) w j) (a : ℕ)
    (s : List ℕ) (H : Mask n) (hs : 0 < s.length) (hL : 0 ≤ L) (hl : L < 1)
    (hq : 0 ≤ q) (hq' : q < 1) (hC : 0 ≤ C)
    (hd : ∀ i k, ‖restrict H (w (a+i*s.length)) - restrict H (w (a+k*s.length))‖ ≤ 2*r)
    (hp : ∀ i k, ‖restrict H (w (a+(i+1)*s.length)) - restrict H (w (a+(k+1)*s.length))‖ ≤
      L * ‖restrict H (w (a+i*s.length)) - restrict H (w (a+k*s.length))‖ + C * (q^i + q^k))
    (he : ∀ k, Small H (w (a+k*s.length)) (B * q^k))
    (hc : ∀ k, Matched H w j (a+k*s.length) s) : FiniteCycle w := by
  have first : Matched H w j a s := by simpa using hc 0
  let core : Set (Fin n) := {i | H i = true}
  classical
  refine finiteCycle_of_pairs (r := r) (a := a) (signs n X) tr hs (fun t => j (a+t)) core
    (fun k => restrict H (w (a+k*s.length))) hL hl hq hq' hC ?_ ?_ ?_ ?_ ?_ ?_
  · simpa only [dist_eq_norm] using hd
  · simpa only [dist_eq_norm] using hp
  · have tn : Tendsto (fun k : ℕ => |B| * q^k) atTop (𝓝 0) := by
      simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hq hq').const_mul |B|
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds tn
      (fun _ => dist_nonneg) ?_
    intro k
    simp only [dist_eq_norm]
    apply (pi_norm_le_iff_of_nonneg (by positivity : 0 ≤ |B| * q^k)).mpr
    intro i
    cases hi : H i
    · simp only [Pi.sub_apply, restrict, hi, Bool.false_eq_true, ↓reduceIte, zero_sub,
        norm_neg,Real.norm_eq_abs,abs_of_nonneg ((tr.distribution _).1 i)]
      exact (he k i hi).trans (mul_le_mul_of_nonneg_right (le_abs_self _) (by positivity))
    · simp only [Pi.sub_apply, restrict, hi, ↓reduceIte, sub_self, norm_zero]
      positivity
  · intro k i hi
    exact ite_eq_right hi
  · intro t ht k i hi
    simp only [matrix, (hc k).agree t ht i hi, first.agree t ht i hi]
  · intro t ht v hv
    refine regular_of_group_floor core (signs n X) (fun k => tr.distribution _) hv ?_
    intro b hb
    let sign := decide (b = -1)
    refine ⟨val 1,val_pos.mpr (by decide),?_⟩
    intro k
    have h := (hc k).floor t ht sign
    rw [G,Finset.sum_filter] at h
    refine h.trans (le_of_eq (Finset.sum_congr rfl ?_))
    intro i _
    by_cases hi : H i = true
    · have heq := first.agree t ht i hi
      rcases hb with rfl|rfl <;> cases hi' : bad s[t] i <;>
        norm_num [core,hi,matrix,heq,hi',sign]
    · simp [core,hi]

end AdaBoost.Grid
