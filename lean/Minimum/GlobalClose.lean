import Minimum.GlobalProgram

/-! Closing a return and bounding the next omitted mass. -/
namespace AdaBoost.Grid
open Extras
variable {n : ℕ} {a l : Block n} {w v : V n} {r δ : ℤ} {x z x' z' : R n} {b : ℝ}

theorem distance_bound (v w : V n) : ‖vec v - vec w‖ ≤ val (distance v w) := by
  apply (pi_norm_le_iff_of_nonneg (val_nonneg.mpr (big_nonneg _))).mpr
  intro i
  have hi := val_le.mpr (le_big (fun j : Fin n => |v[j.val] - w[j.val]|) i)
  simpa only [distance,val_abs,val_sub,Pi.sub_apply,vec,Real.norm_eq_abs] using hi

theorem close_bound (ok : closes a l w v r δ) (hδ : ‖z - vec w‖ ≤ val δ)
    (h1 : Rel a (z - vec w) (z' - vec v) 1)
    (h2 : Rel (comp a l) (x - z) (x' - z') (b + 1))
    (hx : ‖x-z‖ ≤ val r) (hl : l.add = 0) (hb : b ≤ 1) : ‖x' - z‖ ≤ val r := by
  obtain ⟨ha,hg,_,hc⟩ := ok
  have hadd : (comp a l).add = a.add := by simp [comp,hl,inc]
  have hc' := val_lt.mpr hc
  rw [two_mul] at hc'
  simp only [val_add] at hc'
  have hz : ‖z' - z‖ ≤ val (distance v w) + val δ + val (spread a δ) := by
    have t := h1.spread hδ
    have d := distance_bound v w
    have hw' : ‖vec w - z‖ ≤ val δ := by rwa [norm_sub_rev]
    linarith [norm_sub_le_norm_sub_add_norm_sub z' (vec v) z,
      norm_sub_le_norm_sub_add_norm_sub (vec v) (vec w) z]
  have hx' : ‖x' - z'‖ ≤ val (inc (gain (comp a l)) r) + val a.add * 2 := by
    refine h2.norm.trans (add_le_add
      ((mul_le_mul_of_nonneg_left hx (val_nonneg.mpr hg)).trans (mul_le_inc _ _)) ?_)
    rw [hadd]
    exact mul_le_mul_of_nonneg_left (by linarith) (val_nonneg.mpr ha)
  linarith [norm_sub_le_norm_sub_add_norm_sub x' z' z]

theorem small_of_covered {H : Mask n} {B : List (V n)} {y : R n} {b : ℝ}
    (h : Covered H B y b) (hb : 0 ≤ b) : Small H y (val (rate H B) * b) := by
  obtain ⟨p,hp,hy⟩ := h
  intro i hi
  refine (hy i hi).trans (mul_le_mul_of_nonneg_right (val_le.mpr ?_) hb)
  let m := fun p : V n => big (fun j : Fin n => if H j then 0 else p[j.val])
  have le : p[i.val] ≤ m p := by
    simpa only [m,hi,Bool.false_eq_true,↓reduceIte] using
      le_big (fun j : Fin n => if H j then 0 else p[j.val]) i
  refine le.trans ?_
  unfold rate
  induction B with
  | nil => simp at hp
  | cons q l ih =>
    rcases List.mem_cons.mp hp with hq|hp
    · subst q
      exact le_max_left _ _
    · exact le_max_of_le_right (ih hp)

end AdaBoost.Grid
