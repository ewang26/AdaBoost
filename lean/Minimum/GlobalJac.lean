import Minimum.GlobalGroups

/-!
# One normalization step on the active examples

Round the normalized center and each Jacobian entry down to the common grid.
In each sign group the matrix error includes one grid unit per active column.
Inactive rows and columns contribute zero.
-/
namespace AdaBoost.Grid
open GlobalConvergence.Propagation

variable {n : ℕ}

def groupSize (H c : Fin n → Bool) (b : Bool) : ℤ :=
  total fun i => if H i = true ∧ c i = b then 1 else 0

def jacErr (d m T : ℤ) : ℤ :=
  d + hi ((d:ℚ)*(1+d)*rat T / (rat m - d*rat T)^2)

def «calc» (v : V n) (H c : Fin n → Bool) (T : ℤ) : V n × Block n :=
  let a := group v H c false
  let b := group v H c true
  let w : V n := tab fun i =>
    if H i then lo (rat v[i.val] / (2 * rat (if c i then b else a))) else 0
  let A : M n := tab fun i =>
    let m := rat (if c i then b else a)
    let z := rat v[i.val] / m
    let diag := lo ((1-z)/(2*m))
    let off := lo ((0-z)/(2*m))
    tab fun j =>
      if H i = true ∧ H j = true ∧ c j = c i then
        if j = i then diag else off
      else 0
  let e := max 0 (max (jacErr (groupSize H c false) a T) (jacErr (groupSize H c true) b T))
  (w,⟨A,e,1⟩)

theorem calc_err_nonneg (v : V n) (H c : Fin n → Bool) (T : ℤ) :
    0 ≤ («calc» v H c T).2.err := le_max_left _ _

theorem groupSize_eq (H c : Fin n → Bool) (b : Bool) :
    groupSize H c b = (G H c b).card := by
  simp [groupSize,total_eq,G]

variable {v : V n} {H c : Fin n → Bool} {T : ℤ}

private theorem mass_eq (v : V n) (H c : Fin n → Bool) (t : Bool) :
    (if t then group v H c true else group v H c false) = group v H c t := by
  cases t <;> rfl

theorem calc_value (v : V n) (H c : Fin n → Bool) (T : ℤ) (i : Fin n) :
    vec («calc» v H c T).1 i = down S (F H c (vec v) i) := by
  simp only [«calc»,vec,tab,Vector.getElem_ofFn,mass_eq,F]
  by_cases hh : H i = true
  · simp only [hh,ite_true,val_lo]
    push_cast
    simp only [cast_rat,group_val,vec]
  · simp [hh,down]

theorem calc_center (v : V n) (H c : Fin n → Bool) (T : ℤ) :
    ‖F H c (vec v) - vec («calc» v H c T).1‖ ≤ val («calc» v H c T).2.add := by
  change ‖_‖ ≤ val 1
  rw [show val 1 = 1/(S:ℝ) by simp [val]]
  apply (pi_norm_le_iff_of_nonneg (div_nonneg zero_le_one spos.le)).mpr
  intro i
  rw [Pi.sub_apply,Real.norm_eq_abs,calc_value]
  exact down_error spos _

theorem calc_nonneg (hv : ∀ i : Fin n, 0 ≤ v[i.val])
    (hm : ∀ b, (n:ℝ) * val T < val (group v H c b)) (hT : 0 ≤ T) :
    ∀ i : Fin n, 0 ≤ («calc» v H c T).1[i.val] := by
  intro i
  rw [← val_nonneg]
  change 0 ≤ vec («calc» v H c T).1 i
  rw [calc_value]
  have hn : 0 ≤ F H c (vec v) i := by
    unfold F
    split
    · rw [← group_val]
      exact div_nonneg (val_nonneg.mpr (hv i))
        (mul_nonneg (by norm_num) ((mul_nonneg (Nat.cast_nonneg n)
          (val_nonneg.mpr hT)).trans (hm _).le))
    · exact le_rfl
  have hs := Int.floor_nonneg.mpr (mul_nonneg spos.le hn)
  exact div_nonneg (by exact_mod_cast hs) spos.le

private theorem entry (v : V n) (H c : Fin n → Bool) (T : ℤ) (i j : Fin n) :
    val (Grid.calc v H c T).2.A[i.val][j.val] =
      if H i = true ∧ H j = true ∧ c j = c i then
        down S (jac (G H c (c i)) (vec v) i j)
      else 0 := by
  simp only [Grid.calc,tab,Vector.getElem_ofFn,mass_eq]
  split
  · by_cases hij : j = i
    · simp only [hij, ite_true, val_lo,jac]
      push_cast
      simp only [cast_rat,group_val,vec]
    · simp only [hij, ite_false, val_lo,jac]
      push_cast
      simp only [cast_rat,group_val,vec]
  · exact val_zero

private theorem action (v : V n) (H c : Fin n → Bool) (T : ℤ) (x y : R n) (i : Fin n) :
    op (Grid.calc v H c T).2.A (y-x) i =
      if H i then
        ∑ j ∈ G H c (c i), down S (jac (G H c (c i)) (vec v) i j) * (y j - x j)
      else 0 := by
  by_cases hi : H i = true <;>
    simp [op_apply, entry,hi, G,Finset.sum_filter,ite_mul]

private theorem val_jacErr (H c : Fin n → Bool) (b : Bool) (v : V n) (T : ℤ) :
    let d := ((G H c b).card:ℝ)
    let m := ∑ j ∈ G H c b, vec v j
    val (jacErr (groupSize H c b) (group v H c b) T) =
      d*(1/S) + up S (d*(1+d)*val T/(m-d*val T)^2) := by
  simp only [jacErr,groupSize_eq,val_add,val_hi]
  push_cast
  simp only [cast_rat,group_val]
  congr 1
  simp [val,div_eq_mul_inv]

private theorem groupErr_le (H c : Fin n → Bool) (b : Bool) (v : V n) (T : ℤ) :
    jacErr (groupSize H c b) (group v H c b) T ≤ (Grid.calc v H c T).2.err := by
  cases b
  · exact le_max_of_le_right (le_max_left _ _)
  · exact le_max_of_le_right (le_max_right _ _)

/-- The rounded core Jacobian controls differences anywhere in the tube,
including points outside the simplex. -/
theorem calc_error (hv : ∀ i : Fin n, 0 ≤ v[i.val])
    (hm : ∀ b, (n:ℝ) * val T < val (group v H c b)) {x y : R n}
    (hx : ‖x - vec v‖ ≤ val T) (hy : ‖y - vec v‖ ≤ val T) :
    ‖(F H c y - F H c x) - op (Grid.calc v H c T).2.A (y - x)‖ ≤
      val (Grid.calc v H c T).2.err * ‖y-x‖ := by
  have hn := mul_nonneg (val_nonneg.mpr (calc_err_nonneg v H c T)) (norm_nonneg (y-x))
  apply (pi_norm_le_iff_of_nonneg hn).mpr
  intro i
  rw [Pi.sub_apply,Pi.sub_apply,action,Real.norm_eq_abs]
  by_cases hi : H i = true
  · have mem : i ∈ G H c (c i) := mem_G.mpr ⟨hi,rfl⟩
    have hc : ((G H c (c i)).card:ℝ) ≤ n := by
      exact_mod_cast (show (G H c (c i)).card ≤ n by
        simpa using Finset.card_le_univ (G H c (c i)))
    have mass : (G H c (c i)).card * val T < ∑ j ∈ G H c (c i), vec v j := by
      rw [← group_val]
      exact (mul_le_mul_of_nonneg_right hc ((norm_nonneg _).trans hx)).trans_lt (hm _)
    have he := rounded_group_error _ mem spos (fun j _ => val_nonneg.mpr (hv j)) hx hy mass
    have hle := val_le.mpr (groupErr_le H c (c i) v T)
    rw [val_jacErr] at hle
    simp only [F, hi, ite_true]
    exact he.trans (mul_le_mul_of_nonneg_right hle (norm_nonneg _))
  · simpa [F,hi] using hn

end AdaBoost.Grid
