import Minimum.GlobalConvergence

/-! Signed integers on a common dyadic grid for the small-row return maps. -/
namespace AdaBoost.Grid
open GlobalConvergence.Propagation

def S : ℤ := 2^148
noncomputable def val (z : ℤ) : ℝ := (z:ℝ) / S
def rat (z : ℤ) : ℚ := (z:ℚ) / S
def lo (q : ℚ) : ℤ := ⌊(S:ℚ)*q⌋
def hi (q : ℚ) : ℤ := ⌈(S:ℚ)*q⌉
abbrev V (n : ℕ) := Vector ℤ n
abbrev M (n : ℕ) := Vector (V n) n
abbrev R (n : ℕ) := Fin n → ℝ
variable {n : ℕ}
def tab {α : Type} (f : Fin n → α) := Vector.ofFn f
noncomputable def vec (v : V n) : R n := fun i => val v[i.val]
noncomputable def op (m : M n) : R n →L[ℝ] R n :=
  (Matrix.toLin' (Matrix.of fun i j : Fin n => val m[i.val][j.val])).toContinuousLinearMap
def total (f : Fin n → ℤ) : ℤ := ((List.finRange n).map f).sum
def big (f : Fin n → ℤ) : ℤ := (List.finRange n).foldr (fun i x => max (f i) x) 0
def mag (m : M n) : ℤ := big fun i : Fin n => total fun j : Fin n => |m[i.val][j.val]|
def prod (b a : M n) : M n := tab fun i => tab fun j =>
  (total fun k : Fin n => b[i.val][k.val] * a[k.val][j.val]) / S
def inc (x y : ℤ) : ℤ := -((-x*y)/S)
structure Block (n : ℕ) where
  A : M n
  err : ℤ
  add : ℤ
def comp (b a : Block n) : Block n :=
  let m := mag b.A
  ⟨prod b.A a.A, inc b.err (mag a.A+a.err) + inc m a.err + n, b.add + inc (m+b.err) a.add⟩

theorem spos : (0:ℝ) < S := by unfold S; positivity
@[simp] theorem val_zero : val 0 = 0 := by simp [val]
@[simp] theorem val_S : val S = 1 := div_self spos.ne'
@[simp] theorem val_add (a b : ℤ) : val (a+b) = val a + val b := by simp [val,add_div]
@[simp] theorem val_sub (a b : ℤ) : val (a-b) = val a - val b := by simp [val,sub_div]
@[simp] theorem val_abs (a : ℤ) : val |a| = |val a| := by simp [val,abs_div,abs_of_pos spos]
@[simp] theorem val_le {a b : ℤ} : val a ≤ val b ↔ a ≤ b := by
  simp [val,div_le_div_iff_of_pos_right spos]
@[simp] theorem val_lt {a b : ℤ} : val a < val b ↔ a < b := by
  simp [val,div_lt_div_iff_of_pos_right spos]
@[simp] theorem val_nonneg {a : ℤ} : 0 ≤ val a ↔ 0 ≤ a := by
  simpa only [val_zero] using val_le (a:=0) (b:=a)
@[simp] theorem val_pos {a : ℤ} : 0 < val a ↔ 0 < a := by
  simpa only [val_zero] using val_lt (a:=0) (b:=a)
@[simp] theorem cast_rat (a : ℤ) : (rat a : ℝ) = val a := by simp [rat,val]
theorem val_lo (q : ℚ) : val (lo q) = down S q := by
  unfold val lo down
  rw [← Rat.floor_cast (α:=ℝ)]
  push_cast
  rfl
theorem val_hi (q : ℚ) : val (hi q) = up S q := by
  unfold val hi up
  rw [← Rat.ceil_cast (α:=ℝ)]
  push_cast
  rfl
theorem total_eq (f : Fin n → ℤ) : total f = ∑ i, f i := by
  unfold total
  rw [← List.sum_toFinset f (List.nodup_finRange n)]
  simp
theorem val_total (f : Fin n → ℤ) : val (total f) = ∑ i, val (f i) := by
  simp [total_eq,val,Finset.sum_div]
theorem big_nonneg (f : Fin n → ℤ) : 0 ≤ big f := by
  unfold big
  induction List.finRange n with
  | nil => exact le_rfl
  | cons i l ih => exact le_max_of_le_right ih
theorem le_big (f : Fin n → ℤ) (i : Fin n) : f i ≤ big f := by
  unfold big
  have mem : i ∈ List.finRange n := by simp
  generalize List.finRange n = l at *
  induction l with
  | nil => simp at mem
  | cons j l ih =>
    rcases List.mem_cons.mp mem with rfl|h
    · exact le_max_left _ _
    · exact le_max_of_le_right (ih h)
theorem big_le {f : Fin n → ℤ} {b : ℤ} (hb : 0 ≤ b) (h : ∀ i, f i ≤ b) : big f ≤ b := by
  unfold big
  induction List.finRange n with
  | nil => exact hb
  | cons i l ih => exact max_le (h i) ih
theorem op_apply (a : M n) (v : R n) (i : Fin n) :
    op a v i = ∑ j : Fin n, val a[i.val][j.val] * v j := by
  change (Matrix.toLin' _ v) i = _
  rw [Matrix.toLin'_apply]
  rfl
@[simp] theorem op_single (a : M n) (i j : Fin n) :
    op a (Pi.single j 1) i = val a[i.val][j.val] := by
  simp [op_apply,Pi.single_apply]
theorem op_bound (a : M n) : ‖op a‖ ≤ val (mag a) := by
  refine row_sum_bound (val_nonneg.mpr (big_nonneg _)) fun i => ?_
  have h := val_le.mpr (le_big (fun k : Fin n => total fun j : Fin n => |a[k.val][j.val]|) i)
  simpa only [mag,op_single,val_total,val_abs] using h
theorem floor_div (x : ℤ) : ⌊(x:ℝ)/S⌋ = x/S := by
  have hs : 0 ≤ S := by exact_mod_cast spos.le
  have hcast : (S.toNat:ℝ) = (S:ℝ) := by exact_mod_cast Int.toNat_of_nonneg hs
  simpa [hcast,Int.toNat_of_nonneg hs] using Int.floor_div_natCast (x:ℝ) S.toNat
theorem val_inc (x y : ℤ) : val (inc x y) = up S (val x*val y) := by
  have he : (S:ℝ) * (val x*val y) = -((↑(-x*y:ℤ) : ℝ)/S) := by
    unfold val
    push_cast
    field_simp [spos.ne']
  unfold up
  rw [he,Int.ceil_neg,floor_div]
  rfl
theorem mul_le_inc (x y : ℤ) : val x*val y ≤ val (inc x y) := by
  rw [val_inc]
  exact le_up spos _
theorem inc_nonneg {x y : ℤ} (hx : 0 ≤ x) (hy : 0 ≤ y) : 0 ≤ inc x y :=
  val_nonneg.mp ((mul_nonneg (val_nonneg.mpr hx) (val_nonneg.mpr hy)).trans (mul_le_inc x y))
theorem op_prod (b a : M n) (i j : Fin n) :
    op (prod b a) (Pi.single j 1) i = down S (op b (op a (Pi.single j 1)) i) := by
  simp only [op_single, prod, tab, Vector.getElem_ofFn]
  rw [op_apply]
  simp only [op_single, down, val, total_eq]
  congr 2
  rw [Finset.mul_sum]
  have he (x y : ℤ) : (S:ℝ)*(x/S*(y/S)) = ((↑(x*y) : ℝ)/S) := by
    push_cast
    field_simp [spos.ne']
  simp_rw [he]
  rw [← Finset.sum_div, ← Int.cast_sum, floor_div]
end AdaBoost.Grid
