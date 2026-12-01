import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Rat.BigOperators
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Data.Rat.Floor
import Mathlib.Tactic.NormNum

/-!
Exact rational enclosures for real quantities. Rounding is outward to a dyadic grid.
The interval operations used below only divide a nonnegative numerator by a
strictly positive interval. The checker explicitly tests those preconditions.
-/

namespace AdaBoost

structure Interval where
  lo : ℚ
  hi : ℚ
  deriving DecidableEq, Repr

namespace Interval

def Contains (b : Interval) (x : ℝ) : Prop := (b.lo : ℝ) ≤ x ∧ x ≤ (b.hi : ℝ)

def point (x : ℚ) : Interval := ⟨x, x⟩

theorem contains_point (x : ℚ) : (point x).Contains (x : ℝ) := ⟨le_rfl, le_rfl⟩

def add (a b : Interval) : Interval := ⟨a.lo + b.lo, a.hi + b.hi⟩

def sub (a b : Interval) : Interval := ⟨a.lo - b.hi, a.hi - b.lo⟩

theorem add_contains {a b : Interval} {x y : ℝ} (hx : a.Contains x) (hy : b.Contains y) :
    (a.add b).Contains (x + y) := by
  constructor
  · simpa only [add, Rat.cast_add] using add_le_add hx.1 hy.1
  · simpa only [add, Rat.cast_add] using add_le_add hx.2 hy.2

theorem sub_contains {a b : Interval} {x y : ℝ} (hx : a.Contains x) (hy : b.Contains y) :
    (a.sub b).Contains (x - y) := by
  constructor
  · simpa only [sub, Rat.cast_sub] using sub_le_sub hx.1 hy.2
  · simpa only [sub, Rat.cast_sub] using sub_le_sub hx.2 hy.1

def sum {ι : Type*} [Fintype ι] (f : ι → Interval) : Interval :=
  ⟨∑ i, (f i).lo, ∑ i, (f i).hi⟩

theorem sum_contains {ι : Type*} [Fintype ι] {f : ι → Interval} {x : ι → ℝ}
    (hx : ∀ i, (f i).Contains (x i)) : (sum f).Contains (∑ i, x i) := by
  constructor
  · simpa only [sum, Rat.cast_sum] using Finset.sum_le_sum (fun i _ => (hx i).1)
  · simpa only [sum, Rat.cast_sum] using Finset.sum_le_sum (fun i _ => (hx i).2)

def twice (b : Interval) : Interval := ⟨2 * b.lo, 2 * b.hi⟩

theorem twice_contains {b : Interval} {x : ℝ} (hx : b.Contains x) :
    b.twice.Contains (2 * x) := by
  simpa only [twice, Contains, Rat.cast_mul, Rat.cast_ofNat] using
    And.intro (mul_le_mul_of_nonneg_left hx.1 (by norm_num : (0 : ℝ) ≤ 2))
      (mul_le_mul_of_nonneg_left hx.2 (by norm_num : (0 : ℝ) ≤ 2))

def divPos (a b : Interval) : Interval := ⟨a.lo / b.hi, a.hi / b.lo⟩

theorem divPos_contains {a b : Interval} {x y : ℝ} (hx : a.Contains x) (hy : b.Contains y)
    (ha : 0 ≤ a.lo) (hb : 0 < b.lo) : (a.divPos b).Contains (x / y) := by
  have ha' : (0 : ℝ) ≤ (a.lo : ℝ) := by exact_mod_cast ha
  have hb' : (0 : ℝ) < (b.lo : ℝ) := by exact_mod_cast hb
  have hy' := hb'.trans_le hy.1
  have hhi := hy'.trans_le hy.2
  simp only [divPos, Contains, Rat.cast_div]
  exact ⟨(div_le_div_of_nonneg_left ha' hy' hy.2).trans
      (div_le_div_of_nonneg_right hx.1 hy'.le),
    (div_le_div_of_nonneg_right hx.2 hy'.le).trans
      (div_le_div_of_nonneg_left (ha'.trans (hx.1.trans hx.2)) hb' hy.1)⟩

/-- Precision used by the verifier. The certified result does not assume an error estimate
for this precision because every division is enclosed and tested individually. -/
def scale : ℚ := 2 ^ (224 : ℕ)

private theorem scale_pos : 0 < scale := by norm_num [scale]

def round (b : Interval) : Interval :=
  ⟨(⌊b.lo * scale⌋ : ℤ) / scale, (⌈b.hi * scale⌉ : ℤ) / scale⟩

theorem round_contains {b : Interval} {x : ℝ} (hx : b.Contains x) :
    b.round.Contains x := by
  have hlo : (⌊b.lo * scale⌋ : ℤ) / scale ≤ b.lo := by
    exact (div_le_iff₀ scale_pos).2 (Int.floor_le _)
  have hhi : b.hi ≤ (⌈b.hi * scale⌉ : ℤ) / scale := by
    exact (le_div_iff₀ scale_pos).2 (Int.le_ceil _)
  exact ⟨(by exact_mod_cast hlo : (b.round.lo : ℝ) ≤ b.lo).trans hx.1,
    hx.2.trans (by exact_mod_cast hhi : (b.hi : ℝ) ≤ b.round.hi)⟩

end Interval
end AdaBoost
