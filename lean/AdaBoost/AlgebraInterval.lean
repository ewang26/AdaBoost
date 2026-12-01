import AdaBoost.Interval
import Mathlib.Algebra.Order.Field.Basic

/-!
# Signed rational interval arithmetic

The multiplication enclosure uses all four endpoint products. Reciprocals
are sound on intervals disjoint from zero. These extensions are used when
the polynomial coordinates or their derivatives can change sign.
-/

namespace AdaBoost.Interval

def mul (a b : Interval) : Interval :=
  ⟨min (min (a.lo * b.lo) (a.lo * b.hi)) (min (a.hi * b.lo) (a.hi * b.hi)),
   max (max (a.lo * b.lo) (a.lo * b.hi)) (max (a.hi * b.lo) (a.hi * b.hi))⟩

theorem mul_contains {a b : Interval} {x y : ℝ} (hx : a.Contains x) (hy : b.Contains y) :
    (a.mul b).Contains (x * y) := by
  obtain ⟨hxl, hxu⟩ := hx
  obtain ⟨hyl, hyu⟩ := hy
  simp only [mul, Contains, Rat.cast_min, Rat.cast_max, Rat.cast_mul]
  constructor
  · by_cases h : 0 ≤ y
    · apply le_trans _ (mul_le_mul_of_nonneg_right hxl h)
      by_cases ha : 0 ≤ (a.lo : ℝ)
      · exact (min_le_left _ _).trans ((min_le_left _ _).trans
          (mul_le_mul_of_nonneg_left hyl ha))
      · exact (min_le_left _ _).trans ((min_le_right _ _).trans
          (mul_le_mul_of_nonpos_left hyu (le_of_not_ge ha)))
    · apply le_trans _ (mul_le_mul_of_nonpos_right hxu (le_of_not_ge h))
      by_cases ha : 0 ≤ (a.hi : ℝ)
      · exact (min_le_right _ _).trans ((min_le_left _ _).trans
          (mul_le_mul_of_nonneg_left hyl ha))
      · exact (min_le_right _ _).trans ((min_le_right _ _).trans
          (mul_le_mul_of_nonpos_left hyu (le_of_not_ge ha)))
  · by_cases h : 0 ≤ y
    · apply le_trans (mul_le_mul_of_nonneg_right hxu h)
      by_cases ha : 0 ≤ (a.hi : ℝ)
      · exact (mul_le_mul_of_nonneg_left hyu ha).trans
          ((le_max_right _ _).trans (le_max_right _ _))
      · exact (mul_le_mul_of_nonpos_left hyl (le_of_not_ge ha)).trans
          ((le_max_left _ _).trans (le_max_right _ _))
    · apply le_trans (mul_le_mul_of_nonpos_right hxl (le_of_not_ge h))
      by_cases ha : 0 ≤ (a.lo : ℝ)
      · exact (mul_le_mul_of_nonneg_left hyu ha).trans
          ((le_max_right _ _).trans (le_max_left _ _))
      · exact (mul_le_mul_of_nonpos_left hyl (le_of_not_ge ha)).trans
          ((le_max_left _ _).trans (le_max_left _ _))

def avoidsZero (a : Interval) : Prop := 0 < a.lo ∨ a.hi < 0

instance (a : Interval) : Decidable a.avoidsZero :=
  inferInstanceAs (Decidable (0 < a.lo ∨ a.hi < 0))

theorem ne_zero_of_contains {a : Interval} {x : ℝ} (hx : a.Contains x) (ha : a.avoidsZero) :
    x ≠ 0 := by
  rcases ha with hp | hn
  · exact ((by exact_mod_cast hp : (0 : ℝ) < a.lo).trans_le hx.1).ne'
  · exact (hx.2.trans_lt (by exact_mod_cast hn : (a.hi : ℝ) < 0)).ne

def reciprocal (a : Interval) : Interval := ⟨1 / a.hi, 1 / a.lo⟩

theorem reciprocal_contains {a : Interval} {x : ℝ} (hx : a.Contains x) (ha : a.avoidsZero) :
    a.reciprocal.Contains (1 / x) := by
  rcases ha with hp | hn
  · have hp' : (0 : ℝ) < a.lo := by exact_mod_cast hp
    simp only [reciprocal, Contains, Rat.cast_div, Rat.cast_one]
    exact ⟨one_div_le_one_div_of_le (hp'.trans_le hx.1) hx.2,
      one_div_le_one_div_of_le hp' hx.1⟩
  · have hn' : (a.hi : ℝ) < 0 := by exact_mod_cast hn
    simp only [reciprocal, Contains, Rat.cast_div, Rat.cast_one]
    exact ⟨one_div_le_one_div_of_neg_of_le hn' hx.2,
      one_div_le_one_div_of_neg_of_le (hx.2.trans_lt hn') hx.1⟩

def div (a b : Interval) : Interval := a.mul b.reciprocal

theorem div_contains {a b : Interval} {x y : ℝ} (hx : a.Contains x) (hy : b.Contains y)
    (hb : b.avoidsZero) : (a.div b).Contains (x / y) := by
  simpa only [div, div_eq_mul_inv, one_div, one_mul] using mul_contains hx (reciprocal_contains hy hb)

def pow (a : Interval) (n : ℕ) : Interval :=
  match n with
  | 0 => point 1
  | n + 1 => (a.pow n).mul a

theorem pow_contains {a : Interval} {x : ℝ} (hx : a.Contains x) (n : ℕ) :
    (a.pow n).Contains (x ^ n) := by
  induction n with
  | zero => simpa only [pow, pow_zero, Rat.cast_one] using contains_point (1 : ℚ)
  | succ n ih => simpa only [pow, pow_succ] using mul_contains ih hx

end AdaBoost.Interval
