import AdaBoost.Interval
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# Verified quadratic decompositions for rational expressions

A jet stores a constant term, its directional linear coefficient, and the
coefficient of the exact quadratic remainder. Evaluation is purely algebraic.
The checked interpreter runs the same arithmetic with outward-rounded rational
intervals and rejects every division whose denominator could contain zero.
-/

namespace AdaBoost

namespace Interval

private theorem scaleBetween (c a b y : ℝ) (h : a ≤ y ∧ y ≤ b) :
    min (c * a) (c * b) ≤ c * y ∧ c * y ≤ max (c * a) (c * b) := by
  by_cases hc : 0 ≤ c
  · exact ⟨(min_le_left ..).trans (mul_le_mul_of_nonneg_left h.1 hc),
      (mul_le_mul_of_nonneg_left h.2 hc).trans (le_max_right ..)⟩
  · exact ⟨(min_le_right ..).trans (mul_le_mul_of_nonpos_left h.2 (le_of_not_ge hc)),
      (mul_le_mul_of_nonpos_left h.1 (le_of_not_ge hc)).trans (le_max_left ..)⟩

/-- Interval multiplication with no sign restriction on either operand. -/
def mulSigned (a b : Interval) : Interval :=
  ⟨min (min (a.lo*b.lo) (a.lo*b.hi)) (min (a.hi*b.lo) (a.hi*b.hi)),
   max (max (a.lo*b.lo) (a.lo*b.hi)) (max (a.hi*b.lo) (a.hi*b.hi))⟩

theorem mulSigned_contains {a b : Interval} {x y : ℝ}
    (ha : a.Contains x) (hb : b.Contains y) : (a.mulSigned b).Contains (x*y) := by
  have xa := scaleBetween y (a.lo : ℝ) a.hi x ha
  simp only [mul_comm y] at xa
  have blo := scaleBetween (a.lo : ℝ) b.lo b.hi y hb
  have bhi := scaleBetween (a.hi : ℝ) b.lo b.hi y hb
  simp only [Contains, mulSigned, Rat.cast_mul, Rat.cast_min, Rat.cast_max]
  exact ⟨(le_min ((min_le_left ..).trans blo.1) ((min_le_right ..).trans bhi.1)).trans xa.1,
    xa.2.trans (max_le (blo.2.trans (le_max_left ..)) (bhi.2.trans (le_max_right ..)))⟩

def neg (a : Interval) : Interval := ⟨-a.hi, -a.lo⟩

theorem neg_contains {a : Interval} {x : ℝ} (ha : a.Contains x) : a.neg.Contains (-x) := by
  simpa only [Contains, neg, Rat.cast_neg] using
    And.intro (neg_le_neg ha.2) (neg_le_neg ha.1)

def excludesZero (a : Interval) : Bool := decide (0 < a.lo ∨ a.hi < 0)

theorem ne_zero_of_excludesZero {a : Interval} {x : ℝ}
    (hx : a.Contains x) (ha : a.excludesZero = true) : x ≠ 0 := by
  rcases of_decide_eq_true ha with hlo | hhi
  · exact (lt_of_lt_of_le (by exact_mod_cast hlo : (0 : ℝ) < a.lo) hx.1).ne'
  · exact (lt_of_le_of_lt hx.2 (by exact_mod_cast hhi : (a.hi : ℝ) < 0)).ne

def recip (a : Interval) : Interval := ⟨a.hi⁻¹, a.lo⁻¹⟩

private theorem recip_le_of_mul_pos {a b : ℝ} (h : a ≤ b) (hab : 0 < a*b) :
    b⁻¹ ≤ a⁻¹ := by
  have ha : a ≠ 0 := (mul_ne_zero_iff.mp hab.ne').1
  have hb : b ≠ 0 := (mul_ne_zero_iff.mp hab.ne').2
  calc
    b⁻¹ = a/(a*b) := by field_simp [ha, hb]
    _ ≤ b/(a*b) := div_le_div_of_nonneg_right h hab.le
    _ = a⁻¹ := by field_simp [ha, hb]

theorem recip_contains {a : Interval} {x : ℝ}
    (hx : a.Contains x) (ha : a.excludesZero = true) : a.recip.Contains x⁻¹ := by
  simp only [Contains, recip, Rat.cast_inv]
  rcases of_decide_eq_true ha with hp | hn
  · have hlo : (0 : ℝ) < a.lo := by exact_mod_cast hp
    have h := hlo.trans_le hx.1
    exact ⟨recip_le_of_mul_pos hx.2 (mul_pos h (h.trans_le hx.2)),
      recip_le_of_mul_pos hx.1 (mul_pos hlo h)⟩
  · have hhi : (a.hi : ℝ) < 0 := by exact_mod_cast hn
    have h := hx.2.trans_lt hhi
    exact ⟨recip_le_of_mul_pos hx.2 (mul_pos_of_neg_of_neg h hhi),
      recip_le_of_mul_pos hx.1 (mul_pos_of_neg_of_neg (hx.1.trans_lt h) h)⟩

end Interval

/-- The represented value at distance `x` is `base + x * linear + x^2 * remainder`. -/
structure TaylorJet (α : Type*) where
  base : α
  linear : α
  remainder : α
  deriving Repr

namespace TaylorJet

def constant [Zero α] (a : α) : TaylorJet α := ⟨a, 0, 0⟩

def affine [Zero α] (a b : α) : TaylorJet α := ⟨a, b, 0⟩

def value [Semiring α] (x : α) (a : TaylorJet α) : α :=
  a.base + x*a.linear + x^2*a.remainder

def addWith (add : α → α → α) (a b : TaylorJet α) : TaylorJet α :=
  ⟨add a.base b.base, add a.linear b.linear, add a.remainder b.remainder⟩

def negWith (neg : α → α) (a : TaylorJet α) : TaylorJet α :=
  ⟨neg a.base, neg a.linear, neg a.remainder⟩

def mulWith (add mul : α → α → α) (x : α) (a b : TaylorJet α) : TaylorJet α :=
  ⟨mul a.base b.base,
   add (mul a.base b.linear) (mul a.linear b.base),
   add (add (mul a.base b.remainder) (mul a.linear (add b.linear (mul x b.remainder))))
     (mul a.remainder (add b.base (mul x (add b.linear (mul x b.remainder)))))⟩

def divWith (add sub mul div : α → α → α) (x : α) (a b : TaylorJet α) : TaylorJet α :=
  let q0 := div a.base b.base
  let q1 := div (sub a.linear (mul q0 b.linear)) b.base
  let t := add b.linear (mul x b.remainder)
  ⟨q0, q1, div (sub (sub a.remainder (mul q0 b.remainder)) (mul q1 t))
    (add b.base (mul x t))⟩

@[simp] theorem value_constant (x a : ℝ) : value x (constant a) = a := by
  simp [value, constant]

@[simp] theorem value_affine (x a b : ℝ) : value x (affine a b) = a+x*b := by
  simp [value, affine]

@[simp] theorem value_add (x : ℝ) (a b : TaylorJet ℝ) :
    value x (addWith (· + ·) a b) = value x a + value x b := by
  simp only [value, addWith]; ring

@[simp] theorem value_neg (x : ℝ) (a : TaylorJet ℝ) :
    value x (negWith Neg.neg a) = -value x a := by
  simp only [value, negWith]; ring

@[simp] theorem value_mul (x : ℝ) (a b : TaylorJet ℝ) :
    value x (mulWith (· + ·) (· * ·) x a b) = value x a * value x b := by
  simp only [value, mulWith]; ring

theorem value_div (x : ℝ) (a b : TaylorJet ℝ) (hb : b.base ≠ 0)
    (hv : value x b ≠ 0) :
    value x (divWith (· + ·) (· - ·) (· * ·) (· / ·) x a b) = value x a / value x b := by
  have heq : b.base + x*(b.linear + x*b.remainder) = value x b := by unfold value; ring
  dsimp only [value, divWith]
  rw [heq]
  change a.base / b.base + x * ((a.linear - a.base / b.base * b.linear)/b.base) +
      x^2 * ((a.remainder - a.base/b.base*b.remainder -
        (a.linear-a.base/b.base*b.linear)/b.base*(b.linear+x*b.remainder)) / value x b) =
    value x a / value x b
  field_simp [hb, hv]
  unfold value
  ring

/-- Componentwise enclosure of a real jet by a rational interval jet. -/
def Contains (A : TaylorJet Interval) (a : TaylorJet ℝ) : Prop :=
  A.base.Contains a.base ∧ A.linear.Contains a.linear ∧ A.remainder.Contains a.remainder

def round (a : TaylorJet Interval) : TaylorJet Interval :=
  ⟨a.base.round, a.linear.round, a.remainder.round⟩

theorem round_contains {A : TaylorJet Interval} {a : TaylorJet ℝ} (ha : A.Contains a) :
    A.round.Contains a :=
  ⟨Interval.round_contains ha.1, Interval.round_contains ha.2.1, Interval.round_contains ha.2.2⟩

def addI (a b : TaylorJet Interval) : TaylorJet Interval :=
  (addWith Interval.add a b).round

theorem addI_contains {A B : TaylorJet Interval} {a b : TaylorJet ℝ}
    (ha : A.Contains a) (hb : B.Contains b) : (A.addI B).Contains (addWith (· + ·) a b) :=
  round_contains ⟨Interval.add_contains ha.1 hb.1,
    Interval.add_contains ha.2.1 hb.2.1, Interval.add_contains ha.2.2 hb.2.2⟩

def negI (a : TaylorJet Interval) : TaylorJet Interval := negWith Interval.neg a

theorem negI_contains {A : TaylorJet Interval} {a : TaylorJet ℝ} (ha : A.Contains a) :
    A.negI.Contains (negWith Neg.neg a) :=
  ⟨Interval.neg_contains ha.1, Interval.neg_contains ha.2.1, Interval.neg_contains ha.2.2⟩

def mulI (X : Interval) (a b : TaylorJet Interval) : TaylorJet Interval :=
  (mulWith Interval.add Interval.mulSigned X a b).round

theorem mulI_contains {X : Interval} {x : ℝ} {A B : TaylorJet Interval} {a b : TaylorJet ℝ}
    (hx : X.Contains x) (ha : A.Contains a) (hb : B.Contains b) :
    (mulI X A B).Contains (mulWith (· + ·) (· * ·) x a b) := by
  have ht := Interval.add_contains hb.2.1 (Interval.mulSigned_contains hx hb.2.2)
  exact round_contains ⟨Interval.mulSigned_contains ha.1 hb.1,
    Interval.add_contains (Interval.mulSigned_contains ha.1 hb.2.1) (Interval.mulSigned_contains ha.2.1 hb.1),
    Interval.add_contains
      (Interval.add_contains (Interval.mulSigned_contains ha.1 hb.2.2) (Interval.mulSigned_contains ha.2.1 ht))
      (Interval.mulSigned_contains ha.2.2 (Interval.add_contains hb.1 (Interval.mulSigned_contains hx ht)))⟩

def valueI (X : Interval) (a : TaylorJet Interval) : Interval :=
  a.base.add (X.mulSigned (a.linear.add (X.mulSigned a.remainder)))

theorem valueI_contains {X : Interval} {x : ℝ} {A : TaylorJet Interval} {a : TaylorJet ℝ}
    (hx : X.Contains x) (ha : A.Contains a) : (valueI X A).Contains (value x a) := by
  rw [show value x a = a.base + x * (a.linear + x*a.remainder) by unfold value; ring]
  exact Interval.add_contains ha.1
    (Interval.mulSigned_contains hx (Interval.add_contains ha.2.1 (Interval.mulSigned_contains hx ha.2.2)))

def divReady (X : Interval) (b : TaylorJet Interval) : Bool :=
  b.base.excludesZero && (valueI X b).excludesZero

def divI (X : Interval) (a b : TaylorJet Interval) : Option (TaylorJet Interval) :=
  if divReady X b then
    some ((divWith Interval.add Interval.sub Interval.mulSigned
      (fun u v => u.mulSigned v.recip) X a b).round)
  else none

theorem divI_contains {X : Interval} {x : ℝ} {A B C : TaylorJet Interval} {a b : TaylorJet ℝ}
    (hx : X.Contains x) (ha : A.Contains a) (hb : B.Contains b) (hc : divI X A B = some C) :
    C.Contains (divWith (· + ·) (· - ·) (· * ·) (· / ·) x a b) ∧
      b.base ≠ 0 ∧ value x b ≠ 0 := by
  unfold divI at hc
  split at hc
  next h =>
    obtain ⟨h0, hv⟩ := Bool.and_eq_true_iff.mp h
    have hbase := Interval.recip_contains hb.1 h0
    have hvalue := Interval.recip_contains (valueI_contains hx hb) hv
    have hq0 := Interval.mulSigned_contains ha.1 hbase
    have hq1 := Interval.mulSigned_contains
      (Interval.sub_contains ha.2.1 (Interval.mulSigned_contains hq0 hb.2.1)) hbase
    have ht := Interval.add_contains hb.2.1 (Interval.mulSigned_contains hx hb.2.2)
    have hq2 := Interval.mulSigned_contains
      (Interval.sub_contains
        (Interval.sub_contains ha.2.2 (Interval.mulSigned_contains hq0 hb.2.2))
        (Interval.mulSigned_contains hq1 ht)) hvalue
    cases hc
    refine ⟨round_contains ?_, Interval.ne_zero_of_excludesZero hb.1 h0,
      Interval.ne_zero_of_excludesZero (valueI_contains hx hb) hv⟩
    have heq : value x b = b.base + x*(b.linear + x*b.remainder) := by unfold value; ring
    simpa only [Contains, divWith, valueI, div_eq_mul_inv, heq] using And.intro hq0 (And.intro hq1 hq2)
  next => simp at hc

end TaylorJet

end AdaBoost
