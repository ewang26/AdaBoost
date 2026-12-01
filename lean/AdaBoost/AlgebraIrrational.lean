import Mathlib

/-!
# The arithmetic obstruction to rational competition frequencies

A positive power of an algebraic integer is integral. Conversely, if a
positive power of a real number is integral over the integers, the number
itself is integral. Thus integrality distinguishes two positive contracting
multipliers that cannot be integer powers of a common base.
-/

namespace AdaBoost.Algebra

open Polynomial

noncomputable section

theorem irrational_log_ratio_of_integral {a b : ℝ}
    (ha : 0 < a) (ha₁ : a < 1) (hb : 0 < b) (hb₁ : b < 1)
    (hna : ¬ IsIntegral ℤ a) (hnb : IsIntegral ℤ b) :
    Irrational (Real.log a / Real.log b) := by
  rw [irrational_iff_ne_rational]
  intro m n hn h
  have hla := Real.log_neg ha ha₁
  have hlb := Real.log_neg hb hb₁
  have hpositive : 0 < Real.log a / Real.log b := div_pos_of_neg_of_neg hla hlb
  have h' : Real.log a / Real.log b = (m.natAbs : ℝ) / (n.natAbs : ℝ) := by
    rw [Nat.cast_natAbs, Nat.cast_natAbs, Int.cast_abs, Int.cast_abs, ← abs_div,
      ← h, abs_of_pos hpositive]
  have hn' : 0 < n.natAbs := Int.natAbs_pos.mpr hn
  have hnR : (n.natAbs : ℝ) ≠ 0 := by exact_mod_cast hn'.ne'
  have heq := (div_eq_div_iff hlb.ne hnR).mp h'
  have hpow : a ^ n.natAbs = b ^ m.natAbs := by
    apply Real.log_injOn_pos (pow_pos ha _) (pow_pos hb _)
    rw [Real.log_pow, Real.log_pow]
    simpa only [mul_comm (n.natAbs : ℝ) _] using heq
  apply hna (IsIntegral.of_pow hn' ?_)
  rw [hpow]
  exact hnb.pow _

/-- The integer polynomial for the A half-step multiplier. -/
def halfMultiplierA : ℤ[X] :=
  4*X^14 - 268*X^13 - 5676*X^12 - 76559*X^11 + 61076*X^10 +
  5403070*X^9 + 3714640*X^8 - 44707134*X^7 + 159688998*X^6 -
  80404208*X^5 + 1806746*X^4 + 2355093*X^3 + 127106*X^2 + 1846*X + 2

/-- The monic integer polynomial for the B half-step multiplier. -/
def halfMultiplierB : ℤ[X] :=
  X^7 - 9*X^6 + 23*X^5 - 3*X^4 - 45*X^3 + 13*X^2 + 5*X - 1

theorem halfMultiplierA_natDegree : halfMultiplierA.natDegree = 14 := by
  apply Polynomial.natDegree_eq_of_le_of_coeff_ne_zero
  · unfold halfMultiplierA
    compute_degree
  · norm_num [halfMultiplierA, Polynomial.coeff_add, Polynomial.coeff_sub,
      Polynomial.coeff_X, Polynomial.coeff_C_mul, Polynomial.coeff_X_pow]

theorem halfMultiplierA_lc : halfMultiplierA.leadingCoeff = 4 := by
  rw [Polynomial.leadingCoeff, halfMultiplierA_natDegree]
  norm_num [halfMultiplierA, Polynomial.coeff_add, Polynomial.coeff_sub,
    Polynomial.coeff_X, Polynomial.coeff_C_mul, Polynomial.coeff_X_pow]

theorem halfMultiplierB_natDegree : halfMultiplierB.natDegree = 7 := by
  apply Polynomial.natDegree_eq_of_le_of_coeff_ne_zero
  · unfold halfMultiplierB
    compute_degree
  · norm_num [halfMultiplierB, Polynomial.coeff_add, Polynomial.coeff_sub,
      Polynomial.coeff_X, Polynomial.coeff_C_mul, Polynomial.coeff_X_pow, Polynomial.coeff_one]

theorem halfMultiplierB_monic : halfMultiplierB.Monic := by
  rw [Polynomial.Monic, Polynomial.leadingCoeff, halfMultiplierB_natDegree]
  norm_num [halfMultiplierB, Polynomial.coeff_add, Polynomial.coeff_sub,
    Polynomial.coeff_X, Polynomial.coeff_C_mul, Polynomial.coeff_X_pow, Polynomial.coeff_one]

theorem halfMultiplierA_primitive : halfMultiplierA.IsPrimitive := by
  rw [Polynomial.isPrimitive_iff_isUnit_of_C_dvd]
  intro r hr
  have h4 : r ∣ (4 : ℤ) := by
    rw [← halfMultiplierA_lc, Polynomial.leadingCoeff, halfMultiplierA_natDegree]
    exact ((Polynomial.C_dvd_iff_dvd_coeff r _).mp hr) _
  have hodd : r ∣ (-76559 : ℤ) := by
    have hcoeff : halfMultiplierA.coeff 11 = -76559 := by
      norm_num [halfMultiplierA, Polynomial.coeff_add, Polynomial.coeff_sub,
        Polynomial.coeff_X, Polynomial.coeff_C_mul, Polynomial.coeff_X_pow]
    rw [← hcoeff]
    exact ((Polynomial.C_dvd_iff_dvd_coeff r _).mp hr) _
  apply isUnit_iff_dvd_one.mpr
  have h₁ := dvd_add (dvd_mul_of_dvd_right h4 (19140 : ℤ)) hodd
  norm_num at h₁
  exact h₁

theorem integral_of_halfMultiplierB_root {b : ℝ} (hb : halfMultiplierB.aeval b = 0) :
    IsIntegral ℤ b := ⟨halfMultiplierB, halfMultiplierB_monic, hb⟩

end

end AdaBoost.Algebra
