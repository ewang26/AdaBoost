import AdaBoost.AlgebraIrrational

/-!
# Irreducibility of the A half-step polynomial modulo 5

The finite field certificate tests degrees 1 through 7. Successive
remainders are obtained by taking fifth powers modulo the polynomial.
A Bézout identity for each remainder minus X excludes every irreducible
factor of degree at most half the degree of the polynomial.
-/

namespace AdaBoost.Algebra

open Polynomial

noncomputable section

private instance : Fact (Nat.Prime 5) := ⟨by decide⟩

local notation "F" => ZMod 5

set_option maxHeartbeats 3500000
set_option maxRecDepth 4000

private def modA : F[X] :=
  halfMultiplierA.map (Int.castRingHom F)

private theorem modA_eq : modA = 4*X^14 + 2*X^13 + 4*X^12 + X^11 + X^10 + X^7 + 3*X^6 + 2*X^5 + X^4 + 3*X^3 + X^2 + X + 2 := by
  have : CharP F[X] 5 := inferInstance
  simp [modA, halfMultiplierA]
  ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!

private theorem modA_degree : modA.natDegree = 14 := by
  unfold modA
  rw [Polynomial.natDegree_map_of_leadingCoeff_ne_zero]
  · exact halfMultiplierA_natDegree
  rw [halfMultiplierA_lc]
  decide

private def reducedPower : ℕ → F[X]
  | 0 => X
  | 1 => X^5
  | 2 => 3*X^13 + 3*X^12 + X^11 + 2*X^10 + X^8 + 3*X^7 + X^5 + 4*X^4 + 3*X^3 + X^2 + 4*X + 4
  | 3 => 3*X^13 + 3*X^12 + 3*X^9 + X^8 + 2*X^7 + 4*X^6 + 4*X^5 + X^4 + X^3 + 4*X^2 + X + 4
  | 4 => X^13 + 4*X^12 + 3*X^11 + 2*X^10 + 3*X^9 + X^8 + 4*X^7 + 4*X^6 + 2*X^5 + 3*X^4 + X^3 + X^2 + 2*X
  | 5 => 3*X^12 + 4*X^11 + X^9 + 2*X^8 + 3*X^7 + X^6 + 2*X^5 + 2*X^4 + 3*X + 4
  | 6 => 2*X^13 + 3*X^12 + 4*X^9 + X^8 + 2*X^6 + 4*X^5 + X^3 + 3*X^2 + 4*X
  | 7 => X^13 + X^12 + 4*X^11 + X^10 + X^9 + X^7 + X^6 + 4*X^5 + 4*X^4 + X^3 + X^2 + 3*X + 3
  | _ => 0

private theorem reductionStep (n : ℕ) (hn : n < 7) :
    modA ∣ (reducedPower n)^5 - reducedPower (n+1) := by
  interval_cases n
  · refine ⟨0, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!
  · refine ⟨4*X^11 + 3*X^10 + 2*X^9 + 2*X^5 + 3*X^4 + 4*X^3 + X^2 + 4*X + 3, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!
  · refine ⟨2*X^51 + 4*X^50 + X^49 + 2*X^46 + 2*X^43 + 3*X^42 + X^41 + 3*X^40 + 2*X^39 + X^36 + X^35 + 2*X^34 + X^32 + 4*X^31 + 4*X^30 + X^28 + 4*X^27 + 2*X^26 + 4*X^25 + 4*X^24 + X^23 + 4*X^21 + X^20 + 2*X^19 + X^18 + 4*X^17 + 4*X^16 + 3*X^15 + 2*X^14 + 4*X^13 + X^12 + 3*X^11 + 4*X^10 + 4*X^9 + 3*X^8 + X^7 + 2*X^5 + 3*X^4 + 2*X^2 + 2*X, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!
  · refine ⟨2*X^51 + 4*X^50 + X^49 + 2*X^46 + 2*X^43 + 3*X^42 + 2*X^41 + 3*X^36 + 3*X^35 + X^33 + 2*X^31 + X^30 + 3*X^29 + 2*X^28 + 3*X^27 + 2*X^26 + X^25 + X^24 + 4*X^22 + 4*X^19 + 4*X^18 + 4*X^17 + 2*X^16 + 2*X^15 + 4*X^13 + X^12 + 2*X^11 + 2*X^10 + 2*X^9 + 2*X^7 + 2*X^6 + X^5 + 4*X^3 + 2*X^2 + 3*X + 2, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!
  · refine ⟨4*X^51 + 3*X^50 + 2*X^49 + X^46 + 4*X^45 + X^44 + 4*X^43 + X^42 + X^41 + 2*X^38 + 3*X^37 + X^36 + 2*X^35 + 4*X^34 + 2*X^33 + X^29 + 3*X^28 + 3*X^27 + 3*X^26 + X^25 + 2*X^24 + 2*X^23 + X^22 + 2*X^20 + X^18 + 3*X^17 + 4*X^16 + 4*X^14 + 2*X^13 + X^12 + X^11 + 2*X^10 + 2*X^9 + 2*X^8 + X^6 + 2*X^5 + X^4 + 2*X^3 + 2*X + 3, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!
  · refine ⟨2*X^46 + 4*X^45 + X^44 + X^41 + 3*X^40 + 2*X^39 + 2*X^38 + 3*X^37 + 2*X^36 + 2*X^35 + 3*X^34 + 4*X^33 + X^32 + X^31 + 4*X^30 + 4*X^29 + 2*X^28 + 4*X^27 + 3*X^25 + 2*X^24 + 2*X^23 + 2*X^21 + 4*X^20 + 2*X^17 + 2*X^16 + 4*X^15 + 3*X^14 + X^10 + 3*X^9 + 2*X^7 + 4*X^6 + 2*X^5 + X^4 + X^3 + 4*X^2 + 2*X + 2, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!
  · refine ⟨3*X^51 + X^50 + 4*X^49 + 2*X^46 + 3*X^45 + 2*X^44 + 3*X^43 + 2*X^42 + 3*X^41 + 2*X^40 + 3*X^39 + 4*X^38 + X^37 + X^36 + 2*X^34 + 4*X^32 + 3*X^31 + 3*X^30 + 4*X^29 + 4*X^28 + 3*X^27 + 4*X^26 + X^23 + 3*X^22 + 4*X^21 + 4*X^20 + 4*X^19 + 4*X^18 + 3*X^17 + X^16 + X^14 + 4*X^13 + X^12 + 3*X^11 + 3*X^10 + X^9 + 2*X^8 + 3*X^7 + X^6 + X^4 + 4*X^3 + 3*X + 1, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!


private theorem dvd_sub_fifth_pow {p a b : F[X]} (h : p ∣ a - b) :
    p ∣ a^5 - b^5 := by
  obtain ⟨k, hk⟩ := h
  refine ⟨k * (a^4 + a^3*b + a^2*b^2 + a*b^3 + b^4), ?_⟩
  linear_combination (a^4 + a^3*b + a^2*b^2 + a*b^3 + b^4) * hk

private theorem reducedPower_correct (n : ℕ) (hn : n ≤ 7) :
    modA ∣ (X : F[X]) ^ ((5 : ℕ)^n) - reducedPower n := by
  induction n with
  | zero => simp [reducedPower]
  | succ n ih =>
    have hpow := dvd_sub_fifth_pow (ih (by omega))
    have hstep := reductionStep n (by omega)
    have hE : (X : F[X]) ^ ((5 : ℕ)^(n+1)) - reducedPower (n+1) =
        (((X : F[X]) ^ ((5 : ℕ)^n))^5 - (reducedPower n)^5) +
        ((reducedPower n)^5 - reducedPower (n+1)) := by
      rw [pow_succ (5 : ℕ), pow_mul]
      ring
    rw [hE]
    exact dvd_add hpow hstep

private theorem bezout (n : ℕ) (h₀ : 0 < n) (h₁ : n ≤ 7) :
    IsCoprime modA (reducedPower n - X) := by
  interval_cases n
  · refine ⟨X^4 + 2*X^2 + 3, X^13 + 3*X^12 + 3*X^11 + 4*X^7 + X^6 + 4*X^5 + X^4 + 2*X^3 + X^2 + 2*X + 3, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!
  · refine ⟨4*X^12 + X^11 + 3*X^8 + 2*X^7 + 2*X^5 + 2*X^4 + 2*X^3 + 2*X^2, 3*X^13 + 3*X^12 + X^10 + 3*X^9 + 4*X^8 + X^6 + 2*X^3 + 4*X^2 + 2*X + 4, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!
  · refine ⟨3*X^12 + X^11 + 3*X^9 + 3*X^7 + 4*X^6 + 3*X^4 + X^3 + 3*X^2 + 2*X + 3, X^13 + 4*X^12 + 3*X^11 + 4*X^10 + 4*X^8 + X^7 + 3*X^6 + 4*X^3 + X^2 + 2*X, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!
  · refine ⟨2*X^12 + 3*X^11 + 2*X^9 + 3*X^8 + 3*X^7 + 2*X^6 + 4*X^5 + 4*X^4 + 2*X^2 + 3*X + 3, 2*X^13 + X^12 + X^11 + 2*X^10 + 3*X^8 + 4*X^7 + 2*X^6 + 3*X^5 + 3*X^4 + X^2 + 4*X + 1, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!
  · refine ⟨3*X^11 + 3*X^10 + 3*X^9 + 3*X^7 + 4*X^5 + X^4 + 3*X^3 + X^2 + 2, X^13 + X^12 + 2*X^11 + 4*X^9 + 2*X^7 + 2*X^6 + X^5 + 3*X^3 + 3*X + 3, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!
  · refine ⟨4*X^9 + 4*X^5 + 4*X^4 + 4*X^3 + 3*X^2 + 2*X + 3, 2*X^10 + 3*X^9 + 3*X^7 + 4*X^6 + X^4 + X^3 + 2*X^2 + 2*X + 1, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!
  · refine ⟨2*X^12 + 2*X^11 + 4*X^10 + X^9 + 2*X^8 + 2*X^7 + 3*X^6 + X^5 + 4*X^4 + X^3 + 2*X^2 + 2, 2*X^13 + X^12 + 3*X^11 + 4*X^10 + X^9 + 2*X^8 + X^7 + 4*X^5 + 4*X^4 + 2*X^3 + 4, ?_⟩
    rw [modA_eq]
    simp only [reducedPower]
    have : CharP F[X] 5 := inferInstance
    ring_nf <;> reduce_mod_char! <;> ring_nf <;> reduce_mod_char!


private theorem modA_irreducible : Irreducible modA := by
  have h0 : modA ≠ 0 := by
    intro hz
    have := modA_degree
    simp [hz] at this
  have hu : ¬ IsUnit modA := by
    intro h
    have hdeg := Polynomial.natDegree_eq_zero_of_isUnit h
    rw [modA_degree] at hdeg
    omega
  apply (Polynomial.irreducible_iff_degree_lt modA h0 hu).2
  intro q hdeg hdiv
  by_contra hqu
  have hq0 : q ≠ 0 := ne_zero_of_dvd_ne_zero h0 hdiv
  have hq1 : 0 < q.natDegree := by
    have hn : q.natDegree ≠ 0 := by
      intro h
      apply hqu
      rw [Polynomial.eq_C_of_natDegree_eq_zero h] at hq0 ⊢
      exact Polynomial.isUnit_C.mpr (IsUnit.mk0 _ (by simpa using hq0))
    omega
  have hq2 : q.natDegree ≤ 7 := by
    rw [modA_degree, Polynomial.degree_eq_natDegree hq0] at hdeg
    exact_mod_cast hdeg
  obtain ⟨r, hirr, hrdvd⟩ := Polynomial.exists_irreducible_of_natDegree_pos hq1
  have hr1 : 0 < r.natDegree := hirr.natDegree_pos
  have hr2 : r.natDegree ≤ 7 := (Polynomial.natDegree_le_of_dvd hrdvd hq0).trans hq2
  have hrA : r ∣ modA := dvd_trans hrdvd hdiv
  have hrcard : r ∣ X ^ (Nat.card F) ^ r.natDegree - X :=
    hirr.natDegree_dvd_iff_dvd_X_pow_card_pow_sub_X.mp dvd_rfl
  have hcard : Nat.card F = 5 := by
    rw [Nat.card_eq_fintype_card]
    exact ZMod.card 5
  rw [hcard] at hrcard
  have hrred := dvd_trans hrA (reducedPower_correct r.natDegree hr2)
  have hdiff : r ∣ reducedPower r.natDegree - X := by
    convert dvd_sub hrcard hrred using 1
    ring
  obtain ⟨u, v, huv⟩ := bezout r.natDegree hr1 hr2
  have hunit : r ∣ (1 : F[X]) := by
    rw [← huv]
    exact dvd_add (dvd_mul_of_dvd_right hrA u) (dvd_mul_of_dvd_right hdiff v)
  exact hirr.not_isUnit (isUnit_iff_dvd_one.mpr hunit)

/-- The A multiplier's polynomial is primitive and its reduction modulo 5
retains the leading coefficient and is irreducible. -/
theorem halfMultiplierA_irreducible : Irreducible halfMultiplierA := by
  let reduction := Int.castRingHom F
  apply irreducible_iff.mpr
  constructor
  · intro h
    apply modA_irreducible.not_isUnit
    exact h.map (Polynomial.mapRingHom reduction)
  intro a b hab
  have hprod : reduction (a.leadingCoeff * b.leadingCoeff) ≠ 0 := by
    rw [← Polynomial.leadingCoeff_mul, ← hab, halfMultiplierA_lc]
    decide
  rw [map_mul] at hprod
  have ha := left_ne_zero_of_mul hprod
  have hb := right_ne_zero_of_mul hprod
  have hmod : modA = a.map reduction * b.map reduction := by
    unfold modA
    rw [hab, Polynomial.map_mul]
  rcases modA_irreducible.isUnit_or_isUnit hmod with hua | hub
  · left
    have ha0 : a.natDegree = 0 := by
      rw [← Polynomial.natDegree_map_of_leadingCoeff_ne_zero _ ha]
      exact Polynomial.natDegree_eq_zero_of_isUnit hua
    rw [Polynomial.eq_C_of_natDegree_eq_zero ha0]
    apply Polynomial.isUnit_C.mpr
    apply Polynomial.isPrimitive_iff_isUnit_of_C_dvd.mp halfMultiplierA_primitive
    exact ⟨b, by rw [← Polynomial.eq_C_of_natDegree_eq_zero ha0]; exact hab⟩
  · right
    have hb0 : b.natDegree = 0 := by
      rw [← Polynomial.natDegree_map_of_leadingCoeff_ne_zero _ hb]
      exact Polynomial.natDegree_eq_zero_of_isUnit hub
    rw [Polynomial.eq_C_of_natDegree_eq_zero hb0]
    apply Polynomial.isUnit_C.mpr
    apply Polynomial.isPrimitive_iff_isUnit_of_C_dvd.mp halfMultiplierA_primitive
    exact ⟨a, by rw [← Polynomial.eq_C_of_natDegree_eq_zero hb0, mul_comm]; exact hab⟩

theorem not_integral_of_halfMultiplierA_root {a : ℝ} (ha : halfMultiplierA.aeval a = 0) :
    ¬ IsIntegral ℤ a := by
  rintro ⟨g, hg, hgz⟩
  have eval_cast (p : ℤ[X]) : (p.map (Int.castRingHom ℚ)).aeval a = p.aeval a := by
    simp only [Polynomial.aeval_def, Polynomial.eval₂_map]
    rw [IsScalarTower.algebraMap_eq ℤ ℚ ℝ]
    rfl
  have hirr := (Polynomial.IsPrimitive.Int.irreducible_iff_irreducible_map_cast
    halfMultiplierA_primitive).mp halfMultiplierA_irreducible
  have hdivQ := (hirr.dvd_iff_aeval_eq_zero (b := a) (by rwa [eval_cast])).mp
    (show (g.map (Int.castRingHom ℚ)).aeval a = 0 by rwa [eval_cast])
  obtain ⟨k, hk⟩ := halfMultiplierA_primitive.dvd_of_fraction_map_dvd_fraction_map hdivQ
  have hlead : (1 : ℤ) = 4 * k.leadingCoeff := by
    rw [← hg.leadingCoeff, hk, Polynomial.leadingCoeff_mul, halfMultiplierA_lc]
  omega

/-- The two polynomial identities are enough for the irrationality input
once the concrete branch derivatives have been linked to their multipliers. -/
theorem irrational_log_ratio_of_halfMultiplier_roots {a b : ℝ}
    (ha : 0 < a) (ha₁ : a < 1) (hb : 0 < b) (hb₁ : b < 1)
    (hA : halfMultiplierA.aeval a = 0) (hB : halfMultiplierB.aeval b = 0) :
    Irrational (Real.log a / Real.log b) :=
  irrational_log_ratio_of_integral ha ha₁ hb hb₁
    (not_integral_of_halfMultiplierA_root hA) (integral_of_halfMultiplierB_root hB)

end

end AdaBoost.Algebra
