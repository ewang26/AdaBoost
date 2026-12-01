import Mathlib

/-!
# The exact common cycle

The branch maps are represented by their reduced rational coordinates. A root
of the cycle polynomial gives both coordinate equations by polynomial division.
The existence proof uses a sign-changing rational bracket.
-/

namespace AdaBoost.Algebra

noncomputable section

def cyclePolynomial (p : ℝ) : ℝ :=
  1024 * p^7 - 3072 * p^6 + 3200 * p^5
  - 1152 * p^4 - 144 * p^3 + 176 * p^2
  - 40 * p + 7

def cycleDFromP (p : ℝ) : ℝ :=
  512 * p^6 - 1152 * p^5 + 736 * p^4
  - 24 * p^3 - 88 * p^2 + 19 * p
  - (9 / 2)

def numeratorAP (p d : ℝ) : ℝ :=
  6 * p^4 - 6 * p^3 * d + p^3
  - 30 * p^2 * d^2 + 14 * p^2 * d - 2 * p^2
  - 6 * p * d^3 + 15 * p * d^2 - 4 * p * d
  + 4 * d^4 + 2 * d^3 - 2 * d^2

def denominatorAP (p d : ℝ) : ℝ :=
  8 * p^4 - 8 * p^3 * d + 2 * p^3
  - 48 * p^2 * d^2 + 22 * p^2 * d - 3 * p^2
  - 8 * p * d^3 + 22 * p * d^2 - 6 * p * d
  + 8 * d^4 + 2 * d^3 - 3 * d^2

def numeratorAD (p d : ℝ) : ℝ :=
  2 * p^3 * d - 6 * p^2 * d^2 + p^2 * d
  + 2 * p * d^3 + 2 * d^4 - d^3

def denominatorAD (p d : ℝ) : ℝ :=
  2 * p^3 - 24 * p^2 * d^2 + 10 * p^2 * d
  - p^2 + 6 * p * d^2 - 2 * p * d
  + 8 * d^4 - 2 * d^3 - d^2

def numeratorBP (p d e : ℝ) : ℝ :=
  6 * p^4 - 6 * p^3 * d + p^3
  - 30 * p^2 * d^2 - 48 * p^2 * d * e + 14 * p^2 * d
  - 22 * p^2 * e^2 + 8 * p^2 * e - 2 * p^2
  - 6 * p * d^3 - 36 * p * d^2 * e + 15 * p * d^2
  - 46 * p * d * e^2 + 30 * p * d * e - 4 * p * d
  - 16 * p * e^3 + 15 * p * e^2 - 4 * p * e
  + 4 * d^4 + 16 * d^3 * e + 2 * d^3
  + 20 * d^2 * e^2 + 12 * d^2 * e - 2 * d^2
  + 8 * d * e^3 + 18 * d * e^2 - 4 * d * e
  + 8 * e^3 - 2 * e^2

def denominatorBP (p d e : ℝ) : ℝ :=
  8 * p^4 - 8 * p^3 * d + 2 * p^3
  - 48 * p^2 * d^2 - 72 * p^2 * d * e + 22 * p^2 * d
  - 32 * p^2 * e^2 + 12 * p^2 * e - 3 * p^2
  - 8 * p * d^3 - 56 * p * d^2 * e + 22 * p * d^2
  - 72 * p * d * e^2 + 44 * p * d * e - 6 * p * d
  - 24 * p * e^3 + 22 * p * e^2 - 6 * p * e
  + 8 * d^4 + 32 * d^3 * e + 2 * d^3
  + 40 * d^2 * e^2 + 16 * d^2 * e - 3 * d^2
  + 16 * d * e^3 + 26 * d * e^2 - 6 * d * e
  + 12 * e^3 - 3 * e^2

def numeratorBD (p d e : ℝ) : ℝ :=
  2 * p^3 * d - 6 * p^2 * d^2 - 4 * p^2 * d * e
  + p^2 * d + 2 * p * d^3 - 2 * p * d * e^2
  + 2 * d^4 + 8 * d^3 * e - d^3
  + 10 * d^2 * e^2 - 2 * d^2 * e + 4 * d * e^3
  - d * e^2

def denominatorBD (p d e : ℝ) : ℝ :=
  2 * p^3 - 24 * p^2 * d^2 - 24 * p^2 * d * e
  + 10 * p^2 * d - 8 * p^2 * e^2 + 4 * p^2 * e
  - p^2 - 24 * p * d^2 * e + 6 * p * d^2
  - 32 * p * d * e^2 + 12 * p * d * e - 2 * p * d
  - 8 * p * e^3 + 6 * p * e^2 - 2 * p * e
  + 8 * d^4 + 32 * d^3 * e - 2 * d^3
  + 40 * d^2 * e^2 - d^2 + 16 * d * e^3
  + 6 * d * e^2 - 2 * d * e + 4 * e^3
  - e^2

def numeratorBE (p d e : ℝ) : ℝ :=
  2 * p^3 * e + 2 * p^2 * d * e - p^2 * e
  - 6 * p * d^2 * e - 8 * p * d * e^2 - 2 * p * e^3
  + 2 * d^3 * e + 4 * d^2 * e^2 + d^2 * e
  + 2 * d * e^3 + 2 * d * e^2 + e^3

def denominatorBE (p d e : ℝ) : ℝ :=
  2 * p^3 - 24 * p^2 * d^2 - 24 * p^2 * d * e
  + 10 * p^2 * d - 8 * p^2 * e^2 + 4 * p^2 * e
  - p^2 - 24 * p * d^2 * e + 6 * p * d^2
  - 32 * p * d * e^2 + 12 * p * d * e - 2 * p * d
  - 8 * p * e^3 + 6 * p * e^2 - 2 * p * e
  + 8 * d^4 + 32 * d^3 * e - 2 * d^3
  + 40 * d^2 * e^2 - d^2 + 16 * d * e^3
  + 6 * d * e^2 - 2 * d * e + 4 * e^3
  - e^2

def cycleEqP (p d : ℝ) : ℝ :=
  2 * p^4 - 2 * p^3 * d - 12 * p^2 * d^2
  + 6 * p^2 * d - p^2 - 2 * p * d^3
  + 7 * p * d^2 - 2 * p * d + 2 * d^4
  + d^3 - d^2

def cycleEqD (p d : ℝ) : ℝ :=
  - 8 * p^3 * d + 2 * p^3 + 48 * p^2 * d^3
  - 32 * p^2 * d^2 + 10 * p^2 * d - p^2
  - 16 * p * d^3 + 10 * p * d^2 - 2 * p * d
  - 16 * d^5 + 8 * d^4 + 2 * d^3
  - d^2

def cyclePLower : ℝ := (6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000)
def cyclePUpper : ℝ := (3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000)

theorem cycle_root_exists : ∃ p ∈ Set.Icc cyclePLower cyclePUpper, cyclePolynomial p = 0 := by
  let f : ℝ → ℝ := fun p => -cyclePolynomial p
  have hf : Continuous f := by
    dsimp [f, cyclePolynomial]
    fun_prop
  have hle : cyclePLower ≤ cyclePUpper := by norm_num [cyclePLower, cyclePUpper]
  have hlo : f cyclePLower ≤ 0 := by norm_num [f, cyclePolynomial, cyclePLower]
  have hhi : 0 ≤ f cyclePUpper := by norm_num [f, cyclePolynomial, cyclePUpper]
  obtain ⟨p, hp, he⟩ := (intermediate_value_Icc hle hf.continuousOn)
    (show (0 : ℝ) ∈ Set.Icc (f cyclePLower) (f cyclePUpper) from ⟨hlo, hhi⟩)
  exact ⟨p, hp, by simpa only [f, neg_eq_zero] using he⟩

def cycleP : ℝ := Classical.choose cycle_root_exists

theorem cycleP_mem : cycleP ∈ Set.Icc cyclePLower cyclePUpper :=
  (Classical.choose_spec cycle_root_exists).1

theorem cycleP_root : cyclePolynomial cycleP = 0 :=
  (Classical.choose_spec cycle_root_exists).2

def cycleD : ℝ := cycleDFromP cycleP

private def quotientP (p : ℝ) : ℝ :=
  134217728 * p^17 - 805306368 * p^16 + 2013265920 * p^15
  - 2642411520 * p^14 + 1796734976 * p^13 - 351010816 * p^12
  - 354418688 * p^11 + 272498688 * p^10 - 59566080 * p^9
  - 12027904 * p^8 + 10709504 * p^7 - 3004544 * p^6
  + 240648 * p^5 + 115588 * p^4 - 46402 * p^3
  + 10334 * p^2 - (4653 / 4) * p + (405 / 4)

theorem cycleEqP_of_root (p : ℝ) (h : cyclePolynomial p = 0) :
    cycleEqP p (cycleDFromP p) = 0 := by
  calc
    cycleEqP p (cycleDFromP p) = cyclePolynomial p * quotientP p := by
      unfold cycleEqP cycleDFromP cyclePolynomial quotientP
      ring
    _ = 0 := by rw [h, zero_mul]

private def quotientD (p : ℝ) : ℝ :=
  - 549755813888 * p^23 + 4535485464576 * p^22 - 16458314678272 * p^21
  + 34144990003200 * p^20 - 43626130309120 * p^19 + 33353105408000 * p^18
  - 11317641478144 * p^17 - 4188566192128 * p^16 + 6551024697344 * p^15
  - 2823070679040 * p^14 + 134028460032 * p^13 + 403530448896 * p^12
  - 195247505408 * p^11 + 34616893440 * p^10 + 6073202688 * p^9
  - 5463428608 * p^8 + 1523925760 * p^7 - 173188480 * p^6
  - 30394208 * p^5 + 19060144 * p^4 - 4560420 * p^3
  + 728732 * p^2 - 69750 * p + (9315 / 2)

theorem cycleEqD_of_root (p : ℝ) (h : cyclePolynomial p = 0) :
    cycleEqD p (cycleDFromP p) = 0 := by
  calc
    cycleEqD p (cycleDFromP p) = cyclePolynomial p * quotientD p := by
      unfold cycleEqD cycleDFromP cyclePolynomial quotientD
      ring
    _ = 0 := by rw [h, zero_mul]

theorem cycleD_bounds : (25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) ≤ cycleD ∧ cycleD ≤ (644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) := by
  have hpl : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ) ≤ cycleP := cycleP_mem.1
  have hpu : cycleP ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ) := cycleP_mem.2
  have hppos : 0 ≤ cycleP := le_trans (by positivity) hpl
  have hpl2 : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^2 ≤ cycleP^2 :=
    pow_le_pow_left₀ (by positivity) hpl 2
  have hpu2 : cycleP^2 ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^2 :=
    pow_le_pow_left₀ hppos hpu 2
  have hpl3 : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^3 ≤ cycleP^3 :=
    pow_le_pow_left₀ (by positivity) hpl 3
  have hpu3 : cycleP^3 ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^3 :=
    pow_le_pow_left₀ hppos hpu 3
  have hpl4 : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^4 ≤ cycleP^4 :=
    pow_le_pow_left₀ (by positivity) hpl 4
  have hpu4 : cycleP^4 ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^4 :=
    pow_le_pow_left₀ hppos hpu 4
  have hpl5 : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^5 ≤ cycleP^5 :=
    pow_le_pow_left₀ (by positivity) hpl 5
  have hpu5 : cycleP^5 ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^5 :=
    pow_le_pow_left₀ hppos hpu 5
  have hpl6 : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^6 ≤ cycleP^6 :=
    pow_le_pow_left₀ (by positivity) hpl 6
  have hpu6 : cycleP^6 ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^6 :=
    pow_le_pow_left₀ hppos hpu 6
  unfold cycleD cycleDFromP
  constructor <;> linarith only [hpl, hpu, hpl2, hpu2, hpl3, hpu3, hpl4, hpu4, hpl5, hpu5, hpl6, hpu6]

theorem denominatorAP_bounds : (20505497 / 25000000) ≤ denominatorAP cycleP cycleD ∧ denominatorAP cycleP cycleD ≤ (82021989 / 100000000) := by
  have hpl : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ) ≤ cycleP := cycleP_mem.1
  have hpu : cycleP ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ) := cycleP_mem.2
  have hdl : ((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ) ≤ cycleD := cycleD_bounds.1
  have hdu : cycleD ≤ ((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ) := cycleD_bounds.2
  have hppos : 0 ≤ cycleP := le_trans (by positivity) hpl
  have hdpos : 0 ≤ cycleD := le_trans (by positivity) hdl
  have hdl2 : ((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^2 ≤ cycleD^2 :=
    pow_le_pow_left₀ (by positivity) hdl 2
  have hdu2 : cycleD^2 ≤ ((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^2 :=
    pow_le_pow_left₀ hdpos hdu 2
  have hdl3 : ((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^3 ≤ cycleD^3 :=
    pow_le_pow_left₀ (by positivity) hdl 3
  have hdu3 : cycleD^3 ≤ ((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^3 :=
    pow_le_pow_left₀ hdpos hdu 3
  have hdl4 : ((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^4 ≤ cycleD^4 :=
    pow_le_pow_left₀ (by positivity) hdl 4
  have hdu4 : cycleD^4 ≤ ((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^4 :=
    pow_le_pow_left₀ hdpos hdu 4
  have hpl2 : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^2 ≤ cycleP^2 :=
    pow_le_pow_left₀ (by positivity) hpl 2
  have hpu2 : cycleP^2 ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^2 :=
    pow_le_pow_left₀ hppos hpu 2
  have hpl3 : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^3 ≤ cycleP^3 :=
    pow_le_pow_left₀ (by positivity) hpl 3
  have hpu3 : cycleP^3 ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^3 :=
    pow_le_pow_left₀ hppos hpu 3
  have hpl4 : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^4 ≤ cycleP^4 :=
    pow_le_pow_left₀ (by positivity) hpl 4
  have hpu4 : cycleP^4 ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^4 :=
    pow_le_pow_left₀ hppos hpu 4
  have hml31 : (((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^3) * (((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^1) ≤ cycleP^3 * cycleD := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpl3
    · simpa using hdl
  have hmu31 : cycleP^3 * cycleD ≤ (((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^3) * (((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^1) := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpu3
    · simpa using hdu
  have hml22 : (((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^2) * (((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^2) ≤ cycleP^2 * cycleD^2 := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpl2
    · simpa using hdl2
  have hmu22 : cycleP^2 * cycleD^2 ≤ (((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^2) * (((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^2) := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpu2
    · simpa using hdu2
  have hml21 : (((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^2) * (((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^1) ≤ cycleP^2 * cycleD := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpl2
    · simpa using hdl
  have hmu21 : cycleP^2 * cycleD ≤ (((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^2) * (((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^1) := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpu2
    · simpa using hdu
  have hml13 : (((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^1) * (((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^3) ≤ cycleP * cycleD^3 := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpl
    · simpa using hdl3
  have hmu13 : cycleP * cycleD^3 ≤ (((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^1) * (((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^3) := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpu
    · simpa using hdu3
  have hml12 : (((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^1) * (((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^2) ≤ cycleP * cycleD^2 := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpl
    · simpa using hdl2
  have hmu12 : cycleP * cycleD^2 ≤ (((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^1) * (((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^2) := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpu
    · simpa using hdu2
  have hml11 : (((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^1) * (((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^1) ≤ cycleP * cycleD := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpl
    · simpa using hdl
  have hmu11 : cycleP * cycleD ≤ (((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^1) * (((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^1) := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpu
    · simpa using hdu
  unfold denominatorAP
  constructor <;> linarith only [hdl, hdu, hdl2, hdu2, hdl3, hdu3, hdl4, hdu4, hpl, hpu, hpl2, hpu2, hpl3, hpu3, hpl4, hpu4, hml31, hmu31, hml22, hmu22, hml21, hmu21, hml13, hmu13, hml12, hmu12, hml11, hmu11]

theorem denominatorAD_bounds : (7407121 / 20000000) ≤ denominatorAD cycleP cycleD ∧ denominatorAD cycleP cycleD ≤ (18517803 / 50000000) := by
  have hpl : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ) ≤ cycleP := cycleP_mem.1
  have hpu : cycleP ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ) := cycleP_mem.2
  have hdl : ((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ) ≤ cycleD := cycleD_bounds.1
  have hdu : cycleD ≤ ((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ) := cycleD_bounds.2
  have hppos : 0 ≤ cycleP := le_trans (by positivity) hpl
  have hdpos : 0 ≤ cycleD := le_trans (by positivity) hdl
  have hdl2 : ((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^2 ≤ cycleD^2 :=
    pow_le_pow_left₀ (by positivity) hdl 2
  have hdu2 : cycleD^2 ≤ ((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^2 :=
    pow_le_pow_left₀ hdpos hdu 2
  have hdl3 : ((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^3 ≤ cycleD^3 :=
    pow_le_pow_left₀ (by positivity) hdl 3
  have hdu3 : cycleD^3 ≤ ((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^3 :=
    pow_le_pow_left₀ hdpos hdu 3
  have hdl4 : ((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^4 ≤ cycleD^4 :=
    pow_le_pow_left₀ (by positivity) hdl 4
  have hdu4 : cycleD^4 ≤ ((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^4 :=
    pow_le_pow_left₀ hdpos hdu 4
  have hpl2 : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^2 ≤ cycleP^2 :=
    pow_le_pow_left₀ (by positivity) hpl 2
  have hpu2 : cycleP^2 ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^2 :=
    pow_le_pow_left₀ hppos hpu 2
  have hpl3 : ((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^3 ≤ cycleP^3 :=
    pow_le_pow_left₀ (by positivity) hpl 3
  have hpu3 : cycleP^3 ≤ ((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^3 :=
    pow_le_pow_left₀ hppos hpu 3
  have hml22 : (((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^2) * (((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^2) ≤ cycleP^2 * cycleD^2 := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpl2
    · simpa using hdl2
  have hmu22 : cycleP^2 * cycleD^2 ≤ (((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^2) * (((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^2) := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpu2
    · simpa using hdu2
  have hml21 : (((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^2) * (((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^1) ≤ cycleP^2 * cycleD := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpl2
    · simpa using hdl
  have hmu21 : cycleP^2 * cycleD ≤ (((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^2) * (((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^1) := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpu2
    · simpa using hdu
  have hml12 : (((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^1) * (((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^2) ≤ cycleP * cycleD^2 := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpl
    · simpa using hdl2
  have hmu12 : cycleP * cycleD^2 ≤ (((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^1) * (((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^2) := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpu
    · simpa using hdu2
  have hml11 : (((6371168378188473629192706693352144787050254250786644264461 / 10000000000000000000000000000000000000000000000000000000000) : ℝ)^1) * (((25799538295595666838384523982083808567105190773639 / 100000000000000000000000000000000000000000000000000) : ℝ)^1) ≤ cycleP * cycleD := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpl
    · simpa using hdl
  have hmu11 : cycleP * cycleD ≤ (((3185584189094236814596353346676072393525127125393322132231 / 5000000000000000000000000000000000000000000000000000000000) : ℝ)^1) * (((644988457389891670959613099552095214177629769341 / 2500000000000000000000000000000000000000000000000) : ℝ)^1) := by
    apply mul_le_mul _ _ (by positivity) (by positivity)
    · simpa using hpu
    · simpa using hdu
  unfold denominatorAD
  constructor <;> linarith only [hdl, hdu, hdl2, hdu2, hdl3, hdu3, hdl4, hdu4, hpl, hpu, hpl2, hpu2, hpl3, hpu3, hml22, hmu22, hml21, hmu21, hml12, hmu12, hml11, hmu11]

def branch0A (v : ℝ × ℝ) : ℝ × ℝ :=
  (numeratorAP v.1 v.2 / denominatorAP v.1 v.2,
   numeratorAD v.1 v.2 / denominatorAD v.1 v.2)

def swapA (v : ℝ × ℝ) : ℝ × ℝ := (v.1, 1 / 2 - v.2)

def branch1A (v : ℝ × ℝ) : ℝ × ℝ := swapA (branch0A (swapA v))

def branch0B (v : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (numeratorBP v.1 v.2.1 v.2.2 / denominatorBP v.1 v.2.1 v.2.2,
   numeratorBD v.1 v.2.1 v.2.2 / denominatorBD v.1 v.2.1 v.2.2,
   numeratorBE v.1 v.2.1 v.2.2 / denominatorBE v.1 v.2.1 v.2.2)

def swapB (v : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ := (v.1, 1 / 2 - v.2.1 - v.2.2, v.2.2)

def branch1B (v : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ := swapB (branch0B (swapB v))

@[simp] theorem swapA_swapA (v : ℝ × ℝ) : swapA (swapA v) = v := by
  rcases v with ⟨p, d⟩
  simp only [swapA, Prod.mk.injEq, true_and]
  ring

@[simp] theorem swapB_swapB (v : ℝ × ℝ × ℝ) : swapB (swapB v) = v := by
  rcases v with ⟨p, d, e⟩
  simp only [swapB, Prod.mk.injEq, true_and, and_true]
  ring

theorem branch0A_cycle :
    branch0A (cycleP, cycleD) = (cycleP, 1 / 2 - cycleD) := by
  have hp := cycleEqP_of_root cycleP cycleP_root
  have hd := cycleEqD_of_root cycleP cycleP_root
  change cycleEqP cycleP cycleD = 0 at hp
  change cycleEqD cycleP cycleD = 0 at hd
  have hP : denominatorAP cycleP cycleD ≠ 0 := by
    linarith only [denominatorAP_bounds.1, denominatorAP_bounds.2]
  have hD : denominatorAD cycleP cycleD ≠ 0 := by
    linarith only [denominatorAD_bounds.1, denominatorAD_bounds.2]
  simp only [branch0A, Prod.mk.injEq, div_eq_iff hP, div_eq_iff hD]
  constructor
  · unfold numeratorAP denominatorAP cycleEqP at *
    linear_combination (-2 * (2 * cycleP - 1)) * hp
  · unfold numeratorAD denominatorAD cycleEqD at *
    linear_combination (-1 / 2) * hd

theorem branch1A_cycle :
    branch1A (cycleP, 1 / 2 - cycleD) = (cycleP, cycleD) := by
  change swapA (branch0A (swapA (swapA (cycleP, cycleD)))) = _
  rw [swapA_swapA, branch0A_cycle]
  exact swapA_swapA (cycleP, cycleD)

theorem branch0B_face (p d : ℝ) :
    branch0B (p, d, 0) = ((branch0A (p, d)).1, (branch0A (p, d)).2, 0) := by
  simp [branch0A, branch0B, numeratorAP, denominatorAP, numeratorAD, denominatorAD,
    numeratorBP, denominatorBP, numeratorBD, denominatorBD, numeratorBE, denominatorBE]

theorem branch0B_cycle :
    branch0B (cycleP, cycleD, 0) = (cycleP, 1 / 2 - cycleD, 0) := by
  rw [branch0B_face, branch0A_cycle]

theorem branch1B_cycle :
    branch1B (cycleP, 1 / 2 - cycleD, 0) = (cycleP, cycleD, 0) := by
  have h : swapB (cycleP, cycleD, 0) = (cycleP, 1 / 2 - cycleD, 0) := by
    simp [swapB]
  change swapB (branch0B (swapB (cycleP, 1 / 2 - cycleD, 0))) = _
  rw [← h, swapB_swapB, branch0B_cycle]
  rw [← h, swapB_swapB]

end

end AdaBoost.Algebra
