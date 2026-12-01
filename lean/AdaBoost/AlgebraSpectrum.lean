import AdaBoost.ConeMaps
import AdaBoost.AlgebraInterval
import Mathlib

/-!
# Dominant directions at the common fixed point

The coefficients are those of the checked rational maps, in normalized
coordinates. The eigenvectors are constructed by solving their linear
equations, with nonzero divisors justified by rational interval certificates.
-/

namespace AdaBoost.Algebra

noncomputable section

set_option maxRecDepth 4000
set_option maxHeartbeats 3000000

def baseA : Fin 2 → ℝ := ![cycleP, cycleD]
def baseB : Fin 3 → ℝ := ![cycleP, cycleD, 0]

private def basePBox : Interval :=
  ⟨637116837818847362919270669335 / 10^30, 637116837818847362919270669336 / 10^30⟩

private def baseDBox : Interval :=
  ⟨257995382955956668383845239820 / 10^30, 257995382955956668383845239821 / 10^30⟩

private theorem baseP_contains : basePBox.Contains cycleP := by
  have h := cycleP_mem
  change cyclePLower ≤ cycleP ∧ cycleP ≤ cyclePUpper at h
  constructor <;> norm_num [basePBox, cyclePLower, cyclePUpper] at * <;> linarith only [h.1,h.2]

private theorem baseD_contains : baseDBox.Contains cycleD := by
  obtain ⟨hlo, hhi⟩ := cycleD_bounds
  constructor <;> norm_num [baseDBox] <;> linarith only [hlo,hhi]

private def baseABox : Fin 2 → Interval := ![basePBox,baseDBox]
private def baseBBox : Fin 3 → Interval := ![basePBox,baseDBox,Interval.point 0]

private theorem baseA_contains (i : Fin 2) : (baseABox i).Contains (baseA i) := by
  fin_cases i
  · exact baseP_contains
  · exact baseD_contains

private theorem baseB_contains (i : Fin 3) : (baseBBox i).Contains (baseB i) := by
  fin_cases i
  · exact baseP_contains
  · exact baseD_contains
  · change (Interval.point 0).Contains (0 : ℝ)
    simpa only [Rat.cast_zero] using Interval.contains_point 0

def basisA (i : Fin 2) : Fin 2 → ℚ :=
  (![![1,0], ![0,1]] : Fin 2 → Fin 2 → ℚ) i

-- The third normalized basis vector is (0,-1/2,1) in the physical chart.
def basisB (i : Fin 3) : Fin 3 → ℚ :=
  (![![1,0,0], ![0,1,0], ![0,-1/2,1]] : Fin 3 → Fin 3 → ℚ) i

def rowA : Fin 2 → ConeExpr (Fin 2) := ![exprAP, -exprAD]
def rowB : Fin 3 → ConeExpr (Fin 3) := ![exprBP, -exprBD - exprBE / 2, exprBE]

def coeffA (i j : Fin 2) : ℝ :=
  ConeExpr.linearPart baseA (rowA i) (fun k => basisA j k)

def coeffB (i j : Fin 3) : ℝ :=
  ConeExpr.linearPart baseB (rowB i) (fun k => basisB j k)

private def linearJet {n : ℕ} (P : Fin n → Interval) (v : Fin n → ℚ) (e : ConeExpr (Fin n)) :
    Option (TaylorJet Interval) :=
  ConeExpr.check (Interval.point 0)
    (fun i => ⟨P i, Interval.point (v i), Interval.point 0⟩) e

private def linearBox {n : ℕ} (P : Fin n → Interval) (v : Fin n → ℚ) (e : ConeExpr (Fin n)) :
    Interval :=
  ((linearJet P v e).getD ⟨Interval.point 0,Interval.point 0,Interval.point 0⟩).linear

private theorem linearBox_contains {n : ℕ} (P : Fin n → Interval) (p : Fin n → ℝ)
    (hp : ∀ i, (P i).Contains (p i)) (v : Fin n → ℚ) (e : ConeExpr (Fin n))
    (hsafe : (linearJet P v e).isSome = true) :
    (linearBox P v e).Contains (ConeExpr.linearPart p e (fun i => v i)) := by
  cases hJ : linearJet P v e with
  | none => simp [hJ] at hsafe
  | some J =>
    let u : Fin n → TaylorJet ℝ := fun i => TaylorJet.affine (p i) (v i)
    have hbox (i : Fin n) :
        (⟨P i, Interval.point (v i), Interval.point 0⟩ : TaylorJet Interval).Contains (u i) :=
      ⟨hp i, Interval.contains_point (v i), by simpa only [u, TaylorJet.affine, Rat.cast_zero] using Interval.contains_point 0⟩
    have hzero : (Interval.point 0).Contains (0 : ℝ) := by
      simpa only [Rat.cast_zero] using Interval.contains_point 0
    have hgood := (ConeExpr.check_sound hzero hbox e hJ).1.2.1
    have hl := (ConeExpr.jet_affine_base_linear 0 p (fun i => (v i : ℝ)) e).2
    simpa only [linearBox, hJ, Option.getD_some, u, hl] using hgood

private theorem widen {a b : Interval} {x : ℝ} (h : a.Contains x)
    (hl : b.lo ≤ a.lo) (hu : a.hi ≤ b.hi) : b.Contains x :=
  ⟨(by exact_mod_cast hl : (b.lo : ℝ) ≤ a.lo).trans h.1,
    h.2.trans (by exact_mod_cast hu : (a.hi : ℝ) ≤ b.hi)⟩

private def coeffABox : Fin 2 → Fin 2 → Interval :=
  ![![⟨306811637696118/10^15, 306811637696120/10^15⟩, ⟨1006141376689/10^15, 1006141376691/10^15⟩],
    ![⟨197718090918253/10^15, 197718090918255/10^15⟩, ⟨-33259615800510/10^15, -33259615800508/10^15⟩]]

private def coeffBBox : Fin 3 → Fin 3 → Interval :=
  ![![⟨306811637696118/10^15, 306811637696120/10^15⟩, ⟨1006141376689/10^15, 1006141376691/10^15⟩, ⟨142093510787900/10^15, 142093510787902/10^15⟩],
    ![⟨197718090918253/10^15, 197718090918255/10^15⟩, ⟨-33259615800510/10^15, -33259615800508/10^15⟩, ⟨142174008566153/10^15, 142174008566155/10^15⟩],
    ![⟨-1/10^15, 1/10^15⟩, ⟨-1/10^15, 1/10^15⟩, ⟨451532648724609/10^15, 451532648724611/10^15⟩]]

private theorem coeffA_contains (i j : Fin 2) : (coeffABox i j).Contains (coeffA i j) := by
  apply widen (linearBox_contains baseABox baseA baseA_contains (basisA j) (rowA i) ?_)
  all_goals fin_cases i <;> fin_cases j <;> decide +kernel

private theorem coeffB_contains (i j : Fin 3) : (coeffBBox i j).Contains (coeffB i j) := by
  apply widen (linearBox_contains baseBBox baseB baseB_contains (basisB j) (rowB i) ?_)
  all_goals fin_cases i <;> fin_cases j <;> decide +kernel

private def discriminant : ℝ := (coeffA 0 0 - coeffA 1 1)^2 + 4 * coeffA 0 1 * coeffA 1 0

private def discriminantBox : Interval :=
  ((coeffABox 0 0).sub (coeffABox 1 1)).pow 2 |>.add
    (((Interval.point 4).mul (coeffABox 0 1)).mul (coeffABox 1 0))

private theorem discriminant_contains : discriminantBox.Contains discriminant :=
  Interval.add_contains
    (Interval.pow_contains (Interval.sub_contains (coeffA_contains 0 0) (coeffA_contains 1 1)) 2)
    (Interval.mul_contains (Interval.mul_contains (by norm_num [Interval.point, Interval.Contains])
      (coeffA_contains 0 1)) (coeffA_contains 1 0))

private def sqrtBox : Interval := ⟨34123919303550/10^14, 34123919303556/10^14⟩

private theorem sqrtDisc_contains : sqrtBox.Contains (Real.sqrt discriminant) := by
  have ha : 0 ≤ (sqrtBox.lo : ℝ) := by norm_num [sqrtBox]
  have hb : 0 ≤ (sqrtBox.hi : ℝ) := by norm_num [sqrtBox]
  have hlo : (sqrtBox.lo : ℝ)^2 ≤ discriminant :=
    ((by exact_mod_cast (show sqrtBox.lo ^ 2 ≤ discriminantBox.lo by decide +kernel)) :
      (sqrtBox.lo : ℝ)^2 ≤ discriminantBox.lo).trans discriminant_contains.1
  have hhi : discriminant ≤ (sqrtBox.hi : ℝ)^2 :=
    discriminant_contains.2.trans ((by exact_mod_cast
      (show discriminantBox.hi ≤ sqrtBox.hi ^ 2 by decide +kernel)) :
      (discriminantBox.hi : ℝ) ≤ (sqrtBox.hi : ℝ)^2)
  exact ⟨(Real.le_sqrt ha ((sq_nonneg _).trans hlo)).2 hlo,
    (Real.sqrt_le_left hb).2 hhi⟩

/-- The positive root of the A characteristic equation. -/
def multiplierA : ℝ := (coeffA 0 0 + coeffA 1 1 + Real.sqrt discriminant) / 2

/-- The transverse multiplier in gadget B. -/
def multiplierB : ℝ := coeffB 2 2

/-- A slope in the normalized two-dimensional chart. -/
def slopeA : ℝ := (multiplierA - coeffA 0 0) / coeffA 0 1

private def determinantB : ℝ :=
  coeffB 0 1 * coeffB 1 2 - coeffB 0 2 * (coeffB 1 1 - multiplierB)

/-- The normalized q slope of the B eigenvector. -/
def slopeB : ℝ :=
  ((multiplierB - coeffB 0 0) * coeffB 1 2 + coeffB 0 2 * coeffB 1 0) / determinantB

/-- The e slope of the same eigenvector. -/
def slopeBE : ℝ :=
  (-(coeffB 0 1 * coeffB 1 0) - (coeffB 1 1 - multiplierB) * (multiplierB - coeffB 0 0)) /
    determinantB

private def multiplierABox : Interval :=
  (((coeffABox 0 0).add (coeffABox 1 1)).add sqrtBox).div (Interval.point 2)

private theorem multiplierA_contains : multiplierABox.Contains multiplierA :=
  Interval.div_contains (Interval.add_contains
    (Interval.add_contains (coeffA_contains 0 0) (coeffA_contains 1 1)) sqrtDisc_contains)
    (by norm_num [Interval.point, Interval.Contains]) (by decide +kernel)

private def slopeABox : Interval :=
  (multiplierABox.sub (coeffABox 0 0)).div (coeffABox 0 1)

private theorem slopeA_contains : slopeABox.Contains slopeA :=
  Interval.div_contains (Interval.sub_contains multiplierA_contains (coeffA_contains 0 0))
    (coeffA_contains 0 1) (by decide +kernel)

private def determinantBBox : Interval :=
  ((coeffBBox 0 1).mul (coeffBBox 1 2)).sub
    ((coeffBBox 0 2).mul ((coeffBBox 1 1).sub (coeffBBox 2 2)))

private theorem determinantB_contains : determinantBBox.Contains determinantB :=
  Interval.sub_contains (Interval.mul_contains (coeffB_contains 0 1) (coeffB_contains 1 2))
    (Interval.mul_contains (coeffB_contains 0 2)
      (Interval.sub_contains (coeffB_contains 1 1) (coeffB_contains 2 2)))

private def slopeBBox : Interval :=
  (((coeffBBox 2 2).sub (coeffBBox 0 0)).mul (coeffBBox 1 2) |>.add
    ((coeffBBox 0 2).mul (coeffBBox 1 0))).div determinantBBox

private theorem slopeB_contains : slopeBBox.Contains slopeB :=
  Interval.div_contains (Interval.add_contains
    (Interval.mul_contains (Interval.sub_contains (coeffB_contains 2 2) (coeffB_contains 0 0))
      (coeffB_contains 1 2))
    (Interval.mul_contains (coeffB_contains 0 2) (coeffB_contains 1 0)))
    determinantB_contains (by decide +kernel)

private def slopeBEBox : Interval :=
  (((coeffBBox 0 1).mul (coeffBBox 1 0)).neg.sub
    (((coeffBBox 1 1).sub (coeffBBox 2 2)).mul ((coeffBBox 2 2).sub (coeffBBox 0 0)))).div
    determinantBBox

private theorem slopeBE_contains : slopeBEBox.Contains slopeBE :=
  Interval.div_contains (Interval.sub_contains
    (Interval.neg_contains (Interval.mul_contains (coeffB_contains 0 1) (coeffB_contains 1 0)))
    (Interval.mul_contains (Interval.sub_contains (coeffB_contains 1 1) (coeffB_contains 2 2))
      (Interval.sub_contains (coeffB_contains 2 2) (coeffB_contains 0 0))))
    determinantB_contains (by decide +kernel)

theorem multiplierA_bounds :
    (30739560746553 / 10^14 : ℝ) ≤ multiplierA ∧ multiplierA ≤ 30739560746561 / 10^14 := by
  have h : (⟨30739560746553 / 10^14, 30739560746561 / 10^14⟩ : Interval).Contains multiplierA :=
    widen multiplierA_contains (by decide +kernel) (by decide +kernel)
  simpa [Interval.Contains] using h

theorem multiplierB_bounds :
    (451532648724609 / 10^15 : ℝ) ≤ multiplierB ∧ multiplierB ≤ 451532648724612 / 10^15 := by
  have h : (⟨451532648724609 / 10^15, 451532648724612 / 10^15⟩ : Interval).Contains multiplierB :=
    widen (coeffB_contains 2 2) (by decide +kernel) (by decide +kernel)
  simpa [Interval.Contains] using h

theorem slopeA_bounds :
    (580405272518281104 / 10^18 : ℝ) ≤ slopeA ∧ slopeA ≤ 580405291461442916 / 10^18 := by
  have h : (⟨580405272518281104 / 10^18, 580405291461442916 / 10^18⟩ : Interval).Contains slopeA :=
    widen slopeA_contains (by decide +kernel) (by decide +kernel)
  simpa [Interval.Contains] using h

theorem slopeB_bounds :
    (705067523141833 / 10^15 : ℝ) ≤ slopeB ∧ slopeB ≤ 705067554266809 / 10^15 := by
  have h : (⟨705067523141833 / 10^15, 705067554266809 / 10^15⟩ : Interval).Contains slopeB :=
    widen slopeB_contains (by decide +kernel) (by decide +kernel)
  simpa [Interval.Contains] using h

theorem slopeBE_bounds :
    (101349886578531906 / 10^17 : ℝ) ≤ slopeBE ∧ slopeBE ≤ 101349888527878103 / 10^17 := by
  have h : (⟨101349886578531906 / 10^17, 101349888527878103 / 10^17⟩ : Interval).Contains slopeBE :=
    widen slopeBE_contains (by decide +kernel) (by decide +kernel)
  simpa [Interval.Contains] using h

private theorem coeffA01_ne : coeffA 0 1 ≠ 0 :=
  Interval.ne_zero_of_contains (coeffA_contains 0 1) (by decide +kernel)

private theorem determinantB_ne : determinantB ≠ 0 :=
  Interval.ne_zero_of_contains determinantB_contains (by decide +kernel)

/-- The A multiplier satisfies the exact characteristic equation of the
normalized half-step. -/
theorem multiplierA_characteristic :
    (coeffA 0 0 - multiplierA)*(coeffA 1 1 - multiplierA) -
      coeffA 0 1 * coeffA 1 0 = 0 := by
  have hn : 0 ≤ discriminant :=
    ((by exact_mod_cast (show 0 ≤ discriminantBox.lo by decide +kernel)) :
      (0 : ℝ) ≤ discriminantBox.lo).trans discriminant_contains.1
  have h := Real.sq_sqrt hn
  unfold multiplierA
  unfold discriminant at h ⊢
  nlinarith only [h]

private theorem A_first :
    coeffA 0 0 + slopeA * coeffA 0 1 = multiplierA := by
  unfold slopeA
  rw [div_mul_cancel₀ _ coeffA01_ne]
  ring

private theorem A_second :
    coeffA 1 0 + slopeA * coeffA 1 1 = multiplierA * slopeA := by
  unfold slopeA
  field_simp [coeffA01_ne]
  linear_combination -multiplierA_characteristic

private theorem B_first :
    coeffB 0 0 + slopeB * coeffB 0 1 + slopeBE * coeffB 0 2 = multiplierB := by
  unfold slopeB slopeBE
  field_simp [determinantB_ne]
  unfold determinantB
  ring

private theorem B_second :
    coeffB 1 0 + slopeB * coeffB 1 1 + slopeBE * coeffB 1 2 = multiplierB * slopeB := by
  unfold slopeB slopeBE
  field_simp [determinantB_ne]
  unfold determinantB
  ring

private theorem A_apply (i : Fin 2) (t : ℝ) :
    ConeExpr.linearPart baseA (rowA i) ![1,t] = coeffA i 0 + t*coeffA i 1 := by
  have h : (![1,t] : Fin 2 → ℝ) =
      (fun k => (basisA 0 k : ℝ)) + t • (fun k => (basisA 1 k : ℝ)) := by
    funext j
    fin_cases j <;> norm_num [basisA, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  rw [h, map_add, map_smul]
  simp only [coeffA, smul_eq_mul]

private theorem B_apply (i : Fin 3) (t z : ℝ) :
    ConeExpr.linearPart baseB (rowB i) ![1,t-z/2,z] =
      coeffB i 0 + t*coeffB i 1 + z*coeffB i 2 := by
  have h : (![1,t-z/2,z] : Fin 3 → ℝ) =
      (fun k => (basisB 0 k : ℝ)) + t • (fun k => (basisB 1 k : ℝ)) +
        z • (fun k => (basisB 2 k : ℝ)) := by
    funext j
    fin_cases j <;> norm_num [basisB, Pi.add_apply, Pi.smul_apply, smul_eq_mul] <;> ring
  rw [h, map_add, map_add, map_smul, map_smul]
  simp only [coeffB, smul_eq_mul]

theorem lp_lit {ι : Type*} (p v : ι → ℝ) (q : ℚ) :
    ConeExpr.linearPart p (.lit q) v = 0 := rfl

theorem lp_var {ι : Type*} (p v : ι → ℝ) (i : ι) :
    ConeExpr.linearPart p (.var i) v = v i := rfl

theorem lp_add {ι : Type*} (p v : ι → ℝ) (a b : ConeExpr ι) :
    ConeExpr.linearPart p (a+b) v = ConeExpr.linearPart p a v + ConeExpr.linearPart p b v := rfl

theorem lp_neg {ι : Type*} (p v : ι → ℝ) (a : ConeExpr ι) :
    ConeExpr.linearPart p (-a) v = -ConeExpr.linearPart p a v := rfl

theorem lp_sub {ι : Type*} (p v : ι → ℝ) (a b : ConeExpr ι) :
    ConeExpr.linearPart p (a-b) v = ConeExpr.linearPart p a v - ConeExpr.linearPart p b v := by
  change ConeExpr.linearPart p (a + (-b)) v = _
  rw [lp_add, lp_neg, sub_eq_add_neg]

theorem lp_mul {ι : Type*} (p v : ι → ℝ) (a b : ConeExpr ι) :
    ConeExpr.linearPart p (a*b) v =
      ConeExpr.eval p a * ConeExpr.linearPart p b v +
        ConeExpr.eval p b * ConeExpr.linearPart p a v := rfl

theorem lp_div {ι : Type*} (p v : ι → ℝ) (a b : ConeExpr ι) :
    ConeExpr.linearPart p (a/b) v =
      (ConeExpr.eval p b)⁻¹ *
        (ConeExpr.linearPart p a v - (ConeExpr.eval p a / ConeExpr.eval p b) *
          ConeExpr.linearPart p b v) := rfl

private theorem lp_pow_zero {ι : Type*} (p v : ι → ℝ) (a : ConeExpr ι) :
    ConeExpr.linearPart p (a^(0 : ℕ)) v = 0 := rfl

private theorem lp_pow_succ {ι : Type*} (p v : ι → ℝ) (a : ConeExpr ι) (k : ℕ) :
    ConeExpr.linearPart p (a^(k+1)) v =
      ConeExpr.eval p a ^ k * ConeExpr.linearPart p a v +
        ConeExpr.eval p a * ConeExpr.linearPart p (a^k) v := by
  change ConeExpr.linearPart p ((a^k)*a) v = _
  rw [lp_mul, ConeExpr.eval_pow]

theorem lp_power {ι : Type*} (p v : ι → ℝ) (a : ConeExpr ι) (k : ℕ) :
    ConeExpr.linearPart p (a^k) v = k * ConeExpr.eval p a ^ (k-1) * ConeExpr.linearPart p a v := by
  induction k with
  | zero => simp [lp_pow_zero]
  | succ k ih =>
    rw [lp_pow_succ, ih]
    cases k with
    | zero => norm_num
    | succ k =>
      simp only [Nat.cast_succ, Nat.add_one_sub_one, pow_succ]
      ring

private theorem coeffB20_zero : coeffB 2 0 = 0 := by
  simp [coeffB, rowB, baseB, basisB, exprBE, numeratorExprBE, denominatorExprBE,
    lp_lit, lp_var, lp_add, lp_sub, lp_mul, lp_div, lp_power]

private theorem coeffB21_zero : coeffB 2 1 = 0 := by
  simp [coeffB, rowB, baseB, basisB, exprBE, numeratorExprBE, denominatorExprBE,
    lp_lit, lp_var, lp_add, lp_sub, lp_mul, lp_div, lp_power]

theorem rowA1_apply (v : Fin 2 → ℝ) :
    ConeExpr.linearPart baseA (rowA 1) v = -ConeExpr.linearPart baseA exprAD v := rfl

private theorem rowB1_apply (v : Fin 3 → ℝ) :
    ConeExpr.linearPart baseB (rowB 1) v =
      -ConeExpr.linearPart baseB exprBD v - ConeExpr.linearPart baseB exprBE v / 2 := by
  change (-(ConeExpr.linearPart baseB exprBD) +
      -((2 : ℝ)⁻¹ • (ConeExpr.linearPart baseB exprBE -
        (ConeExpr.eval baseB exprBE / 2) • 0))) v = _
  simp [smul_eq_mul, div_eq_mul_inv, sub_eq_add_neg, mul_comm]

/-- The phase-zero physical A direction and its reflected image. -/
theorem eigen_eq_A :
    ConeExpr.linearPart baseA exprAP ![1,slopeA] = multiplierA ∧
    ConeExpr.linearPart baseA exprAD ![1,slopeA] = -multiplierA * slopeA := by
  have h0 := (A_apply 0 slopeA).trans A_first
  have h1 := (A_apply 1 slopeA).trans A_second
  rw [rowA1_apply] at h1
  exact ⟨h0, by linarith only [h1]⟩

/-- The phase-zero physical B direction and its reflected image. -/
theorem eigen_eq_B :
    let v : Fin 3 → ℝ := ![1,slopeB-slopeBE/2,slopeBE]
    ConeExpr.linearPart baseB exprBP v = multiplierB ∧
    ConeExpr.linearPart baseB exprBD v = -multiplierB * (slopeB+slopeBE/2) ∧
    ConeExpr.linearPart baseB exprBE v = multiplierB * slopeBE := by
  let v : Fin 3 → ℝ := ![1,slopeB-slopeBE/2,slopeBE]
  have h0 := (B_apply 0 slopeB slopeBE).trans B_first
  have h1 := (B_apply 1 slopeB slopeBE).trans B_second
  have h2 : ConeExpr.linearPart baseB exprBE v = multiplierB * slopeBE := by
    change ConeExpr.linearPart baseB (rowB 2) ![1,slopeB-slopeBE/2,slopeBE] = _
    rw [B_apply, coeffB20_zero, coeffB21_zero]
    simp [multiplierB, mul_comm]
  rw [rowB1_apply] at h1
  refine ⟨h0, ?_, h2⟩
  change ConeExpr.linearPart baseB exprBD v = _
  have h1' : -ConeExpr.linearPart baseB exprBD v - ConeExpr.linearPart baseB exprBE v / 2 =
      multiplierB * slopeB := h1
  rw [h2] at h1'
  linarith only [h1']


end

end AdaBoost.Algebra
