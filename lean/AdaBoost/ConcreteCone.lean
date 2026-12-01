import AdaBoost.Cone
import AdaBoost.ConeMapBounds

/-!
# Invariant cones for the specific AdaBoost branch maps

Both normalized maps use the phase-zero branch followed by the gadget's
reflection. The exact dominant direction cancels the first column of the
transverse derivative. All residual bounds are checked over the full cones.
-/

namespace AdaBoost.ConcreteCone

open _root_.AdaBoost.Algebra
open ConeExpr

noncomputable section

def advanceA (s : ℝ × ℝ) : ℝ × ℝ := swapA (branch0A s)
def advanceB (s : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ := swapB (branch0B s)

def xA (s : ℝ × ℝ) : ℝ := s.1 - cycleP
def tA (θ : ℝ) (s : ℝ × ℝ) : ℝ := s.2 - cycleD - θ*xA s
def vA (θ : ℝ) (s : ℝ × ℝ) : ℝ := |tA θ s|

def xB (s : ℝ × ℝ × ℝ) : ℝ := s.1 - cycleP
def tB (η : ℝ) (s : ℝ × ℝ × ℝ) : ℝ := s.2.1 - cycleD + s.2.2/2 - η*xB s
def zB (χ : ℝ) (s : ℝ × ℝ × ℝ) : ℝ := s.2.2 - χ*xB s
def vB (η χ : ℝ) (s : ℝ × ℝ × ℝ) : ℝ := max |tB η s| |zB χ s|

def boundsA : ConeBounds := ⟨1/100000, 1/1000, 0.30739, 0.30740, 0.002, 0.04, 2, 3⟩
def boundsB : ConeBounds := ⟨1/100000, 1/1000, 0.45153, 0.45154, 0.15, 0.315, 3.6, 5.1⟩

/-- The two exact equations for the phase-zero A eigenvector. -/
def EigenA (c θ : ℝ) : Prop :=
  linearPart centerA exprAP ![1, θ] = c ∧ linearPart centerA exprAD ![1, θ] = -c*θ

/-- The three exact equations for the phase-zero B eigenvector, in physical coordinates. -/
def EigenB (c η χ : ℝ) : Prop :=
  linearPart centerB exprBP ![1, η-χ/2, χ] = c ∧
  linearPart centerB exprBD ![1, η-χ/2, χ] = -c*(η+χ/2) ∧
  linearPart centerB exprBE ![1, η-χ/2, χ] = c*χ

private theorem checkedStepBox {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1/100000) :
    stepBox.Contains x := by
  exact ⟨by simpa [stepBox] using h0, by simpa [stepBox, radius] using h1⟩

private theorem absolute_div_le {t x ρ : ℝ} (hx : 0 < x) (h : |t| ≤ ρ*x) :
    |t/x| ≤ ρ := by
  rw [abs_div, abs_of_pos hx]
  exact (div_le_iff₀ hx).2 h

set_option maxHeartbeats 800000 in
private theorem expansionA {θ c : ℝ}
    (hθ : Entry.thetaABounds.Contains θ) (heig : EigenA c θ)
    {s : ℝ × ℝ} (hs : InSector xA (vA θ) boundsA.R boundsA.ρ s) :
    ∃ eP eD : ℝ, |eP| ≤ 2 ∧ |eD| ≤ 1.8 ∧
      (branch0A s).1 = cycleP + c*xA s + aPT*tA θ s + (xA s)^2*eP ∧
      (branch0A s).2 = 1/2 - cycleD - c*θ*xA s + aDT*tA θ s + (xA s)^2*eD := by
  let x := xA s
  let t := tA θ s
  let dir : Fin 2 → ℝ := ![1, θ] + (t/x) • axisAT
  have hx : 0 < x := hs.1
  have hbox : stepBox.Contains x := checkedStepBox hx.le hs.2.1
  have ht : |t/x| ≤ 1/1000 := absolute_div_le hx hs.2.2.2
  have hθ' : 0.580405272518281104 ≤ θ ∧ θ ≤ 0.580405291461442916 := by
    simpa [Interval.Contains, Rat.cast_ofScientific, Entry.thetaABounds] using hθ
  have hv0 : dir 0 = 1 := by
    simp only [dir, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    norm_num [axisAT, dirAT]
  have hv1 : dir 1 = θ+t/x := by
    simp only [dir, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    norm_num [axisAT, dirAT]
  have hv (i : Fin 2) : (directionA i).Contains (dir i) := by
    fin_cases i
    · change (Interval.point 1).Contains (dir 0)
      rw [hv0]
      simpa using Interval.contains_point (1 : ℚ)
    · change (⟨0.5794, 0.5815⟩ : Interval).Contains (dir 1)
      rw [hv1]
      simp only [Interval.Contains, Rat.cast_ofScientific]
      exact ⟨by linarith [(abs_le.mp ht).1, hθ'.1], by linarith [(abs_le.mp ht).2, hθ'.2]⟩
  have hp : centerA 0 + x*dir 0 = s.1 := by simp [hv0, centerA, x, xA]
  have hd : centerA 1 + x*dir 1 = s.2 := by
    simp only [hv1, centerA, Matrix.cons_val_one, Matrix.cons_val_zero]
    dsimp [t, tA]
    change cycleD + x*(θ + (s.2-cycleD-θ*x)/x) = s.2
    field_simp [hx.ne'] <;> ring
  have hLP : linearPart centerA exprAP dir = c + (t/x)*aPT := by
    simp only [dir, map_add, map_smul, smul_eq_mul, heig.1, aPT]
  have hLD : linearPart centerA exprAD dir = -c*θ + (t/x)*aDT := by
    simp only [dir, map_add, map_smul, smul_eq_mul, heig.2, aDT]
  obtain ⟨ep, hep, hP⟩ := quadraticBound_sound hbox boxA_contains hv acceptedRemainders.1
  obtain ⟨ed, hed, hD⟩ := quadraticBound_sound hbox boxA_contains hv acceptedRemainders.2.1
  refine ⟨ep, ed, by exact_mod_cast hep, by exact_mod_cast hed, ?_, ?_⟩
  · simp only [eval_exprAP] at hP
    rw [hp, hd, hLP] at hP
    simp only [centerA, Matrix.cons_val_one, Matrix.cons_val_zero, branch0A_cycle] at hP
    change (branch0A s).1 = cycleP + c*x + aPT*t + x^2*ep
    rw [hP]
    field_simp [hx.ne'] <;> ring
  · simp only [eval_exprAD] at hD
    rw [hp, hd, hLD] at hD
    simp only [centerA, Matrix.cons_val_one, Matrix.cons_val_zero, branch0A_cycle] at hD
    change (branch0A s).2 = 1/2-cycleD-c*θ*x+aDT*t+x^2*ed
    rw [hD]
    field_simp [hx.ne'] <;> ring

set_option maxHeartbeats 1000000 in
private theorem expansionB {η χ c : ℝ}
    (hη : Entry.etaBBounds.Contains η) (hχ : Entry.chiBBounds.Contains χ)
    (heig : EigenB c η χ)
    {s : ℝ × ℝ × ℝ} (hs : InSector xB (vB η χ) boundsB.R boundsB.ρ s) :
    ∃ eP eD eE : ℝ, |eP| ≤ 3.6 ∧ |eD| ≤ 1.9 ∧ |eE| ≤ 1.2 ∧
      (branch0B s).1 = cycleP + c*xB s + bPT*tB η s + bPZ*zB χ s + (xB s)^2*eP ∧
      (branch0B s).2.1 = 1/2-cycleD - c*(η+χ/2)*xB s + bDT*tB η s + bDZ*zB χ s + (xB s)^2*eD ∧
      (branch0B s).2.2 = c*χ*xB s + bET*tB η s + bEZ*zB χ s + (xB s)^2*eE := by
  let x := xB s
  let t := tB η s
  let z := zB χ s
  let dir : Fin 3 → ℝ := ![1, η-χ/2, χ] + (t/x) • axisBT + (z/x) • axisBZ
  have hx : 0 < x := hs.1
  have hbox : stepBox.Contains x := checkedStepBox hx.le hs.2.1
  have ht : |t/x| ≤ 1/1000 :=
    absolute_div_le hx ((le_max_left |t| |z|).trans hs.2.2.2)
  have hz : |z/x| ≤ 1/1000 :=
    absolute_div_le hx ((le_max_right |t| |z|).trans hs.2.2.2)
  have hη' : 0.705067523141833 ≤ η ∧ η ≤ 0.705067554266809 := by
    simpa [Interval.Contains, Rat.cast_ofScientific, Entry.etaBBounds] using hη
  have hχ' : 1.01349886578531906 ≤ χ ∧ χ ≤ 1.01349888527878103 := by
    simpa [Interval.Contains, Rat.cast_ofScientific, Entry.chiBBounds] using hχ
  have hv0 : dir 0 = 1 := by
    simp only [dir, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    norm_num [axisBT, axisBZ, dirBT, dirBZ]
  have hv1 : dir 1 = η-χ/2+t/x-(z/x)/2 := by
    simp only [dir, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    norm_num [axisBT, axisBZ, dirBT, dirBZ] <;> ring
  have hv2 : dir 2 = χ+z/x := by
    simp only [dir, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    norm_num [axisBT, axisBZ, dirBT, dirBZ]
  have hv (i : Fin 3) : (directionB i).Contains (dir i) := by
    fin_cases i
    · change (Interval.point 1).Contains (dir 0)
      rw [hv0]
      simpa using Interval.contains_point (1 : ℚ)
    · change (⟨0.1968, 0.1999⟩ : Interval).Contains (dir 1)
      rw [hv1]
      simp only [Interval.Contains, Rat.cast_ofScientific]
      exact ⟨by linarith [(abs_le.mp ht).1, (abs_le.mp hz).2, hη'.1, hχ'.2],
        by linarith [(abs_le.mp ht).2, (abs_le.mp hz).1, hη'.2, hχ'.1]⟩
    · change (⟨1.0124, 1.0146⟩ : Interval).Contains (dir 2)
      rw [hv2]
      simp only [Interval.Contains, Rat.cast_ofScientific]
      exact ⟨by linarith [(abs_le.mp hz).1, hχ'.1], by linarith [(abs_le.mp hz).2, hχ'.2]⟩
  have hp : centerB 0 + x*dir 0 = s.1 := by simp [hv0, centerB, x, xB]
  have hd : centerB 1 + x*dir 1 = s.2.1 := by
    simp only [hv1, centerB, Matrix.cons_val_one, Matrix.cons_val_zero]
    change cycleD + x*(η-χ/2+(s.2.1-cycleD+s.2.2/2-η*x)/x-
      ((s.2.2-χ*x)/x)/2) = s.2.1
    field_simp [hx.ne'] <;> ring
  have he : centerB 2 + x*dir 2 = s.2.2 := by
    norm_num [hv2, centerB]
    change x*(χ+(s.2.2-χ*x)/x) = s.2.2
    field_simp [hx.ne'] <;> ring
  have hLP : linearPart centerB exprBP dir = c + (t/x)*bPT + (z/x)*bPZ := by
    simp only [dir, map_add, map_smul, smul_eq_mul, heig.1, bPT, bPZ]
  have hLD : linearPart centerB exprBD dir = -c*(η+χ/2) + (t/x)*bDT + (z/x)*bDZ := by
    simp only [dir, map_add, map_smul, smul_eq_mul, heig.2.1, bDT, bDZ]
  have hLE : linearPart centerB exprBE dir = c*χ + (t/x)*bET + (z/x)*bEZ := by
    simp only [dir, map_add, map_smul, smul_eq_mul, heig.2.2, bET, bEZ]
  obtain ⟨ep, hep, hP⟩ := quadraticBound_sound hbox boxB_contains hv acceptedRemainders.2.2.1
  obtain ⟨ed, hed, hD⟩ := quadraticBound_sound hbox boxB_contains hv acceptedRemainders.2.2.2.1
  obtain ⟨ee, hee, hE⟩ := quadraticBound_sound hbox boxB_contains hv acceptedRemainders.2.2.2.2
  refine ⟨ep, ed, ee, by exact_mod_cast hep, by exact_mod_cast hed, by exact_mod_cast hee, ?_, ?_, ?_⟩
  · simp only [eval_exprBP] at hP
    rw [hp, hd, he, hLP] at hP
    simp [centerB, branch0B_cycle] at hP
    change (branch0B s).1 = cycleP+c*x+bPT*t+bPZ*z+x^2*ep
    rw [hP]
    field_simp [hx.ne'] <;> ring
  · simp only [eval_exprBD] at hD
    rw [hp, hd, he, hLD] at hD
    simp [centerB, branch0B_cycle] at hD
    change (branch0B s).2.1 = 1/2-cycleD-c*(η+χ/2)*x+bDT*t+bDZ*z+x^2*ed
    rw [hD]
    field_simp [hx.ne'] <;> ring
  · simp only [eval_exprBE] at hE
    rw [hp, hd, he, hLE] at hE
    simp [centerB, branch0B_cycle] at hE
    change (branch0B s).2.2 = c*χ*x+bET*t+bEZ*z+x^2*ee
    rw [hE]
    field_simp [hx.ne'] <;> ring


private theorem abs_bound_one {a t err x cap K : ℝ} (ha : |a| ≤ cap) (he : |err| ≤ K) :
    |a*t+x^2*err| ≤ cap*|t|+K*x^2 := by
  calc
    _ ≤ |a| * |t|+x^2*|err| := by
      have h := abs_add_le (a*t) (x^2*err)
      rw [abs_mul a t, abs_mul (x^2) err, abs_of_nonneg (sq_nonneg x)] at h
      exact h
    _ ≤ cap*|t|+x^2*K := add_le_add
      (mul_le_mul_of_nonneg_right ha (abs_nonneg _)) (mul_le_mul_of_nonneg_left he (sq_nonneg _))
    _ = _ := by ring

private theorem abs_bound_two {a b t z err x capA capB K : ℝ}
    (ha : |a| ≤ capA) (hb : |b| ≤ capB) (he : |err| ≤ K) :
    |a*t+b*z+x^2*err| ≤ (capA+capB)*max |t| |z| + K*x^2 := by
  have ha' : |a*t| ≤ capA*max |t| |z| := by
    rw [abs_mul]
    exact mul_le_mul ha (le_max_left ..) (abs_nonneg _) ((abs_nonneg _).trans ha)
  have hb' : |b*z| ≤ capB*max |t| |z| := by
    rw [abs_mul]
    exact mul_le_mul hb (le_max_right ..) (abs_nonneg _) ((abs_nonneg _).trans hb)
  calc
    _ ≤ |a*t+b*z|+|x^2*err| := abs_add_le _ _
    _ ≤ |a*t|+|b*z|+x^2*|err| := by
      rw [abs_mul, abs_of_nonneg (sq_nonneg x)]
      exact add_le_add_left (abs_add_le _ _) _
    _ ≤ capA*max |t| |z| + capB*max |t| |z| + x^2*K := add_le_add (add_le_add ha' hb')
      (mul_le_mul_of_nonneg_left he (sq_nonneg _))
    _ = _ := by ring

private theorem abs_aPT : |aPT| ≤ 0.002 := by
  exact abs_le.mpr ⟨by linarith [aPT_mem.1], by linarith [aPT_mem.2]⟩

private theorem abs_aTransverse {θ : ℝ} (hθ : 0 ≤ θ ∧ θ ≤ 0.581) :
    |-aDT - θ*aPT| ≤ 0.04 := by
  have h0 : 0 ≤ θ*aPT := mul_nonneg hθ.1 (by linarith [aPT_mem.1])
  have h1 : θ*aPT ≤ 0.581*0.00101 :=
    mul_le_mul hθ.2 aPT_mem.2 (by linarith [aPT_mem.1]) (by norm_num)
  exact abs_le.mpr ⟨by linarith [aDT_mem.2], by linarith [aDT_mem.1]⟩

private theorem abs_bPT : |bPT| ≤ 0.002 := by
  exact abs_le.mpr ⟨by linarith [bPT_mem.1], by linarith [bPT_mem.2]⟩

private theorem abs_bPZ : |bPZ| ≤ 0.148 := by
  exact abs_le.mpr ⟨by linarith [bPZ_mem.1], by linarith [bPZ_mem.2]⟩

private theorem bTransverse_rows {η χ : ℝ}
    (hη : 0.705 ≤ η ∧ η ≤ 0.706) (hχ : 1.013 ≤ χ ∧ χ ≤ 1.014) :
    |-bDT-bET/2-η*bPT| ≤ 0.035 ∧ |-bDZ-bEZ/2-η*bPZ| ≤ 0.05 ∧
    |bET-χ*bPT| ≤ 0.002 ∧ |bEZ-χ*bPZ| ≤ 0.31 := by
  have hηt0 : 0 ≤ η*bPT := mul_nonneg (by linarith [hη.1]) (by linarith [bPT_mem.1])
  have hηt1 : η*bPT ≤ 0.706*0.00101 :=
    mul_le_mul hη.2 bPT_mem.2 (by linarith [bPT_mem.1]) (by norm_num)
  have hηz0 : 0.705*0.142 ≤ η*bPZ :=
    mul_le_mul hη.1 bPZ_mem.1 (by norm_num) (by linarith [hη.1])
  have hηz1 : η*bPZ ≤ 0.706*0.143 :=
    mul_le_mul hη.2 bPZ_mem.2 (by linarith [bPZ_mem.1]) (by norm_num)
  have hχt0 : 0 ≤ χ*bPT := mul_nonneg (by linarith [hχ.1]) (by linarith [bPT_mem.1])
  have hχt1 : χ*bPT ≤ 1.014*0.00101 :=
    mul_le_mul hχ.2 bPT_mem.2 (by linarith [bPT_mem.1]) (by norm_num)
  have hχz0 : 1.013*0.142 ≤ χ*bPZ :=
    mul_le_mul hχ.1 bPZ_mem.1 (by norm_num) (by linarith [hχ.1])
  have hχz1 : χ*bPZ ≤ 1.014*0.143 :=
    mul_le_mul hχ.2 bPZ_mem.2 (by linarith [bPZ_mem.1]) (by norm_num)
  refine ⟨abs_le.mpr ⟨?_, ?_⟩, abs_le.mpr ⟨?_, ?_⟩, abs_le.mpr ⟨?_, ?_⟩,
    abs_le.mpr ⟨?_, ?_⟩⟩
  · linarith [bDT_mem.2, bET_mem.2]
  · linarith [bDT_mem.1, bET_mem.1]
  · linarith [bDZ_mem.2, bEZ_mem.2]
  · linarith [bDZ_mem.1, bEZ_mem.1]
  · linarith [bET_mem.1]
  · linarith [bET_mem.2]
  · linarith [bEZ_mem.1]
  · linarith [bEZ_mem.2]

/-- The concrete normalized A map preserves the checked sector and
has the radial and transverse bounds used by the tail argument. -/
theorem certificateA {c θ : ℝ} (hθ : Entry.thetaABounds.Contains θ)
    (hc : 0.30739 ≤ c ∧ c ≤ 0.30740) (heig : EigenA c θ) :
    TaylorCertificate boundsA advanceA xA (vA θ) c := by
  have hθ' : 0.580405272518281104 ≤ θ ∧ θ ≤ 0.580405291461442916 := by
    simpa [Interval.Contains, Rat.cast_ofScientific, Entry.thetaABounds] using hθ
  have hθcoarse : 0 ≤ θ ∧ θ ≤ 0.581 := ⟨by linarith [hθ'.1], by linarith [hθ'.2]⟩
  refine ⟨by norm_num [boundsA], hc.1, hc.2, by linarith [hc.2],
    by norm_num [boundsA], by norm_num [boundsA], by norm_num [boundsA], by norm_num [boundsA],
    by norm_num [boundsA, ConeBounds.m], by norm_num [boundsA, ConeBounds.M],
    by norm_num [boundsA, ConeBounds.α, ConeBounds.m],
    by norm_num [boundsA, ConeBounds.α, ConeBounds.β, ConeBounds.m], ?_, ?_⟩
  · intro s hs
    obtain ⟨ep, ed, hp, hD, hP, hQ⟩ := expansionA hθ heig hs
    have h : xA (advanceA s) - c*xA s = aPT*tA θ s + (xA s)^2*ep := by
      simp only [xA, advanceA, swapA, hP]
      ring
    rw [h]
    exact abs_bound_one abs_aPT hp
  · intro s hs
    obtain ⟨ep, ed, hep, hed, hP, hD⟩ := expansionA hθ heig hs
    refine ⟨abs_nonneg _, ?_⟩
    have h : tA θ (advanceA s) =
        (-aDT-θ*aPT)*tA θ s + (xA s)^2*(-ed-θ*ep) := by
      unfold tA at hD hP ⊢
      simp only [xA, advanceA, swapA]
      rw [hP, hD]
      unfold xA
      ring
    change |tA θ (advanceA s)| ≤ _
    rw [h]
    have herr : |-ed-θ*ep| ≤ 3 := by
      have hθabs : |θ| ≤ 0.581 := by simpa [abs_of_nonneg hθcoarse.1] using hθcoarse.2
      have he := normalized_error_A (x := (1:ℝ)) (Kp := 2) (Kd := 1.8) (θHi := 0.581)
        (by simpa using hep) (by simpa using hed) hθabs
      exact he.trans (by norm_num)
    exact abs_bound_one (abs_aTransverse hθcoarse) herr

/-- The concrete normalized B map obeys the same abstract sector certificate. -/
theorem certificateB {c η χ : ℝ}
    (hη : Entry.etaBBounds.Contains η) (hχ : Entry.chiBBounds.Contains χ)
    (hc : 0.45153 ≤ c ∧ c ≤ 0.45154) (heig : EigenB c η χ) :
    TaylorCertificate boundsB advanceB xB (vB η χ) c := by
  have hη' : 0.705067523141833 ≤ η ∧ η ≤ 0.705067554266809 := by
    simpa [Interval.Contains, Rat.cast_ofScientific, Entry.etaBBounds] using hη
  have hχ' : 1.01349886578531906 ≤ χ ∧ χ ≤ 1.01349888527878103 := by
    simpa [Interval.Contains, Rat.cast_ofScientific, Entry.chiBBounds] using hχ
  have hηcoarse : 0.705 ≤ η ∧ η ≤ 0.706 := ⟨by linarith [hη'.1], by linarith [hη'.2]⟩
  have hχcoarse : 1.013 ≤ χ ∧ χ ≤ 1.014 := ⟨by linarith [hχ'.1], by linarith [hχ'.2]⟩
  refine ⟨by norm_num [boundsB], hc.1, hc.2, by linarith [hc.2],
    by norm_num [boundsB], by norm_num [boundsB], by norm_num [boundsB], by norm_num [boundsB],
    by norm_num [boundsB, ConeBounds.m], by norm_num [boundsB, ConeBounds.M],
    by norm_num [boundsB, ConeBounds.α, ConeBounds.m],
    by norm_num [boundsB, ConeBounds.α, ConeBounds.β, ConeBounds.m], ?_, ?_⟩
  · intro s hs
    obtain ⟨ep, ed, ee, hep, hed, hee, hP, hD, hE⟩ := expansionB hη hχ heig hs
    have h : xB (advanceB s) - c*xB s = bPT*tB η s+bPZ*zB χ s+(xB s)^2*ep := by
      unfold xB
      simp only [advanceB, swapB, hP]
      unfold xB
      ring
    rw [h]
    have hh := abs_bound_two (t := tB η s) (z := zB χ s) (x := xB s) abs_bPT abs_bPZ hep
    change |bPT*tB η s + bPZ*zB χ s + (xB s)^2*ep| ≤
      0.15*max |tB η s| |zB χ s| + 3.6*(xB s)^2
    rw [show (0.002:ℝ)+0.148 = 0.15 by norm_num] at hh
    exact hh
  · intro s hs
    obtain ⟨ep, ed, ee, hep, hed, hee, hP, hD, hE⟩ := expansionB hη hχ heig hs
    have ht : tB η (advanceB s) =
        (-bDT-bET/2-η*bPT)*tB η s+(-bDZ-bEZ/2-η*bPZ)*zB χ s+
          (xB s)^2*(-(ed+ee/2)-η*ep) := by
      simp only [tB, xB, advanceB, swapB, hP, hD, hE]
      ring
    have hz : zB χ (advanceB s) =
        (bET-χ*bPT)*tB η s+(bEZ-χ*bPZ)*zB χ s+(xB s)^2*(ee-χ*ep) := by
      simp only [zB, xB, advanceB, swapB, hP, hD, hE]
      ring
    have hEta : |η| ≤ 0.706 := by rw [abs_of_nonneg (by linarith [hηcoarse.1])]; exact hηcoarse.2
    have hChi : |χ| ≤ 1.014 := by rw [abs_of_nonneg (by linarith [hχcoarse.1])]; exact hχcoarse.2
    have hErr := normalized_error_B (x := (1:ℝ)) (Kp := 3.6) (Kd := 1.9) (Ke := 1.2)
      (by simpa using hep) (by simpa using hed) (by simpa using hee) hEta hChi
    have hTr := bTransverse_rows hηcoarse hχcoarse
    refine ⟨(abs_nonneg _).trans (le_max_left ..), ?_⟩
    change max |tB η (advanceB s)| |zB χ (advanceB s)| ≤
      0.315*max |tB η s| |zB χ s| + 5.1*(xB s)^2
    rw [ht, hz]
    apply max_le
    · have hh := abs_bound_two (t := tB η s) (z := zB χ s) (x := xB s) hTr.1 hTr.2.1
          (show |-(ed+ee/2)-η*ep| ≤ 5.1 from hErr.1.trans (by norm_num))
      refine hh.trans (add_le_add_left ?_ _)
      exact mul_le_mul_of_nonneg_right (by norm_num [boundsB]) ((abs_nonneg _).trans (le_max_left ..))
    · have hh := abs_bound_two (t := tB η s) (z := zB χ s) (x := xB s) hTr.2.2.1 hTr.2.2.2
          (show |ee-χ*ep| ≤ 5.1 from hErr.2.trans (by norm_num))
      refine hh.trans (add_le_add_left ?_ _)
      exact mul_le_mul_of_nonneg_right (by norm_num [boundsB]) ((abs_nonneg _).trans (le_max_left ..))

end

end AdaBoost.ConcreteCone
