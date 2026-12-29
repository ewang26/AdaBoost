import Minimum.GlobalGadgetChecks

/-! The same rational five-step branch contracts towards the reference from either side. -/
namespace AdaBoost.GlobalReduction.Gadget
open _root_.AdaBoost.Algebra ConeExpr ConcreteCone
noncomputable section

abbrev Chart := ℝ × ℝ
def center : Chart := (cycleP, cycleD)
def advance (s : Chart) : Chart := swapA (branch0A s)
def Near (s : Chart) := dist s center ≤ 1 / 1000000

theorem cycle_bounds :
    0.6371168 ≤ cycleP ∧ cycleP ≤ 0.6371169 ∧
    0.2579953 ≤ cycleD ∧ cycleD ≤ 0.2579954 := by
  have hp := Entry.cycleP_enclosed
  have hd := Entry.cycleD_enclosed
  norm_num [Interval.Contains, Entry.cyclePBounds, Entry.cycleDBounds] at hp hd
  constructor
  · linarith
  exact ⟨by linarith, by linarith, by linarith⟩

theorem near_bounds {s : Chart} (h : Near s) :
    pBox.Contains s.1 ∧ dBox.Contains s.2 := by
  simp only [Near, Prod.dist_eq, Real.dist_eq, center, max_le_iff, abs_le] at h
  obtain ⟨ha,hb,hc,hd⟩ := cycle_bounds
  norm_num [pBox, dBox, Interval.Contains]
  exact ⟨⟨by linarith, by linarith⟩, by linarith, by linarith⟩

theorem interior {s : Chart} (h : Near s) :
    1/2 < s.1 ∧ s.1 < 1 ∧ 0 < s.2 ∧ s.2 < 1/2 := by
  have ht := near_bounds h
  norm_num [pBox, dBox, Interval.Contains] at ht
  exact ⟨by linarith, by linarith, by linarith, by linarith⟩

theorem linear_small (L : (Fin 2 → ℝ) →ₗ[ℝ] ℝ)
    (hl : linearCap.Contains (L (fun i => (axis i : ℝ))))
    (ht : |L axisAT| ≤ 1/20)
    (v : Fin 2 → ℝ) (h : ∀ i, (unit i).Contains (v i)) :
    |L v| ≤ 2/5 := by
  have hv (i : Fin 2) : |v i| ≤ 1 := by simpa [abs_le, unit, Interval.Contains] using h i
  have he : v = v 0 • (fun i => (axis i : ℝ)) + v 1 • axisAT := by
    funext i
    fin_cases i <;> norm_num [axis, axisAT, dirAT]
  have hl' : |L (fun i => (axis i : ℝ))| ≤ 1/3 := by
    norm_num [linearCap, Interval.Contains] at hl
    exact abs_le.mpr hl
  rw [he, map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul]
  have ht0 := mul_le_mul (hv 0) hl' (abs_nonneg _) zero_le_one
  have ht1 := mul_le_mul (hv 1) ht (abs_nonneg _) zero_le_one
  linarith

theorem estimate {x y e l r : ℝ} (hr : 0 ≤ r) (hu : r ≤ 1/1000000)
    (he : |e| ≤ 400000) (hl : |l| ≤ 2/5)
    (h : x = y + r*l + r^2*e) : |x-y| ≤ r*(4/5) := by
  rw [h, show y + r*l + r^2*e-y = r*l+r^2*e by ring]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul, abs_of_nonneg hr, abs_of_nonneg (sq_nonneg r)]
  nlinarith [mul_le_mul_of_nonneg_left hl hr,
    mul_le_mul_of_nonneg_left he (sq_nonneg r), mul_le_mul_of_nonneg_left hu hr]

theorem contraction {s : Chart} (h : Near s) :
    dist (advance s) center ≤ dist s center * (4/5) := by
  let r := dist s center
  by_cases hz : r = 0
  · have hs : s = center := dist_eq_zero.mp hz
    rw [hs]
    simp [advance, center, branch0A_cycle, swapA]
  have hr : 0 < r := lt_of_le_of_ne dist_nonneg (Ne.symm hz)
  let v : Fin 2 → ℝ := ![(s.1-cycleP)/r, (s.2-cycleD)/r]
  have hv (i : Fin 2) : (unit i).Contains (v i) := by
    have hd : max |s.1-cycleP| |s.2-cycleD| ≤ r := by
      simp [r, center, Prod.dist_eq, Real.dist_eq]
    have hb : |v i| ≤ 1 := by
      fin_cases i
      · change |(s.1-cycleP)/r| ≤ 1
        rw [abs_div, abs_of_pos hr]
        exact (div_le_iff₀ hr).mpr (by linarith [(max_le_iff.mp hd).1])
      · change |(s.2-cycleD)/r| ≤ 1
        rw [abs_div, abs_of_pos hr]
        exact (div_le_iff₀ hr).mpr (by linarith [(max_le_iff.mp hd).2])
    simpa [unit, Interval.Contains, abs_le] using hb
  have hrb : rad.Contains r := by
    norm_num [rad, Interval.Contains]
    exact ⟨hr.le, h⟩
  have hp := linear_small (linearPart centerA exprAP)
    (linearIn_sound boxA_contains (toBox_contains axis) linear.1)
    (by change |aPT| ≤ _; rw [abs_le]; constructor <;> linarith [aPT_mem.1,aPT_mem.2]) v hv
  have hd := linear_small (linearPart centerA exprAD)
    (linearIn_sound boxA_contains (toBox_contains axis) linear.2)
    (by change |aDT| ≤ _; rw [abs_le]; constructor <;> linarith [aDT_mem.1,aDT_mem.2]) v hv
  have h0 : centerA 0 + r*v 0 = s.1 := by
    change cycleP + r*((s.1-cycleP)/r) = s.1
    rw [mul_div_cancel₀ _ hz]; ring
  have h1 : centerA 1 + r*v 1 = s.2 := by
    change cycleD + r*((s.2-cycleD)/r) = s.2
    rw [mul_div_cancel₀ _ hz]; ring
  obtain ⟨e, he, hP⟩ := quadraticBound_sound hrb boxA_contains hv quadratic.1
  obtain ⟨f, hf, hD⟩ := quadraticBound_sound hrb boxA_contains hv quadratic.2
  simp only [eval_exprAP, eval_exprAD] at hP hD
  rw [h0, h1] at hP hD
  simp only [centerA, Matrix.cons_val_one, Matrix.cons_val_zero, branch0A_cycle] at hP hD
  norm_num at he hf
  have bP := estimate hr.le h he hp hP
  have bD := estimate hr.le h hf hd hD
  rw [Prod.dist_eq, Real.dist_eq, Real.dist_eq]
  refine max_le bP ?_
  change |1/2 - (branch0A s).2 - cycleD| ≤ r * (4/5)
  rw [show 1/2 - (branch0A s).2 - cycleD = 1/2-cycleD-(branch0A s).2 by ring, abs_sub_comm]
  exact bD

end
end AdaBoost.GlobalReduction.Gadget
