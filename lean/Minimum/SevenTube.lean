import Minimum.SevenChartProof

/-! The initial forms cover the whole chart box. Conversely, an accepted
output satisfies every inequality defining the next chart. -/
namespace AdaBoost.Seven
open AdaBoost.Seven.Dyad
variable {x : State} {p : Forms}

private theorem unit_of_bounds {x c r : ℝ} (hl : c-r ≤ x) (hh : x ≤ c+r) :
    ∃ t : ℝ, (-1 ≤ t ∧ t ≤ 1) ∧ x = c+r*t := by
  by_cases h : 0 < r
  · refine ⟨(x-c)/r,⟨(le_div_iff₀ h).mpr (by linarith),
      (div_le_iff₀ h).mpr (by linarith)⟩,?_⟩
    rw [mul_div_cancel₀ _ h.ne']
    ring
  · exact ⟨0,by norm_num,by linarith⟩

set_option maxHeartbeats 750000 in
theorem seed_sound {e l r : ℤ} (hx : Tube x) (hd : Distribution x)
    (hp : Positive x) (hz : edge matrix x 0 = 0) (he : x 2 * 10^13 ≤ e)
    (hf : (l:ℝ) ≤ x 6 * 10000 ∧ x 6 * 10000 ≤ r) : Covers (seed e l r) x := by
  let E := (e:ℝ) / ((2*10^13 : ℤ):ℝ)
  let F := ((l+r : ℤ):ℝ) / ((20000 : ℤ):ℝ)
  let G := ((r-l : ℤ):ℝ) / ((20000 : ℤ):ℝ)
  obtain ⟨s,hs,hes⟩ := unit_of_bounds (x:=x 2) (c:=E) (r:=E)
    (by simpa using (hp 2).le) (by norm_num [E]; linarith)
  obtain ⟨t,ht,hft⟩ := unit_of_bounds (x:=x 6) (c:=F) (r:=G)
    (by norm_num [F,G]; linarith [hf.1]) (by norm_num [F,G]; linarith [hf.2])
  have axes (i : Fin 3) : ∃ v : ℝ, (-1 ≤ v ∧ v ≤ 1) ∧
      coords x i = 0 + ((radius i : ℝ) / ((10^6 : ℤ):ℝ)) * v := by
    apply unit_of_bounds
    · simpa only [Int.cast_pow,Int.cast_ofNat,zero_sub] using (abs_le.mp (hx.h i)).1
    · simpa only [Int.cast_pow,Int.cast_ofNat,zero_add] using (abs_le.mp (hx.h i)).2
  choose η hη using axes
  let u : Noise := ![η 0,η 1,η 2,s,t]
  have hu : UnitNoise u := by
    intro i
    fin_cases i
    · exact (hη 0).1
    · exact (hη 1).1
    · exact (hη 2).1
    · exact hs
    · exact ht
  let a := Form.axis (q e (2*10^13)) (q e (2*10^13)) 3
  let f := Form.axis (q (l+r) 20000) (q (r-l) 20000) 4
  let z := fun i : Fin 3 => Form.axis 0 (q (radius i) (10^6)) i.castSucc.castSucc
  let y := fun i => curve f i + unchange z i
  have ha : Fits u a (x 2) := by
    rw [hes]
    exact fits_axis (u:=u) (chart_q e _ (by decide : (0:ℤ) < 2*10^13))
      (chart_q e _ (by decide)) 3
  have hF : Fits u f (x 6) := by
    rw [hft]
    exact fits_axis (u:=u) (chart_q (l+r) 20000 (by decide))
      (chart_q (r-l) 20000 (by decide)) 4
  have hz' (i : Fin 3) : Fits u (z i) (coords x i) := by
    have heq : η i = u i.castSucc.castSucc := by fin_cases i <;> rfl
    rw [(hη i).2,heq]
    exact fits_axis zero_has (chart_q (radius i) (10^6) (by decide)) _
  have hy (i : Fin 3) : Fits u (y i) (![x 0,x 1,x 3] i) := by
    have h := (curve_fits hF hu i).add (unchange_fits hz' hu i)
    rw [coords,unchange_change] at h
    simpa only [add_sub_cancel] using h
  refine ⟨u,hu,assemble_fits (z:=![y 0,y 1,y 2,a,f]) ?_ hd hz⟩
  intro i
  fin_cases i
  · exact hy 0
  · exact hy 1
  · exact hy 2
  · exact ha
  · exact hF

private theorem bound_within {p : D} {x : ℝ} {l h d : ℤ} (hc : Has p x)
    (ok : within p l h d = true) (hd : 0 < d) :
    (l:ℝ)/d ≤ x ∧ x ≤ (h:ℝ)/d := by
  simp only [within,Bool.and_eq_true,decide_eq_true_eq] at ok
  have hpos : (0:ℝ) < d := by exact_mod_cast hd
  obtain ⟨ha,hb⟩ := hc ok.1
  have h₁ : (l:ℝ) * S ≤ d * (p.lo:ℝ) := by exact_mod_cast ok.2.1
  have h₂ : (d:ℝ) * p.hi ≤ h * (S:ℝ) := by exact_mod_cast ok.2.2
  rw [div_le_iff₀ hpos,le_div_iff₀ hpos]
  constructor <;> apply le_of_mul_le_mul_right _ s_pos
  · linarith only [h₁,mul_le_mul_of_nonneg_left ha hpos.le]
  · linarith only [h₂,mul_le_mul_of_nonneg_left hb hpos.le]

theorem inside_sound (hc : Covers p x) (_hp : Positive x) (h : inside p = true) :
    Tube x := by
  obtain ⟨u,hu,hp⟩ := hc
  simp only [inside,Bool.and_eq_true,decide_eq_true_eq] at h
  refine ⟨?_,?_,?_⟩
  · simpa only [Int.cast_pow, Int.cast_ofNat, Int.cast_one] using (bound_within ((hp 2).range hu) h.1.1 (by decide)).2
  · simpa only [Int.cast_pow, Int.cast_ofNat, Int.cast_one] using (bound_within ((hp 6).range hu) h.1.2 (by decide)).2
  · intro i
    apply abs_le.mpr
    simpa only [Int.cast_neg,Int.cast_pow,Int.cast_ofNat,neg_div] using
      bound_within ((chart_fits hp hu i).range hu) (h.2 i) (by decide)

end AdaBoost.Seven
