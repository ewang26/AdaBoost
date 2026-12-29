import Minimum.GlobalChart
import Minimum.GlobalBoxes

/-!
# Secants of the log chart

For two actual returns x and y the log increments have the same row
relations. Apply the mean-value theorem once per coordinate. This gives
an exact matrix equation for x−y with an intermediate weight in each
ratio. All those weights lie between the two actual returns.
-/

namespace AdaBoost.Grid
open Extras GlobalConvergence.Propagation GlobalConvergence.Reconstruction Real
variable {n : ℕ} {H c : Fin n → Bool} {A : M n} {v : V n} {r δ : ℤ} {x y z : R n}

theorem LogInvariant.refl (H : Fin n → Bool) (A : M n) (z : R n) :
    LogInvariant H A z z := by
  intro i _
  simp

private theorem chartRow (ok : chartOK H A v r δ = true)
    {i : Fin n} (hi : direct A i ≠ true) :
    H i = true ∧ |v[i.val]| ≤ S ∧ total (fun j : Fin n => A[i.val][j.val]) = 1 ∧
    ∀ j : Fin n, A[i.val][j.val] ≠ 0 → H j = true ∧ 2 * (r + δ) < v[j.val] ∧ v[j.val] ≤ S := by
  unfold chartOK at ok
  exact ((of_decide_eq_true ok).2.2 i).resolve_left hi

theorem LogInvariant.step {J : Type*} {N : Fin n → J → ℝ} {w : R n} {j : J}
    (h : LogInvariant H A z (restrict H w))
    (ok : chartOK H A v r δ = true) (hc : compatible H A c = true)
    (he : ∀ i, H i = true → N i j = if c i then -1 else 1)
    (hm : SignMatrix N) (hr : Regular N w j) (hw : Positive w) :
    LogInvariant H A z (restrict H (update N w j)) := by
  intro i hi
  by_cases hd : direct A i = true
  · unfold direct at hd
    simp [of_decide_eq_true hd]
  obtain ⟨_,_,hs,hu⟩ := chartRow ok hd
  rw [total_eq] at hs
  have ha : ∑ l : Fin n, (A[i.val][l.val] : ℝ) = 1 := by exact_mod_cast hs
  have hb : ∑ l : Fin n, (A[i.val][l.val] : ℝ) * N l j = N i j := by
    unfold compatible at hc
    have hc' := of_decide_eq_true hc i hi
    rw [total_eq] at hc'
    rw [he i hi]
    have hc'' := congrArg (fun t : ℤ => (t : ℝ)) hc'
    push_cast at hc''
    refine Eq.trans (Finset.sum_congr rfl ?_) hc''
    intro l _
    by_cases hl : A[i.val][l.val] = 0
    · simp [hl]
    · rw [he l (hu l hl).1]
  have hdif (l : Fin n) (hl : H l = true) :
      log (restrict H (update N w j) l) = log (restrict H w l) -
        log (1 + edge N w j * N l j) := by
    simp only [restrict,hl,↓reduceIte,update]
    exact Real.log_div (hw l).ne' (denominator_pos hm hr l).ne'
  have diff (l : Fin n) :
      (A[i.val][l.val] : ℝ) * (log (restrict H (update N w j) l) - log (z l)) =
      (A[i.val][l.val] : ℝ) * (log (restrict H w l) - log (z l)) -
      (A[i.val][l.val] : ℝ) * log (1 + edge N w j * N l j) := by
    by_cases hl : A[i.val][l.val] = 0
    · simp [hl]
    rw [hdif l (hu l hl).1]
    ring
  simp_rw [diff]
  rw [Finset.sum_sub_distrib, h i hi,
    affine_log (p := fun l => l) hm ha hb, hdif i hi]
  ring

private theorem log_slope {a b : ℝ} (ha : 0 < a) (hab : a < b) :
    ∃ t, a ≤ t ∧ t ≤ b ∧ log b - log a = (b-a)/t := by
  have hc : ContinuousOn log (Set.Icc a b) :=
    fun _ h => (continuousAt_log (ha.trans_le h.1).ne').continuousWithinAt
  obtain ⟨t,ht,he⟩ := exists_hasDerivAt_eq_slope log (fun x => x⁻¹) hab hc
    (fun x hx => Real.hasDerivAt_log (ha.trans hx.1).ne')
  refine ⟨t,ht.1.le,ht.2.le,?_⟩
  have h := (eq_div_iff (sub_ne_zero.mpr hab.ne')).mp he
  rw [← h, div_eq_mul_inv, mul_comm]

private theorem log_sample {a b p ρ : ℝ} (ha : 0 < a) (hb : 0 < b)
    (ha' : |a-p| ≤ ρ) (hb' : |b-p| ≤ ρ) :
    ∃ t, 0 < t ∧ |t-p| ≤ ρ ∧ log a - log b = (a-b)/t := by
  rcases lt_trichotomy a b with hab|hab|hab
  · obtain ⟨t,h₁,h₂,he⟩ := log_slope ha hab
    refine ⟨t,ha.trans_le h₁,abs_le.mpr ⟨by linarith [(abs_le.mp ha').1],
      by linarith [(abs_le.mp hb').2]⟩,?_⟩
    rw [← neg_sub,he,← neg_div,neg_sub]
  · subst b; exact ⟨a,ha,ha',by simp⟩
  · obtain ⟨t,h₁,h₂,he⟩ := log_slope hb hab
    exact ⟨t,hb.trans_le h₁,abs_le.mpr ⟨by linarith [(abs_le.mp hb').1],
      by linarith [(abs_le.mp ha').2]⟩,he⟩

private theorem ratio_error {u t p w ρ : ℝ} (hp : |p| ≤ 1) (hu : |u-p| ≤ ρ)
    (ht : |t-w| ≤ ρ) (hw : 2*ρ < w) (hw' : w ≤ 1) :
    |u/t - p/w| ≤ 4*ρ/w^2 := by
  have hρ := (abs_nonneg _).trans hu
  have hw0 : 0 < w := by linarith
  have ht0 : w/2 ≤ t := by linarith [(abs_le.mp ht).1]
  have ht' : 0 < t := by linarith
  have h : |u*w - p*t| ≤ ρ + ρ := by
    rw [show u*w - p*t = (u-p)*w + p*(w-t) by ring]
    refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [abs_mul,abs_of_pos hw0]
      exact (mul_le_of_le_one_right (abs_nonneg _) hw').trans hu
    · rw [abs_mul,abs_sub_comm w t]
      exact (mul_le_of_le_one_left (abs_nonneg _) hp).trans ht
  rw [div_sub_div _ _ ht'.ne' hw0.ne',abs_div,abs_of_pos (mul_pos ht' hw0), mul_comm t p]
  calc
    _ ≤ (ρ+ρ)/(w/2*w) := div_le_div₀ (by positivity) h (by positivity)
      (mul_le_mul_of_nonneg_right ht0 hw0.le)
    _ = 4*ρ/w^2 := by field_simp; ring

private theorem entry_error {a p w : ℤ} {u t : ℝ} (hp : |p| ≤ S)
    (hu : |u-val p| ≤ val r + val δ)
    (h : a ≠ 0 → |t-val w| ≤ val r + val δ ∧ 2 * (r+δ) < w ∧ w ≤ S) :
    |(a:ℝ)*u/t - val (chartEntry a p w)| ≤ val (chartError a w r δ) := by
  by_cases ha : a = 0
  · simp [ha,chartEntry,chartError,lo]
  obtain ⟨ht,hw,hw'⟩ := h ha
  have hp' : |val p| ≤ 1 := by simpa only [val_abs,val_S] using val_le.mpr hp
  have hw1 : val w ≤ 1 := by simpa only [val_S] using val_le.mpr hw'
  have hw2 : 2 * (val r+val δ) < val w := by
    simpa only [two_mul,val_add] using val_lt.mpr hw
  have he := ratio_error hp' hu ht hw2 hw1
  unfold chartEntry chartError
  rw [ite_eq_right ha,val_add,val_hi,val_lo]
  push_cast
  simp only [cast_rat]
  refine (abs_sub_le _ ((a:ℝ)*val p / val w) _).trans (add_le_add ?_ ?_)
  · refine le_trans ?_ (le_up spos _)
    rw [mul_div_assoc,mul_div_assoc,← mul_sub,abs_mul]
    refine (mul_le_mul_of_nonneg_left he (abs_nonneg _)).trans_eq ?_
    ring
  · simpa [val] using down_error spos ((a:ℝ)*val p / val w)

private theorem secant {u : R n} (ix : LogInvariant H A z x) (iy : LogInvariant H A z y)
    (hu : ∀ j, H j = true → 0 < u j ∧ log (x j) - log (y j) = (x j-y j)/u j)
    (i : Fin n) (hi : H i = true) (hs : ∀ j : Fin n, A[i.val][j.val] ≠ 0 → H j = true) :
    (x-y) i = ∑ j : Fin n, (A[i.val][j.val] : ℝ)*u i / u j * (x-y) j := by
  have h := congrArg₂ (· - ·) (ix i hi) (iy i hi)
  rw [← Finset.sum_sub_distrib,sub_sub_sub_cancel_right,(hu i hi).2] at h
  rw [Pi.sub_apply,← (eq_div_iff (hu i hi).1.ne').mp h, Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases hj : A[i.val][j.val] = 0
  · simp [hj]
  rw [← mul_sub,sub_sub_sub_cancel_right,(hu j (hs j hj)).2,Pi.sub_apply]
  ring

theorem chart_rel (ok : chartOK H A v r δ = true) (hz : ‖z - vec v‖ ≤ val δ)
    (hx : ‖x-z‖ ≤ val r) (hy : ‖y-z‖ ≤ val r)
    (px : ∀ i, H i = true → 0 < x i) (py : ∀ i, H i = true → 0 < y i)
    (ix : LogInvariant H A z x) (iy : LogInvariant H A z y) (d : ℝ) :
    Rel (chart A v r δ) (x-y) (x-y) d := by
  have near {a : R n} (h : ‖a-z‖ ≤ val r) (i : Fin n) :
      |a i-val v[i.val]| ≤ val r + val δ := by
    have hi := (norm_le_pi_norm (a - vec v) i).trans
      ((norm_sub_le_norm_sub_add_norm_sub _ z _).trans (add_le_add h hz))
    simpa only [Pi.sub_apply,Real.norm_eq_abs,vec] using hi
  have point (i : Fin n) : ∃ t : ℝ, H i = true →
      0 < t ∧ |t-val v[i.val]| ≤ val r + val δ ∧ log (x i) - log (y i) = (x i-y i)/t := by
    by_cases hi : H i = true
    · obtain ⟨u,hu⟩ := log_sample (px i hi) (py i hi) (near hx i) (near hy i)
      exact ⟨u,fun _ => hu⟩
    · exact ⟨0,fun h => (hi h).elim⟩
  choose u hu using point
  have nn : 0 ≤ (chart A v r δ).err := big_nonneg _
  refine ⟨nn,?_⟩
  rw [show (chart A v r δ).add = 0 from rfl,val_zero,zero_mul,add_zero]
  have hb := mul_nonneg (val_nonneg.mpr nn) (norm_nonneg (x-y))
  apply (pi_norm_le_iff_of_nonneg hb).mpr
  intro i
  rw [Pi.sub_apply,op_apply,Real.norm_eq_abs]
  by_cases hi : direct A i = true
  · simpa [chart,tab,hi,ite_mul,apply_ite val] using hb
  obtain ⟨hH,hp,_,hs⟩ := chartRow ok hi
  have eq := secant ix iy (u := u) (fun j hj => ⟨(hu j hj).1,(hu j hj).2.2⟩)
    i hH (fun j h => (hs j h).1)
  rw [eq,← Finset.sum_sub_distrib]
  let E := fun i : Fin n => if direct A i then (0 : ℤ) else
    total fun j : Fin n => chartError A[i.val][j.val] v[j.val] r δ
  have top : val (E i) ≤ val (chart A v r δ).err := val_le.mpr (le_big E i)
  simp only [E,ite_eq_right hi,val_total] at top
  refine (Finset.abs_sum_le_sum_abs _ _).trans
    (le_trans ?_ (mul_le_mul_of_nonneg_right top (norm_nonneg (x-y))))
  rw [Finset.sum_mul]
  refine Finset.sum_le_sum fun j _ => ?_
  simp only [chart,tab,Vector.getElem_ofFn,ite_eq_right hi,← sub_mul,abs_mul]
  have he := entry_error (a := A[i.val][j.val]) (t := u j) (w := v[j.val]) hp
    (hu i hH).2.1 (fun h => ⟨(hu j (hs j h).1).2.1,(hs j h).2⟩)
  exact mul_le_mul he (by simpa only [Real.norm_eq_abs] using norm_le_pi_norm (x-y) j)
    (abs_nonneg _) ((abs_nonneg _).trans he)

end AdaBoost.Grid
