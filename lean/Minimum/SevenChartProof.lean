import Minimum.SevenChart

/-! The linear change of basis, reference polynomial and two omitted
coordinates in the seven-row chart. -/
namespace AdaBoost.Seven
open AdaBoost.Seven.Dyad
variable {u : Noise} {x : Fin 3 → Form} {y : Fin 3 → ℝ} {w : State}

theorem chart_q (n d : ℤ) (hd : 0 < d) : Has (q n d) ((n:ℝ)/d) := by
  have h : (0:ℝ) < d := by exact_mod_cast hd
  apply raw_has
  simp [div_mul_cancel₀ _ h.ne']

private theorem lin_fits (m : Fin 3 → Fin 3 → ℤ) {d : ℤ} (hd : 0 < d)
    (h : ∀ i, Fits u (x i) (y i)) (hu : UnitNoise u) :
    ∀ i, Fits u (lin m d x i) (linR m d y i) := by
  intro i
  have hh (j) := (fits_const (chart_q (m i j) d hd)).mul (h j) hu
  exact ((hh 0).add (hh 1)).add (hh 2)

theorem change_fits (h : ∀ i, Fits u (x i) (y i)) (hu : UnitNoise u) :
    ∀ i, Fits u (change x i) (changeR y i) :=
  lin_fits invNum (by decide : (0 : ℤ) < 39153) h hu

theorem unchange_fits (h : ∀ i, Fits u (x i) (y i)) (hu : UnitNoise u) :
    ∀ i, Fits u (unchange x i) (unchangeR y i) :=
  lin_fits pNum (by decide : (0 : ℤ) < 100) h hu

theorem unchange_change (v : Fin 3 → ℝ) : unchangeR (changeR v) = v := by
  funext i
  fin_cases i <;> norm_num [unchangeR,changeR,linR,pNum,invNum] <;> ring

theorem change_unchange (v : Fin 3 → ℝ) : changeR (unchangeR v) = v := by
  funext i
  fin_cases i <;> norm_num [unchangeR,changeR,linR,pNum,invNum] <;> ring

theorem curve_fits {p : Form} {f : ℝ} (hp : Fits u p f) (hu : UnitNoise u) :
    ∀ i, Fits u (curve p i) (curveR f i) := by
  intro i
  have h (j) := fits_const (u:=u) (chart_q (num i j) (10^9) (by decide))
  have h3 := ((h 4).mul hp hu).add (h 3)
  have h2 := (h3.mul hp hu).add (h 2)
  have h1 := (h2.mul hp hu).add (h 1)
  exact (h1.mul hp hu).add (h 0)

theorem chart_fits {p : Forms} (hp : ∀ i, Fits u (p i) (w i)) (hu : UnitNoise u) :
    ∀ i, Fits u (chart p i) (coords w i) := by
  refine change_fits ?_ hu
  intro i
  apply Fits.sub _ (curve_fits (hp 6) hu i)
  fin_cases i
  · exact hp 0
  · exact hp 1
  · exact hp 3

theorem half_masses (hd : Distribution w) (hz : edge matrix w 0 = 0) :
    w 4 = 1/2 - w 1 - w 3 ∧ w 5 = 1/2 - w 0 - w 2 - w 6 := by
  have h := hd.2
  norm_num [edge,matrix,Fin.sum_univ_succ] at hz h
  constructor <;> linarith

theorem assemble_fits {z : Fin 5 → Form}
    (hx : ∀ i, Fits u (z i) (![w 0,w 1,w 3,w 2,w 6] i))
    (hd : Distribution w) (hz : edge matrix w 0 = 0) :
    ∀ i, Fits u (assemble z i) (w i) := by
  have h : Fits u (Form.const (q 1 2)) (1/2) :=
    fits_const (by simpa using chart_q 1 2 (by decide))
  intro i
  fin_cases i
  · exact hx 0
  · exact hx 1
  · exact hx 3
  · exact hx 2
  · change Fits _ _ (w 4)
    rw [(half_masses hd hz).1]
    exact (h.sub (hx 1)).sub (hx 2)
  · change Fits _ _ (w 5)
    rw [(half_masses hd hz).2]
    exact ((h.sub (hx 0)).sub (hx 3)).sub (hx 4)
  · exact hx 4

end AdaBoost.Seven
