module

public import AdaBoost.BurstTail
public import Mathlib.Analysis.Calculus.Taylor
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Local sector invariance

The physical Taylor remainders are transported through the affine
normalization. The resulting row norms and remainder bounds give a
positive, contracting radial coordinate and a stable transverse residual.
-/

@[expose] public section

namespace AdaBoost

open Set
open scoped BigOperators

/-- A cone is specified by its positive radial coordinate and nonnegative
transverse size, which is absolute value for A and the sup norm for B. -/
def InSector {X : Type*} (x v : X → ℝ) (R ρ : ℝ) (s : X) : Prop :=
  0 < x s ∧ x s ≤ R ∧ 0 ≤ v s ∧ v s ≤ ρ * x s

structure ConeBounds where
  R : ℝ
  ρ : ℝ
  cLo : ℝ
  cHi : ℝ
  a : ℝ
  b : ℝ
  Kx : ℝ
  Kperp : ℝ

noncomputable def ConeBounds.m (D : ConeBounds) : ℝ := D.cLo - D.a * D.ρ - D.Kx * D.R
noncomputable def ConeBounds.M (D : ConeBounds) : ℝ := D.cHi + D.a * D.ρ + D.Kx * D.R
noncomputable def ConeBounds.α (D : ConeBounds) : ℝ := D.b / D.m
noncomputable def ConeBounds.β (D : ConeBounds) : ℝ := D.Kperp / D.m
noncomputable def ConeBounds.Γ (D : ConeBounds) : ℝ := D.a / D.cLo
noncomputable def ConeBounds.Δ (D : ConeBounds) : ℝ := D.Kx / D.cLo

/-- The scalar consequences of the normalized block-triangular derivative and
the two quadratic remainder bounds, with the numerical sector conditions. -/
structure TaylorCertificate {X : Type*} (D : ConeBounds) (advance : X → X)
    (x v : X → ℝ) (c : ℝ) : Prop where
  cLo_pos : 0 < D.cLo
  cLo_le : D.cLo ≤ c
  c_le_cHi : c ≤ D.cHi
  c_lt_one : c < 1
  a_nonneg : 0 ≤ D.a
  b_nonneg : 0 ≤ D.b
  Kx_nonneg : 0 ≤ D.Kx
  Kperp_nonneg : 0 ≤ D.Kperp
  m_pos : 0 < D.m
  M_lt_one : D.M < 1
  alpha_lt_one : D.α < 1
  aperture_bound : D.α * D.ρ + D.β * D.R ≤ D.ρ
  radial : ∀ s, InSector x v D.R D.ρ s →
    |x (advance s) - c * x s| ≤ D.a * v s + D.Kx * (x s)^2
  transverse : ∀ s, InSector x v D.R D.ρ s →
    0 ≤ v (advance s) ∧ v (advance s) ≤ D.b * v s + D.Kperp * (x s)^2

/-- One half-step preserves the cone and satisfies the three scalar inequalities
used in the logarithmic law. -/
theorem TaylorCertificate.step {X : Type*} {D : ConeBounds} {advance : X → X}
    {x v : X → ℝ} {c : ℝ} (cert : TaylorCertificate D advance x v c) {s : X}
    (hs : InSector x v D.R D.ρ s) :
    InSector x v D.R D.ρ (advance s) ∧
    (D.m ≤ x (advance s) / x s ∧ x (advance s) / x s ≤ D.M) ∧
    v (advance s) / x (advance s) ≤ D.α * (v s / x s) + D.β * x s ∧
    |x (advance s) / (c * x s) - 1| ≤ D.Γ * (v s / x s) + D.Δ * x s := by
  rcases hs with ⟨hx, hR, hv, hcone⟩
  have hs : InSector x v D.R D.ρ s := ⟨hx, hR, hv, hcone⟩
  have hτ := (div_le_iff₀ hx).2 hcone
  have hc := cert.cLo_pos.trans_le cert.cLo_le
  have hrad := cert.radial s hs
  obtain ⟨hv', htrans⟩ := cert.transverse s hs
  have hscaled : |x (advance s) / x s - c| ≤ D.a * (v s / x s) + D.Kx * x s := by
    rw [show x (advance s) / x s - c = (x (advance s) - c * x s) / x s by
      field_simp [hx.ne']]
    rw [abs_div, abs_of_pos hx]
    apply (div_le_iff₀ hx).2
    calc
      _ ≤ D.a * v s + D.Kx * (x s)^2 := hrad
      _ = (D.a * (v s / x s) + D.Kx * x s) * x s := by field_simp [hx.ne']
  have hbnd : |x (advance s) / x s - c| ≤ D.a * D.ρ + D.Kx * D.R :=
    hscaled.trans (add_le_add (mul_le_mul_of_nonneg_left hτ cert.a_nonneg)
      (mul_le_mul_of_nonneg_left hR cert.Kx_nonneg))
  have hrLo : D.m ≤ x (advance s) / x s := by
    unfold ConeBounds.m
    linarith [(abs_le.mp hbnd).1, cert.cLo_le]
  have hrHi : x (advance s) / x s ≤ D.M := by
    unfold ConeBounds.M
    linarith [(abs_le.mp hbnd).2, cert.c_le_cHi]
  have hmin := (le_div_iff₀ hx).1 hrLo
  have hx' := (mul_pos cert.m_pos hx).trans_le hmin
  have hxR' : x (advance s) ≤ D.R := by
    have hmax := (div_le_iff₀ hx).1 hrHi
    exact hmax.trans ((mul_le_of_le_one_left hx.le cert.M_lt_one.le).trans hR)
  have hTrans' : v (advance s) / x (advance s) ≤ D.α * (v s / x s) + D.β * x s := by
    calc
      _ ≤ (D.b * v s + D.Kperp * (x s)^2) / x (advance s) :=
        div_le_div_of_nonneg_right htrans hx'.le
      _ ≤ (D.b * v s + D.Kperp * (x s)^2) / (D.m * x s) :=
        div_le_div_of_nonneg_left
          (add_nonneg (mul_nonneg cert.b_nonneg hv) (mul_nonneg cert.Kperp_nonneg (sq_nonneg _)))
          (mul_pos cert.m_pos hx) hmin
      _ = D.α * (v s / x s) + D.β * x s := by
        unfold ConeBounds.α ConeBounds.β
        field_simp [cert.m_pos.ne', hx.ne']
  have hTransBound :
      D.α * (v s / x s) + D.β * x s ≤ D.ρ :=
    (add_le_add (mul_le_mul_of_nonneg_left hτ (div_nonneg cert.b_nonneg cert.m_pos.le))
      (mul_le_mul_of_nonneg_left hR (div_nonneg cert.Kperp_nonneg cert.m_pos.le))).trans
        cert.aperture_bound
  refine ⟨⟨hx', hxR', hv', (div_le_iff₀ hx').1 (hTrans'.trans hTransBound)⟩,
    ⟨hrLo, hrHi⟩, hTrans', ?_⟩
  rw [show x (advance s) / (c * x s) - 1 = (x (advance s) / x s - c) / c by
    field_simp [hx.ne', hc.ne']]
  rw [abs_div, abs_of_pos hc]
  calc
    _ ≤ (D.a * (v s / x s) + D.Kx * x s) / c := div_le_div_of_nonneg_right hscaled hc.le
    _ ≤ (D.a * (v s / x s) + D.Kx * x s) / D.cLo :=
      div_le_div_of_nonneg_left
        (add_nonneg (mul_nonneg cert.a_nonneg (div_nonneg hv hx.le))
          (mul_nonneg cert.Kx_nonneg hx.le)) cert.cLo_pos cert.cLo_le
    _ = D.Γ * (v s / x s) + D.Δ * x s := by
      unfold ConeBounds.Γ ConeBounds.Δ
      field_simp [cert.cLo_pos.ne']

/-- The invariant sector supplies the exact inputs for the abstract competition proof. -/
theorem TaylorCertificate.radialLaw {X : Type*} {D : ConeBounds} {advance : X → X}
    {x v : X → ℝ} {c : ℝ} (cert : TaylorCertificate D advance x v c) {s : X}
    (hs : InSector x v D.R D.ρ s) :
    RadialLaw (fun k => x (advance^[k] s)) c D.m D.M := by
  let u := fun k => advance^[k] s
  have hu (k : ℕ) : u (k+1) = advance (u k) := Function.iterate_succ_apply' _ _ _
  have hmem (k : ℕ) : InSector x v D.R D.ρ (u k) := by
    induction k with
    | zero => exact hs
    | succ k ih => rw [hu k]; exact (cert.step ih).1
  refine ⟨fun k => (hmem k).1, cert.cLo_pos.trans_le cert.cLo_le, cert.c_lt_one,
    cert.m_pos, cert.M_lt_one, fun k => ?_, ?_⟩
  · change D.m ≤ x (u (k+1)) / x (u k) ∧ x (u (k+1)) / x (u k) ≤ D.M
    rw [hu k]
    exact (cert.step (hmem k)).2.1
  · let τ := fun k => v (u k) / x (u k)
    let ε := fun k => x (u (k+1)) / (c * x (u k)) - 1
    refine ⟨τ, ε, D.α, D.β, D.Γ, D.Δ, fun k => div_nonneg (hmem k).2.2.1 (hmem k).1.le,
      cert.alpha_lt_one, div_nonneg cert.Kperp_nonneg cert.m_pos.le,
      div_nonneg cert.a_nonneg cert.cLo_pos.le, div_nonneg cert.Kx_nonneg cert.cLo_pos.le,
      ?_, ?_, ?_⟩
    · intro k
      dsimp [τ]
      rw [hu k]
      exact (cert.step (hmem k)).2.2.1
    · intro k
      change x (u (k+1)) = c * x (u k) * (1 + ε k)
      dsimp [ε]
      have hc := cert.cLo_pos.trans_le cert.cLo_le
      field_simp [hc.ne', (hmem k).1.ne']
      ring
    · intro k
      dsimp [τ, ε]
      rw [hu k]
      exact (cert.step (hmem k)).2.2.2

/-- The physical A-cone is contained in the derivative box. -/
theorem cone_box_A {x t R ρ θ θHi : ℝ}
    (hx : 0 ≤ x) (hR : x ≤ R) (hρ : 0 ≤ ρ) (ht : |t| ≤ ρ*x)
    (hθ : ρ ≤ θ) (hθHi : θ ≤ θHi) :
    0 ≤ θ*x+t ∧ θ*x+t ≤ (θHi+ρ)*R := by
  have hwidth : 0 ≤ θHi+ρ := by linarith
  constructor
  · nlinarith [(abs_le.mp ht).1, mul_nonneg (sub_nonneg.mpr hθ) hx]
  · nlinarith [(abs_le.mp ht).2, mul_nonneg (sub_nonneg.mpr hθHi) hx,
      mul_nonneg (sub_nonneg.mpr hR) hwidth]

/-- The (3ρ/2) allowance comes from adding the two transverse residual bounds. -/
theorem cone_box_B {x t z R ρ θ0 χ θHi χHi : ℝ}
    (hx : 0 ≤ x) (hR : x ≤ R) (hρ : 0 ≤ ρ) (hres : max |t| |z| ≤ ρ*x)
    (hθ : 3*ρ/2 ≤ θ0) (hχ : ρ ≤ χ) (hθHi : θ0 ≤ θHi) (hχHi : χ ≤ χHi) :
    (0 ≤ θ0*x+t-z/2 ∧ θ0*x+t-z/2 ≤ (θHi+3*ρ/2)*R) ∧
    (0 ≤ χ*x+z ∧ χ*x+z ≤ (χHi+ρ)*R) := by
  have ht := abs_le.mp ((le_max_left |t| |z|).trans hres)
  have hz' := (le_max_right |t| |z|).trans hres
  have hz := abs_le.mp hz'
  have hwidth : 0 ≤ θHi+3*ρ/2 := by linarith
  refine ⟨⟨?_, ?_⟩, cone_box_A hx hR hρ hz' hχ hχHi⟩
  · nlinarith [ht.1, hz.2, mul_nonneg (sub_nonneg.mpr hθ) hx]
  · nlinarith [ht.2, hz.1, mul_nonneg (sub_nonneg.mpr hθHi) hx,
      mul_nonneg (sub_nonneg.mpr hR) hwidth]

/-- The A affine normalization changes the transverse remainder by (theta times the radial error). -/
theorem normalized_error_A {ep ed θ θHi Kp Kd x : ℝ}
    (hep : |ep| ≤ Kp*x^2) (hed : |ed| ≤ Kd*x^2) (hθ : |θ| ≤ θHi) :
    |-ed - θ*ep| ≤ (Kd+θHi*Kp)*x^2 := by
  have hm := mul_le_mul hθ hep (abs_nonneg _) ((abs_nonneg _).trans hθ)
  calc
    |-ed - θ*ep| ≤ |ed| + |θ| * |ep| := by
      simpa only [abs_neg, abs_mul] using abs_sub (-ed) (θ*ep)
    _ ≤ (Kd+θHi*Kp)*x^2 := by nlinarith only [hed, hm]

/-- The B normalization adds (e_e/2) to the reflected coordinate before
subtracting the dominant-direction component. -/
theorem normalized_error_B {ep ed ee η χ ηHi χHi Kp Kd Ke x : ℝ}
    (hep : |ep| ≤ Kp*x^2) (hed : |ed| ≤ Kd*x^2) (hee : |ee| ≤ Ke*x^2)
    (hη : |η| ≤ ηHi) (hχ : |χ| ≤ χHi) :
    |-(ed+ee/2) - η*ep| ≤ (Kd+Ke/2+ηHi*Kp)*x^2 ∧
    |ee - χ*ep| ≤ (Ke+χHi*Kp)*x^2 := by
  have hmη := mul_le_mul hη hep (abs_nonneg _) ((abs_nonneg _).trans hη)
  have hmχ := mul_le_mul hχ hep (abs_nonneg _) ((abs_nonneg _).trans hχ)
  constructor
  · calc
      |-(ed+ee/2) - η*ep| ≤ |ed+ee/2| + |η| * |ep| := by
        simpa only [abs_neg, abs_mul] using abs_sub (-(ed+ee/2)) (η*ep)
      _ ≤ |ed| + |ee|/2 + |η| * |ep| := by
        have h := abs_add_le ed (ee/2)
        rw [abs_div, abs_of_pos (by norm_num : (0:ℝ) < 2)] at h
        linarith
      _ ≤ (Kd+Ke/2+ηHi*Kp)*x^2 := by nlinarith only [hed, hee, hmη]
  · calc
      |ee - χ*ep| ≤ |ee| + |χ| * |ep| := by
        simpa only [abs_mul] using abs_sub ee (χ*ep)
      _ ≤ (Ke+χHi*Kp)*x^2 := by nlinarith only [hee, hmχ]

/-- Absolute row sums bound a linear coordinate on a sup-norm ball. -/
theorem abs_row_apply_le {ι : Type*} [Fintype ι] (row u : ι → ℝ) {v K : ℝ}
    (hu : ∀ i, |u i| ≤ v) (hrow : (∑ i, |row i|) ≤ K) (hv : 0 ≤ v) :
    |∑ i, row i * u i| ≤ K * v := by
  calc
    _ ≤ ∑ i, |row i * u i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, |row i| * v := by
      apply Finset.sum_le_sum
      intro i hi
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hu i) (abs_nonneg _)
    _ = (∑ i, |row i|) * v := (Finset.sum_mul _ _ _).symm
    _ ≤ K * v := mul_le_mul_of_nonneg_right hrow hv

/-- Componentwise Hessian enclosures give the quadratic-form bound along a ray. -/
theorem ray_hessian_bound {ι : Type*} [Fintype ι]
    (H upper : ι → ι → ℝ) (u h : ι → ℝ) {x : ℝ}
    (hH : ∀ i j, |H i j| ≤ upper i j) (hu : ∀ i, |u i| ≤ h i*x) :
    |∑ i, ∑ j, u i * H i j * u j| ≤ (∑ i, ∑ j, upper i j*h i*h j)*x^2 := by
  have hterm (i j : ι) : |u i * H i j * u j| ≤ (upper i j*h i*h j)*x^2 := by
    rw [abs_mul, abs_mul]
    calc
      |u i| * |H i j| * |u j| ≤ (h i*x) * upper i j * (h j*x) :=
        mul_le_mul (mul_le_mul (hu i) (hH i j) (abs_nonneg _) ((abs_nonneg _).trans (hu i)))
          (hu j) (abs_nonneg _) (mul_nonneg ((abs_nonneg _).trans (hu i)) ((abs_nonneg _).trans (hH i j)))
      _ = _ := by ring
  calc
    _ ≤ ∑ i, |∑ j, u i * H i j * u j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, ∑ j, |u i * H i j * u j| := Finset.sum_le_sum fun _ _ => Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, ∑ j, (upper i j*h i*h j)*x^2 := Finset.sum_le_sum fun i _ =>
      Finset.sum_le_sum fun j _ => hterm i j
    _ = _ := by simp only [Finset.sum_mul]

/-- The Lagrange remainder on the ray parameter interval ([0,1]) contributes
the factor (1/2) used in the componentwise Hessian remainder constants. -/
theorem unit_segment_taylor_bound {f : ℝ → ℝ} {d H : ℝ}
    (hf : ContDiffOn ℝ 2 f (uIcc 0 1))
    (hd : HasDerivWithinAt f d (uIcc 0 1) 0)
    (hH : ∀ s ∈ uIoo (0:ℝ) 1, |iteratedDeriv 2 f s| ≤ H) :
    |f 1 - f 0 - d| ≤ H/2 := by
  have h01 : (0:ℝ) ≠ 1 := by norm_num
  obtain ⟨s, hs, he⟩ := taylor_mean_remainder_lagrange_iteratedDeriv (n := 1) h01 hf
  have huniq : UniqueDiffWithinAt ℝ (uIcc (0:ℝ) 1) 0 :=
    uniqueDiffOn_uIcc h01 _ left_mem_uIcc
  have hderiv := hd.derivWithin huniq
  have hTaylor : taylorWithinEval f 1 (uIcc 0 1) 0 1 = f 0 + d := by
    rw [show (1:ℕ) = 0+1 by rfl, taylorWithinEval_succ]
    simp only [taylor_within_zero_eval]
    norm_num
    simpa using hderiv
  rw [hTaylor] at he
  norm_num [Nat.factorial] at he
  rw [sub_sub, he, abs_div, abs_of_pos (by norm_num : (0:ℝ) < 2)]
  exact div_le_div_of_nonneg_right (hH s hs) (by norm_num)

end AdaBoost
