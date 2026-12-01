module

public import AdaBoost.Cycle
public import AdaBoost.LogLaw

/-!
# From local contraction estimates to nonconvergence

At burst boundaries the active gadget advances and the other gadget is held fixed.
A scalar phase observation of the full trajectory suffices to rule out a finite cycle.
-/

@[expose] public section

namespace AdaBoost

open Filter Topology

/-- A gadget's own clock advances exactly on its wins. -/
theorem frozen_coordinate_iterate {X : Type*} {state : ℕ → X}
    (advance : X → X) (winner : ℕ → Bool)
    (hstep : ∀ n, state (n + 1) = if winner n then advance (state n) else state n)
    (n : ℕ) : state n = advance^[winCount winner n] (state 0) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    by_cases h : winner n = true
    · rw [hstep n, ite_eq_left h, ih, winCount]
      simp [h, Function.iterate_succ_apply']
    · rw [hstep n, ite_eq_right h, ih, winCount]
      simp [h]

/-- Local estimates for a positive radial sequence in one gadget's own clock. -/
structure RadialLaw (x : ℕ → ℝ) (c m M : ℝ) : Prop where
  positive : ∀ k, 0 < x k
  rate_pos : 0 < c
  rate_lt_one : c < 1
  min_pos : 0 < m
  max_lt_one : M < 1
  ratio : ∀ k, m ≤ x (k+1) / x k ∧ x (k+1) / x k ≤ M
  perturbations : ∃ τ ε : ℕ → ℝ, ∃ α β Γ Δ : ℝ,
    (∀ k, 0 ≤ τ k) ∧ α < 1 ∧ 0 ≤ β ∧ 0 ≤ Γ ∧ 0 ≤ Δ ∧
    (∀ k, τ (k+1) ≤ α * τ k + β * x k) ∧
    (∀ k, x (k+1) = c * x k * (1 + ε k)) ∧
    (∀ k, |ε k| ≤ Γ * τ k + Δ * x k)

/-- Widen the checked interval of contraction factors. -/
theorem RadialLaw.weaken {x : ℕ → ℝ} {c m M m' M' : ℝ} (law : RadialLaw x c m M)
    (hm' : 0 < m') (hM' : M' < 1) (hm : m' ≤ m) (hM : M ≤ M') :
    RadialLaw x c m' M' :=
  { law with min_pos := hm', max_lt_one := hM', ratio := fun k =>
      ⟨hm.trans (law.ratio k).1, (law.ratio k).2.trans hM⟩ }

theorem RadialLaw.log_bound {x : ℕ → ℝ} {c m M : ℝ} (law : RadialLaw x c m M) :
    ∃ K : ℝ, ∀ k : ℕ, |Real.log (x k) - k * Real.log c| ≤ K := by
  obtain ⟨τ, ε, α, β, Γ, Δ, hτ, hα, hβ, hΓ, hΔ, htrans, hrad, herr⟩ := law.perturbations
  exact (local_logarithmic_law law.positive hτ law.rate_pos law.max_lt_one hα hβ hΓ hΔ
    (fun k => (law.ratio k).2) htrans hrad herr).2

theorem RadialLaw.tendsto_zero {x : ℕ → ℝ} {c m M : ℝ} (law : RadialLaw x c m M) :
    Tendsto x atTop (𝓝 0) :=
  (summable_of_contracting law.positive law.max_lt_one (fun k => (law.ratio k).2)).tendsto_atTop_zero

/-- The complete analytic implication from two local estimates and a separated phase observation.
The winner conditions allow either outcome on equality, including choices depending on the past.
-/
theorem contracting_competition_no_cycle {winner phase : ℕ → Bool} {a b measurement : ℕ → ℝ}
    {target : Bool → ℝ} {cA cB mA MA mB MB L U errorBound : ℝ} {entry stride : ℕ}
    (lawA : RadialLaw a cA mA MA) (lawB : RadialLaw b cB mB MB)
    (hL : 0 < L) (hLU : L ≤ U)
    (hselectA : ∀ n, winner n = true → L ≤ burstRatio winner a b n)
    (hselectB : ∀ n, winner n = false → burstRatio winner a b n ≤ U)
    (hirr : Irrational (Real.log cA / Real.log cB))
    (hstride : 0 < stride) (hsep : target true ≠ target false)
    (herror : ∀ n,
      |measurement (entry + stride * n) - target (phase n)| ≤ errorBound * a (winCount winner n))
    (htoggle : ∀ n, winner n = decide (phase (n+1) ≠ phase n)) :
    ¬ (∃ d : ℕ, 0 < d ∧ ∃ v : ℕ → ℝ, ∀ r < d,
      Tendsto (fun k : ℕ => measurement (k * d + r)) atTop (𝓝 (v r))) := by
  have hℓA := Real.log_neg lawA.rate_pos lawA.rate_lt_one
  have hℓB := Real.log_neg lawB.rate_pos lawB.rate_lt_one
  have hBand := competition_ratio_bounded lawA.positive lawB.positive lawA.min_pos lawB.min_pos
    lawA.max_lt_one lawB.max_lt_one hL hLU lawA.ratio lawB.ratio hselectA hselectB
  obtain ⟨C, hC⟩ := competition_frequency lawA.positive lawB.positive hℓA hℓB hBand
    lawA.log_bound lawB.log_bound
  have hA := (competition_counts_diverge hℓA hℓB hC).1
  have hrate := (lawA.tendsto_zero.comp hA).const_mul errorBound
  have hnorm : Tendsto (fun n => |measurement (entry + stride*n) - target (phase n)|) atTop (𝓝 0) :=
    squeeze_zero (fun _ => abs_nonneg _) herror (by simpa using hrate)
  have herr : Tendsto (fun n => measurement (entry + stride*n) - target (phase n)) atTop (𝓝 0) := by
    apply tendsto_zero_iff_norm_tendsto_zero.2
    simpa only [Real.norm_eq_abs] using hnorm
  intro hcycle
  have hper := phasewiseCycle_eventuallyPeriodic_winner hstride hsep herr hcycle htoggle
  exact rational_of_periodic_winner hC hper (competitionFrequency_irrational hℓA hℓB hirr)

end AdaBoost
