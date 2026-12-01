module

public import AdaBoost.Competition
import Mathlib.Tactic.Choose

/-!
# Recovering an eventual period from a measured phase

Only one continuous marginal of the full weight vector is needed for the
nonconvergence argument. At burst boundaries it distinguishes the two phases.
-/

@[expose] public section

namespace AdaBoost

open Filter Topology

private theorem tendsto_affine_nat (a b : ℕ) (hb : 0 < b) :
    Tendsto (fun k : ℕ => a + k * b) atTop atTop := by
  apply tendsto_atTop.mpr
  intro n
  filter_upwards [eventually_ge_atTop n] with k hk
  have hkb : k ≤ k * b := by
    simpa using Nat.mul_le_mul_left k hb
  omega

private theorem phase_stabilizes {x : ℕ → ℝ} {phase : ℕ → Bool} {target : Bool → ℝ} {y : ℝ}
    (hsep : target true ≠ target false) (hx : Tendsto x atTop (𝓝 y))
    (herr : Tendsto (fun k => x k - target (phase k)) atTop (𝓝 0)) :
    ∃ c : Bool, ∀ᶠ k in atTop, phase k = c := by
  have hsub : Tendsto (fun k => target (phase k)) atTop (𝓝 y) := by
    convert hx.sub herr using 1
    · ext k
      ring
    · simp
  by_cases h : target true = y
  · have hn : target false ≠ y := by intro hy; exact hsep (h.trans hy.symm)
    refine ⟨true, ?_⟩
    have he := Metric.tendsto_nhds.1 hsub |target false - y| (abs_pos.mpr (sub_ne_zero.mpr hn))
    filter_upwards [he] with k hk
    cases hphase : phase k
    · simp [hphase, Real.dist_eq] at hk
    · rfl
  · refine ⟨false, ?_⟩
    have he := Metric.tendsto_nhds.1 hsub |target true - y| (abs_pos.mpr (sub_ne_zero.mpr h))
    filter_upwards [he] with k hk
    cases hphase : phase k
    · rfl
    · simp [hphase, Real.dist_eq] at hk

/-- A phasewise finite cycle forces an eventual period in the observed phase.
The observation at time `entry + stride*n` tends to one of two values determined by the phase.
-/
theorem phasewiseCycle_eventuallyPeriodic_phase {measurement : ℕ → ℝ} {phase : ℕ → Bool}
    {target : Bool → ℝ} {entry stride : ℕ} (hstride : 0 < stride)
    (hsep : target true ≠ target false)
    (herr : Tendsto (fun n => measurement (entry + stride * n) - target (phase n)) atTop (𝓝 0))
    (hcycle : ∃ d : ℕ, 0 < d ∧ ∃ v : ℕ → ℝ, ∀ r < d,
      Tendsto (fun k : ℕ => measurement (k * d + r)) atTop (𝓝 (v r))) :
    EventuallyPeriodic phase := by
  obtain ⟨d, hd, v, hcycle⟩ := hcycle
  have hres (r : Fin d) : ∃ c : Bool, ∃ K : ℕ, ∀ k ≥ K, phase ((r : ℕ) + k*d) = c := by
    let offset := entry + stride * r
    let remainder := offset % d
    let quotient := offset / d
    have heq (k : ℕ) :
        entry + stride * ((r : ℕ) + k*d) = (quotient + k * stride) * d + remainder := by
      have hqr : quotient * d + remainder = offset := by
        dsimp [quotient, remainder]
        simpa [Nat.mul_comm, Nat.add_comm] using (Nat.mod_add_div offset d)
      dsimp only [offset] at hqr
      calc
        entry + stride * ((r : ℕ) + k*d) = (entry + stride * (r : ℕ)) + ((k * stride) * d) := by ring
        _ = (quotient * d + remainder) + ((k * stride) * d) := by rw [hqr]
        _ = (quotient + k * stride) * d + remainder := by ring
    have hx : Tendsto (fun k : ℕ => measurement (entry + stride * ((r : ℕ) + k*d)))
        atTop (𝓝 (v remainder)) := by
      simp only [heq]
      exact (hcycle remainder (Nat.mod_lt _ hd)).comp (tendsto_affine_nat quotient stride hstride)
    have he := herr.comp (tendsto_affine_nat r d hd)
    obtain ⟨c, hc⟩ := phase_stabilizes hsep hx he
    obtain ⟨K, hK⟩ := eventually_atTop.1 hc
    exact ⟨c, K, hK⟩
  choose c K hK using hres
  let N := Finset.univ.sup K
  refine ⟨N * d, d, hd, ?_⟩
  intro n hn
  let r : Fin d := ⟨n % d, Nat.mod_lt _ hd⟩
  let q := n / d
  have hN : N ≤ q := (Nat.le_div_iff_mul_le hd).2 hn
  have hKr : K r ≤ N := Finset.le_sup (Finset.mem_univ r)
  have hq : K r ≤ q := hKr.trans hN
  have horig : (r : ℕ) + q * d = n := by
    dsimp [r, q]
    rw [Nat.mul_comm]
    exact Nat.mod_add_div n d
  calc
    phase (n + d) = phase ((r : ℕ) + (q+1) * d) := by rw [Nat.succ_mul, ← Nat.add_assoc, horig]
    _ = c r := hK r (q+1) (hq.trans (Nat.le_succ _))
    _ = phase ((r : ℕ) + q * d) := (hK r q hq).symm
    _ = phase n := by rw [horig]

/-- The winning gadget is determined by whether the phase toggled. -/
theorem phasewiseCycle_eventuallyPeriodic_winner {measurement : ℕ → ℝ}
    {phase winner : ℕ → Bool} {target : Bool → ℝ} {entry stride : ℕ} (hstride : 0 < stride)
    (hsep : target true ≠ target false)
    (herr : Tendsto (fun n => measurement (entry + stride * n) - target (phase n)) atTop (𝓝 0))
    (hcycle : ∃ d : ℕ, 0 < d ∧ ∃ v : ℕ → ℝ, ∀ r < d,
      Tendsto (fun k : ℕ => measurement (k * d + r)) atTop (𝓝 (v r)))
    (htoggle : ∀ n, winner n = decide (phase (n+1) ≠ phase n)) :
    EventuallyPeriodic winner := by
  obtain ⟨N, d, hd, hper⟩ := phasewiseCycle_eventuallyPeriodic_phase hstride hsep herr hcycle
  refine ⟨N, d, hd, ?_⟩
  intro n hn
  rw [htoggle (n+d), htoggle n, hper n hn]
  rw [show n + d + 1 = n + 1 + d by omega, hper (n+1) (by omega)]

end AdaBoost
