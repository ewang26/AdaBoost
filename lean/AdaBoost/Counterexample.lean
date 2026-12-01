import AdaBoost.BurstTail
import AdaBoost.Duplication

/-!
The final reduction to the 2,500-row counterexample. The `BurstRealization`
interface explicitly states the remaining concrete certification burden for
the compact trajectories.
-/

open Filter
open scoped Topology

namespace AdaBoost

/-- The phasewise cycle definition is preserved by any continuous observation. -/
theorem finiteCycle_observation {I : Type*} {states : ℕ → I → ℝ} {f : (I → ℝ) → ℝ}
    (hf : Continuous f) (hc : FiniteCycle states) :
    ∃ d : ℕ, 0 < d ∧ ∃ v : ℕ → ℝ, ∀ r < d,
      Tendsto (fun k : ℕ => f (states (k * d + r))) atTop (𝓝 (v r)) := by
  obtain ⟨d, hd, v, hlim⟩ := hc
  refine ⟨d, hd, fun r => if hr : r < d then f (v ⟨r, hr⟩) else 0, ?_⟩
  intro r hr
  change Tendsto (fun k : ℕ => f (states (k * d + r))) atTop
    (𝓝 (if h : r < d then f (v ⟨r, h⟩) else 0))
  rw [dif_pos hr]
  have hs : Tendsto (fun k : ℕ => states (k * d + r)) atTop (𝓝 (v ⟨r, hr⟩)) :=
    hlim ⟨r, hr⟩
  exact (hf.continuousAt (x := v ⟨r, hr⟩)).tendsto.comp hs

/-- The fourth A-marginal coordinate is the scalar used to distinguish the
two phases in the published proof. -/
def phaseObservation (w : CompactRow → ℝ) : ℝ := marginalA w 3

theorem continuous_phaseObservation : Continuous phaseObservation := by
  unfold phaseObservation marginalA
  fun_prop

/-- Verification data for the infinite tail of a compact trajectory.
The comparison fields allow either winner when the two radial coordinates
are equal, as required for arbitrary maximizing tie rules. -/
structure BurstRealization (states : ℕ → CompactRow → ℝ) where
  winner : ℕ → Bool
  phase : ℕ → Bool
  radialA : ℕ → ℝ
  radialB : ℕ → ℝ
  cA : ℝ
  cB : ℝ
  lawA : RadialLaw radialA cA (3 / 10) (1 / 2)
  lawB : RadialLaw radialB cB (3 / 10) (1 / 2)
  selectA : ∀ n, winner n = true → 1 ≤ burstRatio winner radialA radialB n
  selectB : ∀ n, winner n = false → burstRatio winner radialA radialB n ≤ 1
  irrational : Irrational (Real.log cA / Real.log cB)
  target : Bool → ℝ
  separated : target true ≠ target false
  observationBound : ℝ
  observation : ∀ n, |phaseObservation (states (140 + 5 * n)) - target (phase n)| ≤
    observationBound * radialA (winCount winner n)
  toggle : ∀ n, winner n = decide (phase (n + 1) ≠ phase n)

theorem BurstRealization.noFiniteCycle {states : ℕ → CompactRow → ℝ}
    (h : BurstRealization states) : ¬FiniteCycle states := by
  intro hcycle
  apply contracting_competition_no_cycle (L := 1) (U := 1) (entry := 140) (stride := 5)
    (measurement := phaseObservation ∘ states) (errorBound := h.observationBound)
    h.lawA h.lawB (by norm_num) le_rfl
    h.selectA h.selectB h.irrational (by norm_num) h.separated h.observation h.toggle
  exact finiteCycle_observation continuous_phaseObservation hcycle

/-- Property of the explicit uniform matrix, quantified over every maximizing
selection sequence. -/
def UniformStartNoncycling {J : Type*} (M : Fin 2500 → J → ℝ) : Prop :=
  ∀ w j, w 0 = uniform (Fin 2500) → Trajectory M w j → ¬FiniteCycle w

theorem uniformStartNoncycling_of_realization
    (h : ∀ w j, w 0 = start → Trajectory M0 w j → Nonempty (BurstRealization w)) :
    UniformStartNoncycling counterexampleMatrix :=
  fun _ _ h0 ht => noncycling_counterexampleMatrix_of_compact
    (fun w j hstart htr => (h w j hstart htr).elim BurstRealization.noFiniteCycle) h0 ht

theorem uniformStartNoncycling_augmented_of_realization
    (h : ∀ w j, w 0 = start → Trajectory (augment M0) w j → Nonempty (BurstRealization w)) :
    UniformStartNoncycling augmentedCounterexampleMatrix :=
  fun _ _ h0 ht => noncycling_augmentedCounterexampleMatrix_of_compact
    (fun w j hstart htr => (h w j hstart htr).elim BurstRealization.noFiniteCycle) h0 ht

end AdaBoost
