import AdaBoost.EntryStability
import AdaBoost.CertifiedTail

/-! A strict finite entry calculation gives an open neighborhood of product starts. -/

open Filter
open scoped Topology

namespace AdaBoost.CertifiedTail

open ConcretePrefix Entry Algebra

noncomputable section

abbrev ProductStart := (Fin 4 → ℝ) × (Fin 5 → ℝ)

def endpointA (w : CompactRow → ℝ) : ChartA :=
  (1 - marginalA w 1, marginalA w 3)

def endpointB (w : CompactRow → ℝ) : ChartB :=
  (1 - marginalB w 1, marginalB w 3, marginalB w 4)

def StrictSectors (D : Estimates) (w : CompactRow → ℝ) : Prop :=
  0 < radialA (endpointA w) ∧ radialA (endpointA w) < D.A.R ∧
  resA D.θA (endpointA w) < D.A.ρ * radialA (endpointA w) ∧
  0 < radialB (endpointB w) ∧ radialB (endpointB w) < D.B.R ∧
  resB D.ηB D.χB (endpointB w) < D.B.ρ * radialB (endpointB w)

theorem StrictSectors.sectors {D : Estimates} {w : CompactRow → ℝ} (h : StrictSectors D w) :
    SectorA D (endpointA w) ∧ SectorB D (endpointB w) :=
  ⟨⟨h.1, h.2.1.le, abs_nonneg _, h.2.2.1.le⟩,
    ⟨h.2.2.2.1, h.2.2.2.2.1.le, (abs_nonneg _).trans (le_max_left _ _),
      h.2.2.2.2.2.le⟩⟩

theorem StrictSectors.eventually {D : Estimates} {w : CompactRow → ℝ} (h : StrictSectors D w) :
    ∀ᶠ w' in 𝓝 w, StrictSectors D w' := by
  have ha : Continuous (fun z => radialA (endpointA z)) := by
    unfold radialA endpointA marginalA
    fun_prop
  have hb : Continuous (fun z => radialB (endpointB z)) := by
    unfold radialB endpointB marginalB
    fun_prop
  have hta : Continuous (fun z => resA D.θA (endpointA z)) := by
    unfold resA radialA endpointA marginalA
    fun_prop
  have htb : Continuous (fun z => resB D.ηB D.χB (endpointB z)) := by
    unfold resB radialB endpointB marginalB
    fun_prop
  obtain ⟨ha0, haR, haρ, hb0, hbR, hbρ⟩ := h
  filter_upwards [continuousAt_const.eventually_lt ha.continuousAt ha0,
    ha.continuousAt.eventually_lt continuousAt_const haR,
    hta.continuousAt.eventually_lt (continuous_const.mul ha).continuousAt haρ,
    continuousAt_const.eventually_lt hb.continuousAt hb0,
    hb.continuousAt.eventually_lt continuousAt_const hbR,
    htb.continuousAt.eventually_lt (continuous_const.mul hb).continuousAt hbρ]
      with z ha0' haR' haρ' hb0' hbR' hbρ'
  exact ⟨ha0', haR', haρ', hb0', hbR', hbρ'⟩

private theorem strict_residual_radius {x y θ : ℝ} (hx : 0 < x)
    (hlo : -(1 / 1000 : ℝ) < y / x - θ) (hhi : y / x - θ < 1 / 1000) :
    |y - θ * x| < (1 / 1000) * x := by
  have hl := (lt_div_iff₀ hx).1 (show θ - 1 / 1000 < y / x by linarith)
  have hh := (div_lt_iff₀ hx).1 (show y / x < θ + 1 / 1000 by linarith)
  apply abs_lt.mpr
  constructor <;> linarith

theorem strict_sectors_at_entry (D : Estimates) {w : ℕ → CompactRow → ℝ} {j : ℕ → Column}
    (tr : Trajectory (augment M0) w j) (hstart : w 0 = start) :
    StrictSectors D (w 140) := by
  have H := endpoint_bounds tr hstart D.theta D.eta D.chi
  dsimp only at H
  obtain ⟨ha₀, ha₁, hb₀, hb₁, hta₀, hta₁, htb₀, htb₁, hzb₀, hzb₁⟩ := H
  simp only [StrictSectors, endpointA, endpointB, resA, resB, radialA, radialB,
    D.radiusA, D.radiusB, D.apertureA, D.apertureB]
  have hhalf : marginalB (w 140) 4 * (1 / 2) = marginalB (w 140) 4 / 2 := by ring
  rw [hhalf] at htb₀ htb₁
  have hxA : 0 < 1 - marginalA (w 140) 1 - cycleP := by linarith
  have hxB : 0 < 1 - marginalB (w 140) 1 - cycleP := by linarith
  refine ⟨hxA, by linarith, strict_residual_radius hxA (by linarith) (by linarith),
    hxB, by linarith, max_lt ?_ ?_⟩
  · exact strict_residual_radius hxB (by linarith) (by linarith)
  · exact strict_residual_radius hxB (by linarith) (by linarith)

/-- Every trajectory in a suitable neighborhood of the nominal product start
is noncycling whenever its initial factors are positive probability vectors.
The conclusion covers both the original and negation-closed column sets. -/
def NoncyclingProductStart (ab : ProductStart) : Prop :=
  Distribution ab.1 → Distribution ab.2 → Positive ab.1 → Positive ab.2 →
    (∀ w j, w 0 = product ab.1 ab.2 → Trajectory M0 w j → ¬FiniteCycle w) ∧
    (∀ w j, w 0 = product ab.1 ab.2 → Trajectory (augment M0) w j → ¬FiniteCycle w)

theorem eventually_noncycling_product_start (D : Estimates) :
    ∀ᶠ ab in 𝓝 (a0, b0), NoncyclingProductStart ab := by
  obtain ⟨w₀, j₀, h₀, tr₀⟩ := exists_trajectory (signMatrix_augment signMatrix_M0)
    (mixedColumns_augment mixedColumns_M0) distribution_start positive_start
  have hnominal := strict_sectors_at_entry D tr₀ h₀
  rw [strict_augmented_trajectory_entry strict_word_augmented tr₀ h₀] at hnominal
  filter_upwards [nearby_product_entry hnominal.eventually] with ab hclose
  intro ha hb hpa hpb
  obtain ⟨hword, hsector⟩ := hclose
  have haugmented {w : ℕ → CompactRow → ℝ} {j : ℕ → Column}
      (hinit : w 0 = product ab.1 ab.2) (tr : Trajectory (augment M0) w j) :=
    endpoint_chart_of_choices tr ha hb hinit (strict_augmented_trajectory_choices hword tr hinit)
  constructor
  · intro w j hinit tr
    obtain ⟨wa, ja, hinitA, trA⟩ := exists_trajectory (signMatrix_augment signMatrix_M0)
      (mixedColumns_augment mixedColumns_M0) (distribution_product ha hb) (positive_product hpa hpb)
    have hew := strict_original_trajectory_entry hword tr hinit
    have hea := strict_augmented_trajectory_entry hword trA hinitA
    have hchart := haugmented hinitA trA
    have hsector' : StrictSectors D (w 140) := hew.symm ▸ hsector
    dsimp only at hchart
    rw [hea, ← hew] at hchart
    obtain ⟨SA, SB⟩ := hsector'.sectors
    exact (realization_of_entry D (follows_original D tr) SA SB hchart).elim BurstRealization.noFiniteCycle
  · intro w j hinit tr
    have hsector' : StrictSectors D (w 140) :=
      (strict_augmented_trajectory_entry hword tr hinit).symm ▸ hsector
    obtain ⟨SA, SB⟩ := hsector'.sectors
    exact (realization_of_entry D (follows_augmented D tr) SA SB (haugmented hinit tr)).elim
      BurstRealization.noFiniteCycle

/-- An ambient open set yields the claimed open neighborhood in the relative
interior of the product of the two simplices. -/
theorem open_noncycling_product_start (D : Estimates) :
    ∃ U : Set ProductStart, IsOpen U ∧ (a0, b0) ∈ U ∧ ∀ ab ∈ U, NoncyclingProductStart ab := by
  obtain ⟨U, hU, ho, hm⟩ := mem_nhds_iff.mp (eventually_noncycling_product_start D)
  exact ⟨U, ho, hm, fun _ hab => hU hab⟩

end

end AdaBoost.CertifiedTail
