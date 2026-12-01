import AdaBoost.Entry
import AdaBoost.Cone
import AdaBoost.Counterexample
import AdaBoost.AlgebraBranch
import AdaBoost.BurstLock

/-!
The physical charts, the two local clocks, and the scalar phase observation
used by the tail of the compact AdaBoost trajectory.
-/

namespace AdaBoost.CertifiedTail

open AdaBoost Algebra Entry Locking ConcretePrefix

noncomputable section

abbrev ChartA := ℝ × ℝ
abbrev ChartB := ℝ × ℝ × ℝ

def advanceA (s : ChartA) : ChartA := swapA (branch0A s)
def advanceB (s : ChartB) : ChartB := swapB (branch0B s)

def radialA (s : ChartA) : ℝ := s.1 - cycleP
def radialB (s : ChartB) : ℝ := s.1 - cycleP

def resA (θ : ℝ) (s : ChartA) : ℝ := |s.2 - cycleD - θ * radialA s|

def resB (η χ : ℝ) (s : ChartB) : ℝ :=
  max |s.2.1 - cycleD + s.2.2 / 2 - η * radialB s| |s.2.2 - χ * radialB s|

/-- The exact spectral information and the normalized one-step error estimates.
The physical edge comparisons are checked separately in Locking.lean. -/
structure Estimates where
  θA : ℝ
  ηB : ℝ
  χB : ℝ
  cA : ℝ
  cB : ℝ
  A : ConeBounds
  B : ConeBounds
  theta : thetaABounds.Contains θA
  eta : etaBBounds.Contains ηB
  chi : chiBBounds.Contains χB
  radiusA : A.R = 1 / 100000
  radiusB : B.R = 1 / 100000
  apertureA : A.ρ = 1 / 1000
  apertureB : B.ρ = 1 / 1000
  certA : TaylorCertificate A advanceA radialA (resA θA) cA
  certB : TaylorCertificate B advanceB radialB (resB ηB χB) cB
  minA : 3 / 10 ≤ A.m
  minB : 3 / 10 ≤ B.m
  maxA : A.M ≤ 1 / 2
  maxB : B.M ≤ 1 / 2
  irrational : Irrational (Real.log cA / Real.log cB)

abbrev SectorA (D : Estimates) (s : ChartA) := InSector radialA (resA D.θA) D.A.R D.A.ρ s
abbrev SectorB (D : Estimates) (s : ChartB) := InSector radialB (resB D.ηB D.χB) D.B.R D.B.ρ s

def phaseAState (p : Bool) (s : ChartA) : Fin 4 → ℝ :=
  physicalA p (simplexA s.1 s.2)
def phaseBState (p : Bool) (s : ChartB) : Fin 5 → ℝ :=
  physicalB p (simplexB s.1 s.2.1 s.2.2)

theorem chartA_checks (D : Estimates) {s : ChartA} (h : SectorA D s) :
    pBox.Contains s.1 ∧ dBoxA.Contains s.2 ∧
    1 / 2 < s.1 ∧ s.1 < 1 ∧ 0 < s.2 ∧ s.2 < 1 / 2 := by
  obtain ⟨hx, hR, _, hres⟩ := h
  have hp := cycleP_enclosed
  have hd := cycleD_enclosed
  have hθ := D.theta
  norm_num [Interval.Contains, cyclePBounds, cycleDBounds, thetaABounds] at hp hd hθ
  rw [D.radiusA] at hR
  rw [D.apertureA] at hres
  have hb := cone_box_A hx.le hR (by norm_num)
    (show |s.2 - cycleD - D.θA * radialA s| ≤ 1 / 1000 * radialA s from hres)
    (by linarith [hθ.1] : 1 / 1000 ≤ D.θA) hθ.2
  unfold radialA at hx hR
  ring_nf at hb
  constructor
  · norm_num [pBox, Interval.Contains]
    constructor <;> linarith [hp.1, hp.2]
  constructor
  · norm_num [dBoxA, Interval.Contains]
    constructor <;> linarith [hd.1, hd.2, hb.1, hb.2]
  exact ⟨by linarith [hp.1], by linarith [hp.2], by linarith [hd.1, hb.1],
    by linarith [hd.2, hb.2]⟩

theorem chartB_checks (D : Estimates) {s : ChartB} (h : SectorB D s) :
    pBox.Contains s.1 ∧ dBoxB.Contains s.2.1 ∧ eBox.Contains s.2.2 ∧
    1 / 2 < s.1 ∧ s.1 < 1 ∧ 0 < s.2.1 ∧ 0 < s.2.2 ∧ s.2.1 + s.2.2 < 1 / 2 := by
  obtain ⟨hx, hR, _, hres⟩ := h
  have hp := cycleP_enclosed
  have hd := cycleD_enclosed
  have hη := D.eta
  have hχ := D.chi
  norm_num [Interval.Contains, cyclePBounds, cycleDBounds, etaBBounds, chiBBounds] at hp hd hη hχ
  rw [D.radiusB] at hR
  rw [D.apertureB] at hres
  have hθlo : 3 * (1 / 1000 : ℝ) / 2 ≤ D.ηB - D.χB / 2 := by linarith [hη.1, hχ.2]
  have hθhi : D.ηB - D.χB / 2 ≤ (0.198318122 : ℝ) := by linarith [hη.2, hχ.1]
  have hb := cone_box_B hx.le hR (by norm_num)
    (show max |s.2.1 - cycleD + s.2.2 / 2 - D.ηB * radialB s|
      |s.2.2 - D.χB * radialB s| ≤ 1 / 1000 * radialB s from hres)
    hθlo (by linarith [hχ.1]) hθhi hχ.2
  have he := (abs_le.mp ((le_max_right |s.2.1 - cycleD + s.2.2 / 2 - D.ηB * radialB s|
    |s.2.2 - D.χB * radialB s|).trans hres)).1
  have hepos : 0 < s.2.2 := by
    have h := mul_pos (by linarith [hχ.1] : 0 < D.χB - 1 / 1000) hx
    linarith
  unfold radialB at hx hR
  have hbd : 0 ≤ s.2.1 - cycleD ∧ s.2.1 - cycleD ≤
      (0.198318122 + 3 * (1 / 1000 : ℝ) / 2) * (1 / 100000) := by
    convert hb.1 using 1 <;> ring_nf
  have hbe : 0 ≤ s.2.2 ∧ s.2.2 ≤
      (1.01349888527878103 + 1 / 1000 : ℝ) * (1 / 100000) := by
    convert hb.2 using 1 <;> ring_nf
  constructor
  · norm_num [pBox, Interval.Contains]
    constructor <;> linarith [hp.1, hp.2]
  constructor
  · norm_num [dBoxB, Interval.Contains]
    constructor <;> linarith [hd.1, hd.2, hbd.1, hbd.2]
  constructor
  · norm_num [eBox, Interval.Contains]
    exact ⟨hepos.le, by linarith [hbe.2]⟩
  exact ⟨by linarith [hp.1], by linarith [hp.2], by linarith [hd.1, hbd.1], hepos,
    by linarith [hd.2, hbd.2, hbe.2]⟩

private theorem reflect_involutiveA (a : Fin 4 → ℝ) :
    (a ∘ reflectA) ∘ reflectA = a := by
  funext i
  simp [reflectA, Function.comp_def]

private theorem reflect_involutiveB (b : Fin 5 → ℝ) :
    (b ∘ reflectB) ∘ reflectB = b := by
  funext i
  simp [reflectB, Function.comp_def]

theorem physical_advanceA (D : Estimates) {s : ChartA} (h : SectorA D s) (p : Bool) :
    updateWord LA (phaseWord p) (phaseAState p s) = phaseAState (!p) (advanceA s) := by
  obtain ⟨_, _, hp, hp', hd, hd'⟩ := chartA_checks D h
  have branch := word0A_eq_branch s.1 s.2 hp hp' hd hd'
  cases p
  · simp only [phaseWord, Bool.false_eq_true, if_false, phaseAState, physicalA, Bool.not_false,
      if_true, advanceA, swapA]
    rw [branch, ← simplexA_reflect, reflect_involutiveA]
  · simp only [phaseWord, if_true, phaseAState, physicalA, Bool.not_true, Bool.false_eq_true,
      if_false, advanceA, swapA]
    have he := reflect_word_A (simplexA s.1 s.2 ∘ reflectA)
    rw [reflect_involutiveA, branch] at he
    have he' := congrArg (fun f => f ∘ reflectA) he
    rwa [reflect_involutiveA, simplexA_reflect, eq_comm] at he'

theorem physical_advanceB (D : Estimates) {s : ChartB} (h : SectorB D s) (p : Bool) :
    updateWord LB (phaseWord p) (phaseBState p s) = phaseBState (!p) (advanceB s) := by
  obtain ⟨_, _, _, hp, hp', hd, he, hde⟩ := chartB_checks D h
  have branch := word0B_eq_branch s.1 s.2.1 s.2.2 hp hp' hd he.le hde
  cases p
  · simp only [phaseWord, Bool.false_eq_true, if_false, phaseBState, physicalB, Bool.not_false,
      if_true, advanceB, swapB]
    rw [branch, ← simplexB_reflect, reflect_involutiveB]
  · simp only [phaseWord, if_true, phaseBState, physicalB, Bool.not_true, Bool.false_eq_true,
      if_false, advanceB, swapB]
    have he' := reflect_word_B (simplexB s.1 s.2.1 s.2.2 ∘ reflectB)
    rw [reflect_involutiveB, branch] at he'
    have he'' := congrArg (fun f => f ∘ reflectB) he'
    rwa [reflect_involutiveB, simplexB_reflect, eq_comm] at he''

def boundaryTime (n : ℕ) : ℕ := 140 + 5 * n

private theorem time_succ (n : ℕ) : boundaryTime (n+1) = boundaryTime n + 5 := by
  unfold boundaryTime
  omega

/-- Phase is toggled only by a win of the corresponding gadget. -/
def phaseOf (winner : ℕ → Bool) : ℕ → Bool
  | 0 => false
  | n+1 => if winner n then !(phaseOf winner n) else phaseOf winner n

private theorem phaseOf_toggle (win : ℕ → Bool) (n : ℕ) :
    win n = decide (phaseOf win (n+1) ≠ phaseOf win n) := by
  cases h : win n <;> simp [phaseOf, h]

/-- Common interface of the verified burst rule on either sign matrix. -/
structure FollowsBursts (D : Estimates) (w : ℕ → CompactRow → ℝ) (winner : ℕ → Bool) : Prop where
  rule : ∀ n (s : ChartA) (u : ChartB) (p q : Bool),
    SectorA D s → SectorB D u →
    w (boundaryTime n) = product (phaseAState p s) (phaseBState q u) →
    if winner n then
      u.1 ≤ s.1 ∧ w (boundaryTime (n+1)) = product (phaseAState (!p) (advanceA s)) (phaseBState q u)
    else
      s.1 ≤ u.1 ∧ w (boundaryTime (n+1)) = product (phaseAState p s) (phaseBState (!q) (advanceB u))

theorem follows_augmented (D : Estimates) {w : ℕ → CompactRow → ℝ} {j : ℕ → Column}
    (tr : Trajectory (augment M0) w j) :
    FollowsBursts D w (fun n => decide (j (boundaryTime n) = .inl (.inl 0))) := by
  constructor
  intro n s u p q hs hu hw
  obtain ⟨hpa, hda, hpa₀, hpa₁, hda₀, hda₁⟩ := chartA_checks D hs
  obtain ⟨hpb, hdb, heb, hpb₀, hpb₁, hdb₀, heb₀, hde⟩ := chartB_checks D hu
  have ha := (distribution_positive_simplexA hpa₀ hpa₁ hda₀ hda₁).1
  have hb := (distribution_positive_simplexB hpb₀ hpb₁ hdb₀ heb₀ hde).1
  rcases burst_augmented hpa hda hpb hdb heb ha hb tr hw with H | H
  · simp only [H.1, decide_true, if_true, time_succ]
    exact ⟨H.2.1, H.2.2.trans (congrArg₂ product (physical_advanceA D hs p) rfl)⟩
  · have hn : j (boundaryTime n) ≠ .inl (.inl 0) := by rw [H.1]; simp
    simp only [hn, decide_false, Bool.false_eq_true, if_false, time_succ]
    exact ⟨H.2.1, H.2.2.trans (congrArg₂ product rfl (physical_advanceB D hu q))⟩

theorem follows_original (D : Estimates) {w : ℕ → CompactRow → ℝ} {j : ℕ → CompactColumn}
    (tr : Trajectory M0 w j) :
    FollowsBursts D w (fun n => decide (j (boundaryTime n) = .inl 0)) := by
  constructor
  intro n s u p q hs hu hw
  obtain ⟨hpa, hda, hpa₀, hpa₁, hda₀, hda₁⟩ := chartA_checks D hs
  obtain ⟨hpb, hdb, heb, hpb₀, hpb₁, hdb₀, heb₀, hde⟩ := chartB_checks D hu
  have ha := (distribution_positive_simplexA hpa₀ hpa₁ hda₀ hda₁).1
  have hb := (distribution_positive_simplexB hpb₀ hpb₁ hdb₀ heb₀ hde).1
  rcases burst_original hpa hda hpb hdb heb ha hb tr hw with H | H
  · simp only [H.1, decide_true, if_true, time_succ]
    exact ⟨H.2.1, H.2.2.trans (congrArg₂ product (physical_advanceA D hs p) rfl)⟩
  · have hn : j (boundaryTime n) ≠ .inl 0 := by rw [H.1]; simp
    simp only [hn, decide_false, Bool.false_eq_true, if_false, time_succ]
    exact ⟨H.2.1, H.2.2.trans (congrArg₂ product rfl (physical_advanceB D hu q))⟩

private theorem weaken_to_paper_bounds {f : ℕ → ℝ} {c m M : ℝ} (h : RadialLaw f c m M)
    (hl : 3 / 10 ≤ m) (hu : M ≤ 1 / 2) : RadialLaw f c (3 / 10) (1 / 2) := by
  refine ⟨h.positive, h.rate_pos, h.rate_lt_one, by norm_num, by norm_num, ?_, h.perturbations⟩
  exact fun k => ⟨hl.trans (h.ratio k).1, (h.ratio k).2.trans hu⟩

/-- The local fourth-coordinate observation distinguishes the two phases. -/
def phaseTarget (p : Bool) : ℝ := if p then 1 / 2 - cycleD else cycleD

private theorem observed_error (D : Estimates) {s : ChartA} (hs : SectorA D s)
    {u : ChartB} (hu : SectorB D u) (p q : Bool) :
    |phaseObservation (product (phaseAState p s) (phaseBState q u)) - phaseTarget p| ≤ radialA s := by
  obtain ⟨_, _, _, hp, hp', hd, he, hde⟩ := chartB_checks D hu
  have hb := (distribution_positive_simplexB hp hp' hd he hde).1
  have hθ := D.theta
  norm_num [Interval.Contains, thetaABounds] at hθ
  have hres := hs.2.2.2
  rw [D.apertureA] at hres
  have ht := abs_le.mp hres
  have hupper := mul_le_mul_of_nonneg_right hθ.2 hs.1.le
  have hlower := mul_nonneg (by linarith [hθ.1] : 0 ≤ D.θA) hs.1.le
  have absd : |s.2 - cycleD| ≤ radialA s := by
    apply abs_le.mpr
    change -(1 / 1000 * radialA s) ≤ s.2 - cycleD - D.θA * radialA s ∧
      s.2 - cycleD - D.θA * radialA s ≤ 1 / 1000 * radialA s at ht
    constructor <;> linarith [ht.1, ht.2, hs.1]
  unfold phaseObservation
  have hbPhys : Distribution (phaseBState q u) := distribution_physicalB hb q
  rw [marginalA_product _ hbPhys]
  cases p
  · exact absd
  · have hswap : (phaseAState true s) 3 = 1 / 2 - s.2 := by
      change ((simplexA s.1 s.2 ∘ reflectA) 3) = 1 / 2 - s.2
      rw [simplexA_reflect]
      rfl
    rw [hswap, show phaseTarget true = 1 / 2 - cycleD from rfl,
      show (1 / 2 - s.2) - (1 / 2 - cycleD) = -(s.2 - cycleD) by ring, abs_neg]
    exact absd

/-- The exact seven-dimensional local geometry and burst follower imply
the analytic no-cycle theorem for any allowed choice at every tie. -/
theorem realization_with_radial_bounds (D : Estimates) {w : ℕ → CompactRow → ℝ}
    {win : ℕ → Bool} (steps : FollowsBursts D w win)
    {s : ChartA} {u : ChartB} (hs : SectorA D s) (hu : SectorB D u)
    (state0 : w 140 = product (phaseAState false s) (phaseBState false u)) :
    ∃ r : BurstRealization w, r.winner = win ∧ r.cA = D.cA ∧ r.cB = D.cB ∧
      RadialLaw r.radialA r.cA D.A.m D.A.M ∧ RadialLaw r.radialB r.cB D.B.m D.B.M := by
  let a : ℕ → ChartA := fun k => advanceA^[k] s
  let b : ℕ → ChartB := fun k => advanceB^[k] u
  let bw : ℕ → Bool := fun k => !win k
  have a_ok (k : ℕ) : SectorA D (a k) := by
    induction k with
    | zero => exact hs
    | succ k ih =>
      change SectorA D (advanceA^[k+1] s)
      rw [Function.iterate_succ_apply']
      exact (D.certA.step ih).1
  have b_ok (k : ℕ) : SectorB D (b k) := by
    induction k with
    | zero => exact hu
    | succ k ih =>
      change SectorB D (advanceB^[k+1] u)
      rw [Function.iterate_succ_apply']
      exact (D.certB.step ih).1
  have at_boundary (n : ℕ) :
      w (boundaryTime n) =
        product (phaseAState (phaseOf win n) (a (winCount win n)))
          (phaseBState (phaseOf bw n) (b (winCount bw n))) := by
    induction n with
    | zero => exact state0
    | succ n ih =>
      have next := steps.rule n _ _ _ _ (a_ok _) (b_ok _) ih
      cases hwin : win n with
      | false =>
        have hbw : bw n = true := by simp [bw, hwin]
        simp only [hwin, Bool.false_eq_true, if_false] at next
        simpa only [hwin, Bool.false_eq_true, if_false, winCount, phaseOf,
          Nat.add_zero, hbw, if_true, a, b, Function.iterate_succ_apply'] using next.2
      | true =>
        have hbw : bw n = false := by simp [bw, hwin]
        simp only [hwin, if_true] at next
        simpa only [hwin, if_true, winCount, phaseOf, hbw, Bool.false_eq_true,
          if_false, Nat.add_zero, a, b, Function.iterate_succ_apply'] using next.2
  have next (n : ℕ) := steps.rule n _ _ _ _ (a_ok _) (b_ok _) (at_boundary n)
  have rateA := weaken_to_paper_bounds (D.certA.radialLaw hs) D.minA D.maxA
  have rateB := weaken_to_paper_bounds (D.certB.radialLaw hu) D.minB D.maxB
  refine ⟨⟨win, phaseOf win, fun k => radialA (a k), fun k => radialB (b k),
    D.cA, D.cB, rateA, rateB, ?_, ?_, D.irrational, phaseTarget, ?_, 1, ?_, phaseOf_toggle win⟩,
    rfl, rfl, rfl, D.certA.radialLaw hs, D.certB.radialLaw hu⟩
  · intro n hn
    have hcmp : (b (winCount bw n)).1 ≤ (a (winCount win n)).1 := by
      have h := next n
      simp only [hn, if_true] at h
      exact h.1
    unfold burstRatio
    exact (le_div_iff₀ (b_ok _).1).2 (by unfold radialA radialB; linarith)
  · intro n hn
    have hcmp : (a (winCount win n)).1 ≤ (b (winCount bw n)).1 := by
      have h := next n
      simp only [hn, Bool.false_eq_true, if_false] at h
      exact h.1
    unfold burstRatio
    exact (div_le_iff₀ (b_ok _).1).2 (by unfold radialA radialB; linarith)
  · have hd := cycleD_enclosed.1
    norm_num [cycleDBounds] at hd
    simp only [phaseTarget, if_true, Bool.false_eq_true, if_false]
    intro he
    linarith
  · intro n
    change |phaseObservation (w (boundaryTime n)) - phaseTarget (phaseOf win n)| ≤
      1 * radialA (a (winCount win n))
    rw [at_boundary, one_mul]
    exact observed_error D (a_ok _) (b_ok _) _ _

theorem realization_of_entry (D : Estimates) {w : ℕ → CompactRow → ℝ}
    {win : ℕ → Bool} (steps : FollowsBursts D w win)
    {s : ChartA} {u : ChartB} (hs : SectorA D s) (hu : SectorB D u)
    (state0 : w 140 = product (phaseAState false s) (phaseBState false u)) :
    Nonempty (BurstRealization w) := by
  obtain ⟨r, _⟩ := realization_with_radial_bounds D steps hs hu state0
  exact ⟨r⟩

private theorem residual_radius {x y θ : ℝ} (hx : 0 < x)
    (hlo : -(1 / 1000 : ℝ) ≤ y / x - θ) (hhi : y / x - θ ≤ 1 / 1000) :
    |y - θ * x| ≤ (1 / 1000) * x := by
  have hl := (le_div_iff₀ hx).1 (show θ - 1 / 1000 ≤ y / x by linarith)
  have hh := (div_le_iff₀ hx).1 (show y / x ≤ θ + 1 / 1000 by linarith)
  apply abs_le.mpr
  constructor <;> linarith

theorem sectors_at_entry (D : Estimates) {w : ℕ → CompactRow → ℝ} {j : ℕ → Column}
    (tr : Trajectory (augment M0) w j) (hstart : w 0 = start) :
    let a := marginalA (w 140)
    let b := marginalB (w 140)
    SectorA D (1 - a 1, a 3) ∧ SectorB D (1 - b 1, b 3, b 4) := by
  have H := endpoint_bounds tr hstart D.theta D.eta D.chi
  dsimp only at H ⊢
  obtain ⟨ha₀, ha₁, hb₀, hb₁, hta₀, hta₁, htb₀, htb₁, hzb₀, hzb₁⟩ := H
  have eHalf : marginalB (w 140) 4 * (1 / 2) = marginalB (w 140) 4 / 2 := by ring
  rw [eHalf] at htb₀ htb₁
  constructor
  · simp only [SectorA, InSector, radialA, resA, D.radiusA, D.apertureA]
    have hx : 0 < 1 - marginalA (w 140) 1 - cycleP := by linarith
    exact ⟨hx, by linarith, abs_nonneg _, residual_radius hx (by linarith) (by linarith)⟩
  · simp only [SectorB, InSector, radialB, resB, D.radiusB, D.apertureB]
    have hx : 0 < 1 - marginalB (w 140) 1 - cycleP := by linarith
    refine ⟨hx, by linarith, (abs_nonneg _).trans (le_max_left _ _), max_le ?_ ?_⟩
    · exact residual_radius hx (by linarith) (by linarith)
    · exact residual_radius hx (by linarith) (by linarith)

theorem realization_augmented (D : Estimates) {w : ℕ → CompactRow → ℝ} {j : ℕ → Column}
    (tr : Trajectory (augment M0) w j) (hstart : w 0 = start) :
    Nonempty (BurstRealization w) := by
  obtain ⟨ha, hb⟩ := sectors_at_entry D tr hstart
  exact realization_of_entry D (follows_augmented D tr) ha hb (endpoint_chart tr hstart)

end

end AdaBoost.CertifiedTail
