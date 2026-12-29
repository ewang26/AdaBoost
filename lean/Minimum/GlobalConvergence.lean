import Minimum.GlobalThree

/-!
# Convergence from a contracting return

The return may use a different minimizing column at each visit. It suffices that
the changes to the ideal return and its intermediate observations are bounded
by a constant times a quantity that contracts on every visit.

This file proves the analytical implication. A concrete application must still
verify the finite prefix, the return inequalities and the observation bounds.
-/

open Filter Metric
open scoped Topology NNReal

namespace AdaBoost.GlobalConvergence

/-- A nonnegative error contracts up to additive noise tending to zero. -/
theorem decay {d e : ℕ → ℝ} {L : ℝ} (hL : 0 ≤ L) (hL' : L < 1)
    (hd : ∀ n, 0 ≤ d n) (he : Tendsto e atTop (𝓝 0))
    (hs : ∀ n, d (n + 1) ≤ L * d n + e n) :
    Tendsto d atTop (𝓝 0) := by
  refine Metric.tendsto_atTop.mpr ?_
  intro ε hε
  have pos : 0 < (1 - L) * (ε / 2) := mul_pos (sub_pos.mpr hL') (by positivity)
  obtain ⟨N, hN⟩ := eventually_atTop.1 (he.eventually (gt_mem_nhds pos))
  have bound (k : ℕ) : d (N + k) ≤ L ^ k * d N + ε / 2 := by
    induction k with
    | zero => simp only [Nat.add_zero, pow_zero, one_mul]; linarith
    | succ k ih =>
      rw [Nat.add_succ, pow_succ]
      have u := mul_le_mul_of_nonneg_left ih hL
      have v : e (N+k) < (1-L)*(ε/2) := hN (N+k) (by omega)
      linarith [hs (N+k)]
  have lim : Tendsto (fun k : ℕ => L ^ k * d N) atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hL hL').mul_const (d N)
  obtain ⟨K, hK⟩ := eventually_atTop.1 (lim.eventually (gt_mem_nhds (half_pos hε)))
  refine ⟨N + K, ?_⟩
  intro n hn
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (hd n)]
  have u := bound (n-N)
  rw [Nat.add_sub_of_le (by omega : N ≤ n)] at u
  have v : L ^ (n-N) * d N < ε/2 := hK (n-N) (by omega)
  linarith

variable {I : Type*}

/-- A finite prefix merely rotates the limiting phases. -/
theorem cycle_of_shift {w : ℕ → I → ℝ} {a h : ℕ} (hh : 0 < h)
    (v : Fin h → I → ℝ)
    (hlim : ∀ i : Fin h, Tendsto (fun k : ℕ => w (a + k*h + i.val)) atTop (𝓝 (v i))) :
    FiniteCycle w := by
  let s : Fin h → ℕ := fun i => a*h + i.val - a
  let phase : Fin h → Fin h := fun i => ⟨s i % h, Nat.mod_lt _ hh⟩
  refine ⟨h, hh, v ∘ phase, ?_⟩
  intro i
  apply (tendsto_add_atTop_iff_nat a).mp
  have t := (tendsto_add_atTop_iff_nat (s i / h)).mpr (hlim (phase i))
  refine t.congr' (Eventually.of_forall ?_)
  intro k
  change w (a + (k + s i / h) * h + s i % h) = w ((k + a) * h + i.val)
  congr 1
  have ha : a ≤ a*h := Nat.le_mul_of_pos_right _ hh
  have hs : a + s i = a*h + i.val := Nat.add_sub_of_le (by omega)
  rw [Nat.add_mul, Nat.add_mul, Nat.mul_comm (s i / h) h]
  have hm := Nat.div_add_mod (s i) h
  omega

variable {X : Type*} [MetricSpace X]

/-- The bounds are local. The displacement budget includes the maximum
one-return perturbation, as in the containment test in the checker. -/
structure ReturnBounds (f : X → X) (z : X) (r L D C B q : ℝ) : Prop where
  radius : 0 < r
  slope : 0 ≤ L
  noise : 0 ≤ C
  initial : 0 ≤ B
  rate : 0 ≤ q
  decayRate : q < 1
  displacement : dist (f z) z ≤ D
  lipschitz : ∀ x ∈ closedBall z r, ∀ y ∈ closedBall z r,
    dist (f x) (f y) ≤ L * dist x y
  accept : D + C * B + L * r < r

variable {f : X → X} {z : X} {r L D C B q : ℝ}

theorem ReturnBounds.slope_lt_one (H : ReturnBounds f z r L D C B q) : L < 1 := by
  have hD : 0 ≤ D := le_trans dist_nonneg H.displacement
  apply lt_of_mul_lt_mul_right _ H.radius.le
  linarith [H.accept, mul_nonneg H.noise H.initial]

/-- The same radius works for the ideal map and every admissible perturbation. -/
theorem ReturnBounds.trap (H : ReturnBounds f z r L D C B q) {x y : X}
    (hx : x ∈ closedBall z r) (hy : dist y (f x) ≤ C * B) : y ∈ closedBall z r := by
  have hz : z ∈ closedBall z r := mem_closedBall_self H.radius.le
  have hu := (H.lipschitz x hx z hz).trans
    (mul_le_mul_of_nonneg_left (mem_closedBall.mp hx) H.slope)
  apply mem_closedBall.mpr
  linarith [dist_triangle y (f x) z, dist_triangle (f x) (f z) z, H.displacement, H.accept]

theorem ReturnBounds.fixedPoint [CompleteSpace X] (H : ReturnBounds f z r L D C B q) :
    ∃ p ∈ closedBall z r, f p = p := by
  let K : ℝ≥0 := ⟨L, H.slope⟩
  have maps : Set.MapsTo f (closedBall z r) (closedBall z r) := by
    intro x hx
    exact H.trap hx (by rw [dist_self]; exact mul_nonneg H.noise H.initial)
  have con : ContractingWith K (maps.restrict f _ _) := by
    refine ⟨NNReal.coe_lt_one.mp H.slope_lt_one, LipschitzWith.of_dist_le_mul ?_⟩
    intro x y
    exact H.lipschitz x x.property y y.property
  obtain ⟨p,hp,hfp,_⟩ := ContractingWith.exists_fixedPoint'
    isClosed_closedBall.isComplete maps con (mem_closedBall_self H.radius.le) (edist_ne_top _ _)
  exact ⟨p,hp,hfp⟩

/-- Only returns starting inside the certified set need to satisfy the bounds. -/
structure RunBounds (f : X → X) (z : X) (r C B q : ℝ)
    (x : ℕ → X) (b : ℕ → ℝ) : Prop where
  start : x 0 ∈ closedBall z r
  first : b 0 ≤ B
  nonneg : ∀ k, 0 ≤ b k
  advance : ∀ k, x k ∈ closedBall z r → b k ≤ B →
    dist (x (k+1)) (f (x k)) ≤ C * b k ∧ b (k+1) ≤ q * b k

variable {x : ℕ → X} {b : ℕ → ℝ}

theorem RunBounds.invariant (H : ReturnBounds f z r L D C B q)
    (R : RunBounds f z r C B q x b) (k : ℕ) :
    x k ∈ closedBall z r ∧ b k ≤ B := by
  induction k with
  | zero => exact ⟨R.start, R.first⟩
  | succ k ih =>
    obtain ⟨u,v⟩ := R.advance k ih.1 ih.2
    refine ⟨H.trap ih.1 (u.trans (mul_le_mul_of_nonneg_left ih.2 H.noise)), ?_⟩
    exact v.trans ((mul_le_of_le_one_left (R.nonneg k) H.decayRate.le).trans ih.2)

/-- The actual return states tend to the fixed point of the ideal map. -/
theorem convergence [CompleteSpace X] (H : ReturnBounds f z r L D C B q)
    (R : RunBounds f z r C B q x b) :
    Tendsto b atTop (𝓝 0) ∧
    ∃ p ∈ closedBall z r, f p = p ∧ Tendsto x atTop (𝓝[closedBall z r] p) := by
  have inv := R.invariant H
  have adv := fun k => R.advance k (inv k).1 (inv k).2
  have hb : Tendsto b atTop (𝓝 0) := by
    apply decay H.rate H.decayRate R.nonneg (e := fun _ => 0) tendsto_const_nhds
    exact fun k => by simpa using (adv k).2
  obtain ⟨p,hp,hfp⟩ := H.fixedPoint
  refine ⟨hb,p,hp,hfp,tendsto_nhdsWithin_iff.mpr ⟨?_, Eventually.of_forall fun k => (inv k).1⟩⟩
  rw [tendsto_iff_dist_tendsto_zero]
  have hnoise : Tendsto (fun k => C * b k) atTop (𝓝 0) := by
    simpa using hb.const_mul C
  apply decay H.slope H.slope_lt_one (fun _ => dist_nonneg) hnoise
  intro k
  have hu := H.lipschitz (x k) (inv k).1 p hp
  rw [hfp] at hu
  linarith [(adv k).1, dist_triangle (x (k+1)) (f (x k)) p]

/-- The full vector at each phase is a continuous observation of the return
state up to a perturbation controlled by the extra mass. No eventual
periodicity of the actual chosen columns is required. -/
theorem finiteCycle_of_returns [Fintype I] [CompleteSpace X]
    (H : ReturnBounds f z r L D C B q) (R : RunBounds f z r C B q x b)
    {w : ℕ → I → ℝ} {a h : ℕ} (hh : 0 < h)
    (observe : Fin h → X → I → ℝ) (cost : Fin h → ℝ)
    (hc : ∀ i, ContinuousOn (observe i) (closedBall z r))
    (ho : ∀ (i : Fin h) (k : ℕ), x k ∈ closedBall z r → b k ≤ B →
      dist (observe i (x k)) (w (a + k*h + i.val)) ≤ cost i * b k) :
    FiniteCycle w := by
  obtain ⟨hb,p,hp,_,ht⟩ := convergence H R
  refine cycle_of_shift (a := a) hh (fun i => observe i p) ?_
  intro i
  have hu : Tendsto (fun k => observe i (x k)) atTop (𝓝 (observe i p)) :=
    (hc i p hp).tendsto.comp ht
  apply hu.congr_dist
  have he : Tendsto (fun k => cost i * b k) atTop (𝓝 0) := by
    simpa using hb.const_mul (cost i)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds he
    (fun _ => dist_nonneg) ?_
  exact fun k => ho i k (R.invariant H k).1 (R.invariant H k).2


section Variants

variable {J : Type*} [Fintype I] {M : I → J → ℝ}

private theorem agree_on_support {v : I → ℝ} {j c : J}
    (hc : ∀ i, v i ≠ 0 → M i c = M i j) :
    edge M v c = edge M v j ∧ update M v c = update M v j := by
  have he : edge M v c = edge M v j := by
    apply Finset.sum_congr rfl
    intro i _
    by_cases hi : v i = 0
    · simp [hi]
    · rw [hc i hi]
  refine ⟨he, ?_⟩
  funext i
  by_cases hi : v i = 0
  · simp [update, hi]
  · simp only [update, hc i hi, he]

/-- A varying choice of columns is harmless if the columns agree on
the support of the limiting state and the limiting update is regular. -/
theorem tendsto_variant_update [Finite J] (hm : SignMatrix M)
    {u : ℕ → I → ℝ} {v : I → ℝ} {j : J} {c : ℕ → J}
    (hu : Tendsto u atTop (𝓝 v)) (hj : Regular M v j)
    (hc : ∀ k i, v i ≠ 0 → M i (c k) = M i j) :
    Tendsto (fun k => update M (u k) (c k)) atTop (𝓝 (update M v j)) := by
  intro s hs
  have all : ∀ᶠ k in atTop, ∀ t : J, (∀ i, v i ≠ 0 → M i t = M i j) →
      update M (u k) t ∈ s := by
    refine eventually_all.mpr fun t => ?_
    by_cases ht : ∀ i, v i ≠ 0 → M i t = M i j
    · obtain ⟨he,hup⟩ := agree_on_support ht
      have hreg : Regular M v t := by simpa only [Regular, he] using hj
      have hlim : Tendsto (fun k => update M (u k) t) atTop (𝓝 (update M v j)) := by
        rw [← hup]
        exact (continuousAt_update hm hreg).tendsto.comp hu
      have hmem : ∀ᶠ k in atTop, update M (u k) t ∈ s := hlim hs
      exact hmem.mono fun _ hz _ => hz
    · exact Eventually.of_forall fun _ h => (ht h).elim
  exact all.mono fun k hk => hk (c k) (hc k)

/-- A reference word with one representative for each core column. -/
noncomputable def wordState (M : I → J → ℝ) (j : ℕ → J) (v : I → ℝ) : ℕ → I → ℝ
  | 0 => v
  | n+1 => update M (wordState M j v n) (j n)

theorem wordState_zero {j : ℕ → J} {v : I → ℝ} {i : I} (hi : v i = 0)
    (n : ℕ) : wordState M j v n i = 0 := by
  induction n with
  | zero => exact hi
  | succ n ih => simp [wordState, update, ih]

/-- A limit at return times suffices if the selected columns match
a fixed word on the core rows. Outside the core the initial limit is zero. -/
theorem cycle_of_core_word [Finite J] {w : ℕ → I → ℝ} {c : ℕ → J}
    (hm : SignMatrix M) (ht : Trajectory M w c)
    {a h : ℕ} (hh : 0 < h) (j : ℕ → J) (core : Set I)
    {v : I → ℝ} (hlim : Tendsto (fun k => w (a+k*h)) atTop (𝓝 v))
    (hs : ∀ i ∉ core, v i = 0)
    (hc : ∀ n < h, ∀ k i, i ∈ core → M i (c (a+k*h+n)) = M i (j n))
    (hr : ∀ n < h, Regular M (wordState M j v n) (j n)) :
    FiniteCycle w := by
  have hv : ∀ n < h, Tendsto (fun k => w (a+k*h+n)) atTop (𝓝 (wordState M j v n)) := by
    intro n
    induction n with
    | zero => exact fun _ => hlim
    | succ n ih =>
      intro hn
      have hlt : n < h := by omega
      simp only [Nat.add_succ, ht.step, wordState]
      refine tendsto_variant_update hm (ih hlt) (hr n hlt) ?_
      intro k i hne
      refine hc n hlt k i ?_
      exact Classical.byContradiction fun h => hne (wordState_zero (hs i h) n)
  exact cycle_of_shift (a := a) hh (fun i => wordState M j v i.val) fun i => hv i.val i.isLt

/-- Applied form of the tail theorem. Only the return itself needs
a reconstruction bound. The intermediate states use the AdaBoost update. -/
theorem finiteCycle_of_variants [Finite J] [CompleteSpace X]
    (H : ReturnBounds f z r L D C B q) (R : RunBounds f z r C B q x b)
    {w : ℕ → I → ℝ} {c : ℕ → J} (hm : SignMatrix M) (ht : Trajectory M w c)
    {a h : ℕ} (hh : 0 < h) (j : ℕ → J) (core : Set I)
    (readout : X → I → ℝ) (cost : ℝ) (hcont : ContinuousOn readout (closedBall z r))
    (ho : ∀ k, x k ∈ closedBall z r → b k ≤ B →
      dist (readout (x k)) (w (a+k*h)) ≤ cost * b k)
    (hs : ∀ p ∈ closedBall z r, f p = p → ∀ i ∉ core, readout p i = 0)
    (hc : ∀ n < h, ∀ k i, i ∈ core → M i (c (a+k*h+n)) = M i (j n))
    (hr : ∀ p ∈ closedBall z r, f p = p →
      ∀ n < h, Regular M (wordState M j (readout p) n) (j n)) :
    FiniteCycle w := by
  obtain ⟨hb,p,hp,hfp,htend⟩ := convergence H R
  have hu : Tendsto (fun k => readout (x k)) atTop (𝓝 (readout p)) :=
    (hcont p hp).tendsto.comp htend
  refine cycle_of_core_word (a := a) hm ht hh j core (hu.congr_dist ?_)
    (hs p hp hfp) hc (hr p hp hfp)
  have he : Tendsto (fun k => cost * b k) atTop (𝓝 0) := by
    simpa using hb.const_mul cost
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds he
    (fun _ => dist_nonneg) ?_
  exact fun k => ho k (R.invariant H k).1 (R.invariant H k).2

end Variants


/-! ## Certified propagation of perturbations and rounding errors -/
namespace Propagation

variable {U V W : Type*}
  [NormedAddCommGroup U] [NormedSpace ℝ U]
  [NormedAddCommGroup V] [NormedSpace ℝ V]
  [NormedAddCommGroup W] [NormedSpace ℝ W]

/-- A local derivative enclosure plus an additive defect implies the
linearization bound used for one step. -/
theorem local_error {F : U → V} {A : U →L[ℝ] V} {s : Set U} {u v : U}
    {w : V} {x e : ℝ} (hs : Convex ℝ s) (hu : u ∈ s) (hv : v ∈ s)
    (hd : ∀ t ∈ s, DifferentiableAt ℝ F t)
    (herr : ∀ t ∈ s, ‖fderiv ℝ F t - A‖ ≤ x) (hw : ‖w - (F v - F u)‖ ≤ e) :
    ‖w - A (v-u)‖ ≤ x * ‖v-u‖ + e := by
  have hm := hs.norm_image_sub_le_of_norm_fderiv_le' hd herr hu hv
  linarith [norm_sub_le_norm_sub_add_norm_sub w (F v - F u) (A (v-u))]

/-- Convert a linearization bound into a bound for the next neighborhood. -/
theorem radius_bound {A : U →L[ℝ] V} {u : U} {v : V} {x e m : ℝ}
    (ha : ‖A‖ ≤ m) (h : ‖v - A u‖ ≤ x * ‖u‖ + e) :
    ‖v‖ ≤ (m + x) * ‖u‖ + e := by
  have h₁ := (A.le_opNorm u).trans (mul_le_mul_of_nonneg_right ha (norm_nonneg u))
  linarith [norm_le_norm_sub_add v (A u)]

/-- Two segment enclosures imply the stored product enclosure. This works
for differences of actual orbits as well as for derivatives. In particular,
no assumption of a single constant derivative along the segment is needed. -/
theorem compose {A : U →L[ℝ] V} {B : V →L[ℝ] W} {P : U →L[ℝ] W}
    {u : U} {v : V} {w : W} {x y e g m n η : ℝ}
    (ha : ‖A‖ ≤ m) (hb : ‖B‖ ≤ n) (hp : ‖B.comp A - P‖ ≤ η) (hy : 0 ≤ y)
    (h₁ : ‖v - A u‖ ≤ x * ‖u‖ + e) (h₂ : ‖w - B v‖ ≤ y * ‖v‖ + g) :
    ‖w - P u‖ ≤ (y * (m + x) + n * x + η) * ‖u‖ + (g + (n + y) * e) := by
  have h₃ : ‖w - B v‖ ≤ y * ((m + x) * ‖u‖ + e) + g :=
    h₂.trans (add_le_add_left (mul_le_mul_of_nonneg_left (radius_bound ha h₁) hy) g)
  have h₄ : ‖B v - B (A u)‖ ≤ n * (x * ‖u‖ + e) := by
    rw [← map_sub]
    exact (B.le_opNorm_of_le h₁).trans
      (mul_le_mul_of_nonneg_right hb ((norm_nonneg _).trans h₁))
  have h₅ : ‖B (A u) - P u‖ ≤ η * ‖u‖ :=
    ((B.comp A - P).le_opNorm u).trans (mul_le_mul_of_nonneg_right hp (norm_nonneg u))
  linarith [norm_sub_le_norm_sub_add_norm_sub w (B v) (P u),
    norm_sub_le_norm_sub_add_norm_sub (B v) (B (A u)) (P u)]

/-- Operator-norm version of the derivative product bound. -/
theorem derivative_product {A a : U →L[ℝ] V} {B b : V →L[ℝ] W} {P : U →L[ℝ] W}
    {x y m n η : ℝ} (ha : ‖A‖ ≤ m) (hb : ‖B‖ ≤ n)
    (hp : ‖B.comp A - P‖ ≤ η) (hx : ‖a-A‖ ≤ x) (hy : ‖b-B‖ ≤ y) :
    ‖b.comp a - P‖ ≤ y * (m + x) + n * x + η := by
  have hx' := (norm_nonneg _).trans hx
  have hy' := (norm_nonneg _).trans hy
  have hm := (norm_nonneg _).trans ha
  have hn := (norm_nonneg _).trans hb
  have hη := (norm_nonneg _).trans hp
  apply ContinuousLinearMap.opNorm_le_bound _ (by positivity)
  intro u
  have h₁ : ‖a u - A u‖ ≤ x * ‖u‖ + 0 := by
    rw [add_zero]
    exact ((a-A).le_opNorm u).trans (mul_le_mul_of_nonneg_right hx (norm_nonneg u))
  have h₂ : ‖b (a u) - B (a u)‖ ≤ y * ‖a u‖ + 0 := by
    rw [add_zero]
    exact ((b-B).le_opNorm (a u)).trans (mul_le_mul_of_nonneg_right hy (norm_nonneg _))
  simpa using compose ha hb hp hy' h₁ h₂

/-- Entrywise grid operations. S is the reciprocal mesh size. -/
noncomputable def down (S t : ℝ) : ℝ := (⌊S*t⌋ : ℝ) / S
noncomputable def up (S t : ℝ) : ℝ := (⌈S*t⌉ : ℝ) / S

theorem le_up {S : ℝ} (hS : 0 < S) (t : ℝ) : t ≤ up S t := by
  exact (le_div_iff₀ hS).mpr (by simpa only [mul_comm t S] using Int.le_ceil (S*t))

theorem down_error {S : ℝ} (hS : 0 < S) (t : ℝ) : |t - down S t| ≤ 1 / S := by
  have h₀ : down S t ≤ t := (div_le_iff₀ hS).mpr (by
    simpa only [mul_comm t S] using Int.floor_le (S*t))
  rw [abs_of_nonneg (sub_nonneg.mpr h₀), down, sub_div' hS.ne']
  exact (div_le_div_iff_of_pos_right hS).mpr (by linarith [Int.lt_floor_add_one (S*t)])

variable {K : Type*} [Fintype I] [DecidableEq I] [Fintype K]

omit [Fintype K] in
private theorem expand (A : (I → ℝ) →L[ℝ] (K → ℝ)) (u : I → ℝ) (i : K) :
    A u i = ∑ j, u j * A (Pi.single j 1) i := by
  have hu : ∑ j, u j • (Pi.single j 1 : I → ℝ) = u := by
    ext j
    simp [Finset.sum_apply, Pi.single_apply]
  conv_lhs => rw [← hu]
  simp [map_sum, Finset.sum_apply]

/-- The maximum row sum used by the checker bounds the true operator norm. -/
theorem row_sum_bound {A : (I → ℝ) →L[ℝ] (K → ℝ)} {m : ℝ}
    (hm : 0 ≤ m) (h : ∀ i, ∑ j, |A (Pi.single j 1) i| ≤ m) : ‖A‖ ≤ m := by
  refine A.opNorm_le_bound hm fun u => (pi_norm_le_iff_of_nonneg
    (mul_nonneg hm (norm_nonneg u))).mpr fun i => ?_
  rw [expand]
  calc
    _ ≤ ∑ j, ‖u j * A (Pi.single j 1) i‖ := norm_sum_le _ _
    _ ≤ ∑ j, |A (Pi.single j 1) i| * ‖u‖ := by
      apply Finset.sum_le_sum
      intro j _
      rw [norm_mul, mul_comm, Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_left (norm_le_pi_norm u j) (abs_nonneg _)
    _ ≤ m * ‖u‖ := by
      rw [← Finset.sum_mul]
      exact mul_le_mul_of_nonneg_right (h i) (norm_nonneg _)

/-- Rounding every entry downward costs at most one grid step per column. -/
theorem rounding_bound {A P : (I → ℝ) →L[ℝ] (K → ℝ)} {S : ℝ} (hS : 0 < S)
    (hp : ∀ i j, P (Pi.single j 1) i = down S (A (Pi.single j 1) i)) :
    ‖A-P‖ ≤ (Fintype.card I : ℝ) * (1/S) := by
  refine row_sum_bound (by positivity) fun i => ?_
  calc
    _ ≤ ∑ _j : I, (1/S) := by
      apply Finset.sum_le_sum
      intro j _
      change |A (Pi.single j 1) i - P (Pi.single j 1) i| ≤ _
      rw [hp]
      exact down_error hS _
    _ = _ := by simp

/-- The balanced composition rule, with the exact outward roundings used
in the integer checker after dividing stored quantities by the grid scale. -/
theorem grid_compose {A : (I → ℝ) →L[ℝ] V} {B : V →L[ℝ] (K → ℝ)}
    {P : (I → ℝ) →L[ℝ] (K → ℝ)} {S : ℝ} (hS : 0 < S)
    {u : I → ℝ} {v : V} {w : K → ℝ} {x y e g m n : ℝ}
    (ha : ‖A‖ ≤ m) (hb : ‖B‖ ≤ n)
    (hp : ∀ i j, P (Pi.single j 1) i = down S (B (A (Pi.single j 1)) i))
    (hy : 0 ≤ y) (h₁ : ‖v - A u‖ ≤ x * ‖u‖ + e) (h₂ : ‖w - B v‖ ≤ y * ‖v‖ + g) :
    ‖w - P u‖ ≤ (up S (y * (m+x)) + up S (n*x) + Fintype.card I * (1/S)) * ‖u‖ +
      (g + up S ((n+y)*e)) := by
  have rp := rounding_bound (A := B.comp A) (P := P) hS hp
  apply (compose ha hb rp hy h₁ h₂).trans
  exact add_le_add (mul_le_mul_of_nonneg_right
    (add_le_add (add_le_add (le_up hS _) (le_up hS _)) le_rfl) (norm_nonneg _))
    (add_le_add le_rfl (le_up hS _))


/-! ## Normalization within a sign group -/

private theorem one_coord {x y z p n m d T t : ℝ}
    (hd : 0 ≤ d) (hT : 0 ≤ T) (ht : 0 ≤ t) (hm : d*T < m)
    (hz : 0 ≤ z) (hz' : z ≤ m) (hx : |x-z| ≤ T)
    (hp : |p-m| ≤ d*T) (hn : |n-m| ≤ d*T) (hy : |y-x| ≤ t) (hdiff : |n-p| ≤ d*t) :
    |y/(2*n) - x/(2*p) - ((y-x) - (z/m)*(n-p))/(2*m)| ≤
      d*(1+d)*T/(m-d*T)^2 * t := by
  let a := m - d*T
  have ha : 0 < a := sub_pos.mpr hm
  have ap : a ≤ p := by unfold a; linarith [(abs_le.mp hp).1]
  have an : a ≤ n := by unfold a; linarith [(abs_le.mp hn).1]
  have am : a ≤ m := sub_le_self _ (mul_nonneg hd hT)
  have mp := ha.trans_le am
  have np := ha.trans_le an
  have pp := ha.trans_le ap
  have ratio : |z/m| ≤ 1 := by
    rw [abs_of_nonneg (div_nonneg hz mp.le)]
    exact (div_le_one mp).mpr hz'
  let R := (x-z) - (z/m)*(p-m)
  let W := (y-x) - (z/m)*(n-p)
  have hR : |R| ≤ (1+d)*T := by
    refine (abs_sub _ _).trans ?_
    rw [abs_mul, add_mul, one_mul]
    exact add_le_add hx ((mul_le_of_le_one_left (abs_nonneg _) ratio).trans hp)
  have hW : |W| ≤ (1+d)*t := by
    refine (abs_sub _ _).trans ?_
    rw [abs_mul, add_mul, one_mul]
    exact add_le_add hy ((mul_le_of_le_one_left (abs_nonneg _) ratio).trans hdiff)
  have h₁ : |W*(m-n)/m| ≤ ((1+d)*t * (d*T))/a := by
    rw [abs_div, abs_mul, abs_of_pos mp, abs_sub_comm m n]
    exact div_le_div₀ (by positivity)
      (mul_le_mul hW hn (abs_nonneg _) (by positivity)) ha am
  have h₂ : |R*(n-p)/p| ≤ ((1+d)*T * (d*t))/a := by
    rw [abs_div, abs_mul, abs_of_pos pp]
    exact div_le_div₀ (by positivity)
      (mul_le_mul hR hdiff (abs_nonneg _) (by positivity)) ha ap
  have eq : y/(2*n) - x/(2*p) - W/(2*m) =
      (W*(m-n)/m - R*(n-p)/p)/(2*n) := by
    unfold W R
    field_simp
    ring
  rw [eq, abs_div, abs_of_pos (by positivity : 0 < 2*n)]
  calc
    _ ≤ (((1+d)*t * (d*T))/a + ((1+d)*T * (d*t))/a)/(2*a) :=
      div_le_div₀ (by positivity) ((abs_sub _ _).trans (add_le_add h₁ h₂))
        (by positivity) (by linarith)
    _ = d*(1+d)*T/a^2 * t := by field_simp; ring

variable {R : Type*} [Fintype R]

/-- A sum over a sign group changes by at most its size times the radius. -/
theorem group_mass_bound (G : Finset R) (u v : R → ℝ) :
    |(∑ j ∈ G, u j) - (∑ j ∈ G, v j)| ≤ G.card * ‖u-v‖ := by
  rw [← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc
    _ ≤ ∑ _j ∈ G, ‖u-v‖ :=
      Finset.sum_le_sum fun j _ => by simpa using norm_le_pi_norm (u-v) j
    _ = _ := by simp

/-- The nonlinear coordinate linearization bound in the checker.
Only the center must be nonnegative. The two points can lie in the
extension of the weight domain to the entire certified neighborhood. -/
theorem group_error (G : Finset R) {i : R} (hi : i ∈ G) {x y z : R → ℝ} {T : ℝ}
    (hz : ∀ j ∈ G, 0 ≤ z j) (hx : ‖x-z‖ ≤ T) (hy : ‖y-z‖ ≤ T)
    (hm : G.card*T < ∑ j ∈ G, z j) :
    let m := ∑ j ∈ G, z j
    let d := (G.card : ℝ)
    |y i / (2 * ∑ j ∈ G, y j) - x i / (2 * ∑ j ∈ G, x j) -
      ((y i - x i) - (z i / m) * (∑ j ∈ G, y j - ∑ j ∈ G, x j)) / (2*m)| ≤
      d*(1+d)*T/(m-d*T)^2 * ‖y-x‖ := by
  have hT := (norm_nonneg _).trans hx
  have hd : 0 ≤ (G.card : ℝ) := by positivity
  exact one_coord hd hT (norm_nonneg _) hm (hz i hi)
    (Finset.single_le_sum hz hi)
    (by simpa using (norm_le_pi_norm (x-z) i).trans hx)
    ((group_mass_bound G x z).trans (mul_le_mul_of_nonneg_left hx hd))
    ((group_mass_bound G y z).trans (mul_le_mul_of_nonneg_left hy hd))
    (by simpa using norm_le_pi_norm (y-x) i)
    (group_mass_bound G y x)


/-- The sign-group division is exactly the paper's update on a distribution. -/
theorem update_group {J : Type*} {M : R → J → ℝ} {x : R → ℝ} (hm : SignMatrix M)
    (hx : Distribution x) (c : J) (i : R) (G : Finset R)
    (hg : ∀ j, j ∈ G ↔ M j c = M i c) :
    update M x c i = x i / (2 * ∑ j ∈ G, x j) := by
  classical
  have hG : G = Finset.univ.filter fun j => M j c = M i c := by
    ext j
    simp [hg]
  have hmass : 1 + edge M x c * M i c = 2 * ∑ j ∈ G, x j := by
    rw [hG, Finset.sum_filter, Finset.mul_sum, edge, Finset.sum_mul]
    nth_rw 1 [← hx.2]
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j _
    rcases hm j c with h|h <;> rcases hm i c with h'|h' <;> rw [h, h'] <;>
      norm_num <;> ring
  exact congrArg (fun t => x i / t) hmass

/-- The exact Jacobian entry in one sign group. -/
noncomputable def jac [DecidableEq R] (G : Finset R) (z : R → ℝ) (i j : R) : ℝ :=
  let m := ∑ k ∈ G, z k
  ((if j = i then 1 else 0) - z i / m) / (2 * m)

omit [Fintype R] in
private theorem jac_apply [DecidableEq R] (G : Finset R) {i : R} (hi : i ∈ G)
    (z x y : R → ℝ) :
    let m := ∑ j ∈ G, z j
    ∑ j ∈ G, jac G z i j * (y j - x j) =
      ((y i-x i) - (z i/m)*(∑ j ∈ G, y j - ∑ j ∈ G, x j)) / (2*m) := by
  simp only [jac, div_mul_eq_mul_div, ← Finset.sum_div, sub_mul, Finset.sum_sub_distrib]
  rw [← Finset.mul_sum, Finset.sum_sub_distrib]
  simp [ite_mul, hi]

/-- The grid-rounded Jacobian used in the actual sign-group check. -/
theorem rounded_group_error [DecidableEq R] (G : Finset R) {i : R} (hi : i ∈ G)
    {x y z : R → ℝ} {T S : ℝ} (hS : 0 < S)
    (hz : ∀ j ∈ G, 0 ≤ z j) (hx : ‖x-z‖ ≤ T) (hy : ‖y-z‖ ≤ T)
    (hm : G.card*T < ∑ j ∈ G, z j) :
    let m := ∑ j ∈ G, z j
    let d := (G.card : ℝ)
    |y i / (2 * ∑ j ∈ G, y j) - x i / (2 * ∑ j ∈ G, x j) -
      ∑ j ∈ G, down S (jac G z i j) * (y j - x j)| ≤
      (d*(1/S) + up S (d*(1+d)*T/(m-d*T)^2)) * ‖y-x‖ := by
  let D := (G.card : ℝ)
  let E := D*(1+D)*T / ((∑ j ∈ G, z j)-D*T)^2
  have he := group_error G hi hz hx hy hm
  have hrow : |(∑ j ∈ G, jac G z i j * (y j-x j)) -
      ∑ j ∈ G, down S (jac G z i j) * (y j-x j)| ≤ D*(1/S)*‖y-x‖ := by
    rw [← Finset.sum_sub_distrib]
    apply (Finset.abs_sum_le_sum_abs _ _).trans
    calc
      _ ≤ ∑ _j ∈ G, (1/S)*‖y-x‖ := by
        apply Finset.sum_le_sum
        intro j _
        rw [← sub_mul, abs_mul]
        exact mul_le_mul (down_error hS _) (by simpa using norm_le_pi_norm (y-x) j)
          (abs_nonneg _) (by positivity)
      _ = _ := by simp [D, mul_assoc]
  refine (abs_sub_le _ (∑ j ∈ G, jac G z i j * (y j-x j)) _).trans ?_
  rw [jac_apply G hi]
  rw [jac_apply G hi] at hrow
  exact (add_le_add (he.trans (mul_le_mul_of_nonneg_right (le_up hS E) (norm_nonneg _))) hrow).trans
    (by dsimp [E, D]; apply le_of_eq; ring)

/-! ## Comparisons and the shrinking extra coordinates -/
section Choosing

variable [DecidableEq R]

omit [Fintype R] in
private theorem cancel_overlap (A B : Finset R) (v : R → ℝ) :
    (∑ j ∈ A, v j) - (∑ j ∈ B, v j) =
    (∑ j ∈ A \ B, v j) - ∑ j ∈ B \ A, v j := by
  have h₁ := Finset.sum_inter_add_sum_sdiff A B v
  have h₂ := Finset.sum_inter_add_sum_sdiff B A v
  rw [Finset.inter_comm B A] at h₂
  linarith

/-- The symmetric-difference comparison test. The two final terms of
the true errors allow for the extra coordinates in a projected word. -/
theorem strict_choice (A B : Finset R) {x z : R → ℝ} {T a b e : ℝ}
    (hx : ‖x-z‖ ≤ T) (ha : a ≤ e) (hb : 0 ≤ b)
    (hg : (∑ j ∈ A, z j) + ((A \ B).card + (B \ A).card : ℝ) * T + e < ∑ j ∈ B, z j) :
    (∑ j ∈ A, x j) + a < (∑ j ∈ B, x j) + b := by
  have bound (G : Finset R) := (group_mass_bound G x z).trans
    (mul_le_mul_of_nonneg_left hx (by positivity))
  have hu := (abs_le.mp (bound (A \ B))).2
  have hl := (abs_le.mp (bound (B \ A))).1
  linarith [cancel_overlap A B x, cancel_overlap A B z]

omit [Fintype R] in
/-- Among columns with the same core errors, each selected exclusive
extra error is bounded by the opposite exclusive errors in any competitor.
The factor b is the mass scale at the start of this return. -/
theorem variant_box (A B : Finset R) {x box : R → ℝ} {b : ℝ} {i : R}
    (hi : i ∈ A \ B) (hn : ∀ j, 0 ≤ x j) (hx : ∀ j, x j ≤ box j * b)
    (hmin : ∑ j ∈ A, x j ≤ ∑ j ∈ B, x j) :
    x i ≤ (∑ j ∈ B \ A, box j) * b := by
  have hcomp : ∑ j ∈ A \ B, x j ≤ ∑ j ∈ B \ A, x j := by
    linarith [cancel_overlap A B x]
  have hi' : x i ≤ ∑ j ∈ A \ B, x j := Finset.single_le_sum (fun j _ => hn j) hi
  rw [Finset.sum_mul]
  exact hi'.trans (hcomp.trans (Finset.sum_le_sum fun j _ => hx j))

omit [DecidableEq R] in
/-- The group mass is bounded from below by its center mass minus
the row-count correction. Additional nonnegative mass only improves this. -/
theorem multiplier_upper (G : Finset R) {x z : R → ℝ} {T a S : ℝ}
    (hS : 0 < S) (ha : 0 ≤ a) (hx : ‖x-z‖ ≤ T)
    (hm : G.card*T < ∑ j ∈ G, z j) :
    1 / (2*((∑ j ∈ G, x j) + a)) ≤ up S (1/(2*((∑ j ∈ G, z j) - G.card*T))) := by
  have hh := (abs_le.mp ((group_mass_bound G x z).trans
    (mul_le_mul_of_nonneg_left hx (by positivity)))).1
  refine le_trans ?_ (le_up hS _)
  exact div_le_div₀ zero_le_one le_rfl (by linarith) (by linarith)

/-- Bound an extra coordinate after a single update in normalized units. -/
theorem advance_box {u b w M m S : ℝ} (hS : 0 < S) (hm : 0 < m) (hb : 0 ≤ b)
    (hw : 0 ≤ w) (hu : w ≤ u*b) (hM : 1/(2*m) ≤ M) :
    w/(2*m) ≤ up S (u*M)*b := by
  calc
    w/(2*m) = w*(1/(2*m)) := by ring
    _ ≤ (u*b)*M := mul_le_mul hu hM (by positivity) (hw.trans hu)
    _ = (u*M)*b := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (le_up hS _) hb

/-- The additive forcing on a core weight from extra mass in its group. -/
theorem core_forcing {x m a : ℝ} (hm : 0 < m) (ha : 0 ≤ a) (hx : 0 ≤ x) (hxm : x ≤ m) :
    |x/(2*(m+a)) - x/(2*m)| ≤ a/(2*m) := by
  have hp : 0 < m+a := by positivity
  have h : x/(2*(m+a)) ≤ x/(2*m) :=
    div_le_div₀ hx le_rfl (by positivity) (by linarith)
  rw [abs_of_nonpos (sub_nonpos.mpr h), neg_sub]
  have hbound := mul_le_mul_of_nonneg_right (hxm.trans (le_add_of_nonneg_right ha)) ha
  field_simp
  linarith

end Choosing

end Propagation

namespace Reconstruction

open Real

variable {P I J : Type*} [Fintype P]

/-- A row coordinate reconstructed using log weights on retained rows. -/
noncomputable def lift (q : ℝ) (a z x : P → ℝ) : ℝ :=
  q * exp (∑ j, a j * (log (x j) - log (z j)))

/-- An affine identity of row signs gives the corresponding identity
between the logarithms of all update denominators. -/
theorem affine_log {M : I → J → ℝ} (hm : SignMatrix M)
    {i : I} {p : P → I} {c : J} {a : P → ℝ} (ha : ∑ j, a j = 1)
    (hs : ∑ j, a j * M (p j) c = M i c) (t : ℝ) :
    ∑ j, a j * log (1 + t * M (p j) c) = log (1 + t * M i c) := by
  let A := (log (1+t) + log (1-t)) / 2
  let B := (log (1+t) - log (1-t)) / 2
  have line (k : I) : log (1 + t * M k c) = A + M k c * B := by
    rcases hm k c with h|h <;> rw [h] <;>
      simp only [mul_one, mul_neg_one, ← sub_eq_add_neg, A, B] <;> ring
  simp_rw [line, mul_add, ← mul_assoc]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul, ha, hs, one_mul]

/-- The monomial identity holds at every finite time in a regular trajectory
whose chosen columns satisfy the affine row relation. -/
theorem trajectory_lift [Fintype I] {M : I → J → ℝ} {w : ℕ → I → ℝ} {c : ℕ → J}
    (hm : SignMatrix M) (ht : Trajectory M w c) {i : I} {p : P → I} {a : P → ℝ}
    (ha : ∑ j, a j = 1) (s : ℕ) (hw : Positive (w s))
    (hs : ∀ k, ∑ j, a j * M (p j) (c (s+k)) = M i (c (s+k))) (n : ℕ) :
    w (s+n) i = lift (w s i) a (w s ∘ p) (w (s+n) ∘ p) := by
  have hpos (k : ℕ) : Positive (w (s+k)) := by
    induction k with
    | zero => exact hw
    | succ k ih =>
      rw [Nat.add_succ, ht.step]
      exact update_positive hm (ht.regular _) ih
  have step (k : ℕ) (l : I) :
      log (w (s+(k+1)) l) = log (w (s+k) l) -
        log (1 + edge M (w (s+k)) (c (s+k)) * M l (c (s+k))) := by
    rw [Nat.add_succ, ht.step, update]
    exact Real.log_div (hpos k l).ne' (denominator_pos hm (ht.regular _) l).ne'
  have law (k : ℕ) : ∑ j, a j * (log (w (s+k) (p j)) - log (w s (p j))) =
      log (w (s+k) i) - log (w s i) := by
    induction k with
    | zero => simp
    | succ k ih =>
      have rearrange (j : P) :
          a j * (log (w (s+(k+1)) (p j)) - log (w s (p j))) =
          a j * (log (w (s+k) (p j)) - log (w s (p j))) -
          a j * log (1 + edge M (w (s+k)) (c (s+k)) * M (p j) (c (s+k))) := by
        rw [step]; ring
      simp_rw [rearrange]
      rw [Finset.sum_sub_distrib, ih, affine_log hm ha (hs k), step]
      ring
  simp only [lift, Function.comp_apply, law, Real.exp_sub, Real.exp_log (hpos n i),
    Real.exp_log (hw i)]
  field_simp [(hw i).ne']

/-- The row derivative on the index set of nonzero coefficients. -/
theorem lift_deriv {a z x : P → ℝ} {q : ℝ} (hx : ∀ j, 0 < x j) :
    HasFDerivAt (lift q a z)
      (lift q a z x • ∑ j, a j • ((x j)⁻¹ •
        (ContinuousLinearMap.proj j : (P → ℝ) →L[ℝ] ℝ))) x := by
  have h : HasFDerivAt (fun v : P → ℝ => ∑ j, a j * (log (v j) - log (z j)))
      (∑ j, a j • ((x j)⁻¹ • (ContinuousLinearMap.proj j : (P → ℝ) →L[ℝ] ℝ))) x := by
    refine HasFDerivAt.fun_sum fun j _ => ?_
    exact (((hasFDerivAt_apply (𝕜 := ℝ) j x).log (hx j).ne').sub_const
      (log (z j))).const_mul (a j)
  simpa only [lift, mul_smul] using! h.exp.const_mul q

theorem lift_entry [DecidableEq P] {a z x : P → ℝ} {q : ℝ} (hx : ∀ j, 0 < x j) (i : P) :
    fderiv ℝ (lift q a z) x (Pi.single i 1) = a i * (lift q a z x / x i) := by
  rw [(lift_deriv hx).fderiv]
  simp [Pi.single_apply]
  ring

private theorem log_gap {x z u ρ : ℝ} (hu : 0 < u) (hρ : 0 ≤ ρ)
    (hx : u/2 ≤ x) (hz : u/2 ≤ z) (h : |x-z| ≤ ρ) :
    |log x - log z| ≤ 2*ρ/u := by
  have step (v w : ℝ) (hv : u/2 ≤ v) (hw : u/2 ≤ w) (hd : v-w ≤ ρ) :
      log v - log w ≤ 2*ρ/u := by
    have hv' : 0 < v := by linarith
    have hw' : 0 < w := by linarith
    rw [← Real.log_div hv'.ne' hw'.ne']
    refine (Real.log_le_sub_one_of_pos (div_pos hv' hw')).trans ?_
    calc
      v / w - 1 = (v-w) / w := by field_simp
      _ ≤ ρ / (u/2) := div_le_div₀ hρ hd (by positivity) hw
      _ = 2*ρ/u := by ring
  exact abs_sub_le_iff.mpr ⟨step _ _ hx hz (abs_le.mp h).2,
    step _ _ hz hx (by linarith [(abs_le.mp h).1])⟩

private theorem exp_gap {a z x : P → ℝ} {u ρ K : ℝ} (hu : 0 < u) (hρ : 0 ≤ ρ)
    (hK : ∑ j, |a j| ≤ K) (hr : 4*(K+1)*ρ < u)
    (hx : ∀ j, u/2 ≤ x j) (hz : ∀ j, u/2 ≤ z j) (h : ∀ j, |x j - z j| ≤ ρ) :
    |exp (∑ j, a j * (log (x j) - log (z j))) - 1| ≤ 4*K*ρ/u := by
  let W := ∑ j, a j * (log (x j) - log (z j))
  have hW : |W| ≤ K * (2*ρ/u) := by
    unfold W
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ j, |a j| * (2*ρ/u) := by
        apply Finset.sum_le_sum
        intro j _
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (log_gap hu hρ (hx j) (hz j) (h j)) (abs_nonneg _)
      _ ≤ _ := by rw [← Finset.sum_mul]; exact mul_le_mul_of_nonneg_right hK (by positivity)
  have hW' : |W| ≤ 1 := by
    refine hW.trans ?_
    rw [← mul_div_assoc, div_le_iff₀ hu]
    linarith
  refine (Real.abs_exp_sub_one_le hW').trans ?_
  linarith [show 2 * (K * (2 * ρ / u)) = 4*K*ρ/u by ring]

private theorem scaled_gap {q p x w u ρ K E : ℝ} (hu : 0 < u) (hu₁ : u ≤ 1)
    (hρ : 0 ≤ ρ) (hk : 0 ≤ K) (hq : |q| ≤ 1) (hp : |p| ≤ 1) (hd : |q-p| ≤ ρ)
    (hx : u/2 ≤ x) (hw : u ≤ w) (hwx : |x-w| ≤ ρ)
    (hE : |E-1| ≤ 4*K*ρ/u) :
    |q*E/x - p/w| ≤ (8*K+4)*ρ/u^2 := by
  have hxp : 0 < x := by linarith
  have hwp : 0 < w := hu.trans_le hw
  have hc : ρ ≤ ρ/u := (le_div_iff₀ hu).mpr (mul_le_of_le_one_right hρ hu₁)
  have h₁ : |q*(E-1)| ≤ 4*K*ρ/u := by
    rw [abs_mul]
    exact (mul_le_of_le_one_left (abs_nonneg _) hq).trans hE
  have h₂ : |p*(w-x)/w| ≤ ρ/u := by
    rw [abs_div, abs_mul, abs_of_pos hwp, abs_sub_comm w x]
    exact div_le_div₀ hρ ((mul_le_of_le_one_left (abs_nonneg _) hp).trans hwx) hu hw
  have eq : q*E/x-p/w = (q*(E-1)+(q-p)+p*(w-x)/w)/x := by
    field_simp
    ring
  rw [eq, abs_div, abs_of_pos hxp]
  calc
    _ ≤ (4*K*ρ/u + ρ/u + ρ/u)/(u/2) :=
      div_le_div₀ (by positivity) ((abs_add_le _ _).trans
        (add_le_add ((abs_add_le _ _).trans (add_le_add h₁ (hd.trans hc))) h₂))
        (by positivity) hx
    _ = (8*K+4)*ρ/u^2 := by field_simp; ring

/-- The total derivative error for one reconstructed row. Use the index
type P of retained coordinates with nonzero exponents for this row.
The center has uncertainty δ, the return radius is r, and S is the grid
scale. The last term counts one downward rounding per retained entry. -/
theorem lift_row_error [DecidableEq P] {a z w x : P → ℝ} {p q K u δ r S : ℝ}
    (hS : 0 < S) (hu : 0 < u) (hu₁ : u ≤ 1) (hr : 0 ≤ r) (hδ : 0 ≤ δ)
    (hK : ∑ j, |a j| ≤ K) (hsmall : 4*(K+1)*(r+δ) < u)
    (hq : |q| ≤ 1) (hp : |p| ≤ 1) (hd : |q-p| ≤ δ)
    (hw : ∀ j, u ≤ w j) (hz : ∀ j, |z j - w j| ≤ δ) (hx : ∀ j, |x j - z j| ≤ r) :
    ∑ j, |fderiv ℝ (lift q a z) x (Pi.single j 1) - Propagation.down S (a j * p / w j)| ≤
      20*(K+1)^2*(r+δ)/u^2 + Fintype.card P * (1/S) := by
  have hk : 0 ≤ K := (Finset.sum_nonneg (fun j _ => abs_nonneg (a j))).trans hK
  have hρ : 0 ≤ r+δ := by positivity
  have hhalf : r+δ ≤ u/2 := by nlinarith [mul_nonneg hk hρ]
  have hdist (j : P) : |x j - w j| ≤ r+δ :=
    (abs_sub_le _ (z j) _).trans (add_le_add (hx j) (hz j))
  have hxl (j : P) : u/2 ≤ x j := by linarith [(abs_le.mp (hdist j)).1, hw j]
  have hzl (j : P) : u/2 ≤ z j := by linarith [(abs_le.mp (hz j)).1, hw j]
  have hx' (j : P) : 0 < x j := by linarith [hxl j]
  have hE := exp_gap hu hρ hK hsmall hxl hzl
    (fun j => (hx j).trans (le_add_of_nonneg_right hδ))
  let E := (8*K+4)*(r+δ)/u^2
  have he : 0 ≤ E := by unfold E; positivity
  have hsc (j : P) : |lift q a z x / x j - p/w j| ≤ E :=
    scaled_gap hu hu₁ hρ hk hq hp (hd.trans (le_add_of_nonneg_left hr)) (hxl j) (hw j)
      (hdist j) hE
  have hcmp : K*E ≤ 20*(K+1)^2*(r+δ)/u^2 := by
    unfold E
    rw [← mul_div_assoc, ← mul_assoc]
    exact div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_right (by nlinarith [sq_nonneg K]) hρ) (sq_nonneg _)
  calc
    _ ≤ ∑ j, (|a j| * E + 1/S) := by
      apply Finset.sum_le_sum
      intro j _
      rw [lift_entry hx']
      refine (abs_sub_le _ (a j*p/w j) _).trans (add_le_add ?_ (Propagation.down_error hS _))
      rw [mul_div_assoc, ← mul_sub, abs_mul]
      exact mul_le_mul_of_nonneg_left (hsc j) (abs_nonneg _)
    _ ≤ _ := by
      rw [Finset.sum_add_distrib, ← Finset.sum_mul]
      exact add_le_add ((mul_le_mul_of_nonneg_right hK he).trans hcmp) (by simp)

end Reconstruction

/-! ## From local certificates to the finite reduction -/
namespace Priority

open GlobalReduction

variable {I J : Type*} [Fintype I] [Fintype J] [Nonempty J]

private theorem has_pick (M : I → J → ℝ) (p : J → ℕ) (v : I → ℝ) :
    ∃ j, Maximizing M v j ∧ ∀ k, Maximizing M v k → p j ≤ p k := by
  classical
  obtain ⟨t,_,ht⟩ := Finset.exists_max_image Finset.univ (edge M v) Finset.univ_nonempty
  let S := Finset.univ.filter (Maximizing M v)
  have h (k : J) : k ∈ S ↔ Maximizing M v k := by simp [S]
  have ht' : t ∈ S := (h t).mpr fun k => ht k (Finset.mem_univ k)
  obtain ⟨j,hj,hp⟩ := Finset.exists_min_image S p ⟨t, ht'⟩
  exact ⟨j,(h j).mp hj,fun k hk => hp k ((h k).mpr hk)⟩

noncomputable def pick (M : I → J → ℝ) (p : J → ℕ) (v : I → ℝ) : J :=
  Classical.choose (has_pick M p v)

theorem pick_spec (M : I → J → ℝ) (p : J → ℕ) (v : I → ℝ) :
    Maximizing M v (pick M p v) ∧ ∀ k, Maximizing M v k → p (pick M p v) ≤ p k :=
  Classical.choose_spec (has_pick M p v)

theorem pick_eq {M : I → J → ℝ} {p : J → ℕ} {v : I → ℝ} {j : J}
    (hp : Function.Injective p) (hj : Maximizing M v j)
    (ht : ∀ k, Maximizing M v k → p j ≤ p k) : pick M p v = j :=
  hp (le_antisymm ((pick_spec M p v).2 j hj) (ht _ (pick_spec M p v).1))

noncomputable def advance (M : I → J → ℝ) (p : J → ℕ) (v : I → ℝ) : I → ℝ :=
  update M v (pick M p v)

noncomputable def orbit (M : I → J → ℝ) (p : J → ℕ) (n : ℕ) : I → ℝ :=
  (advance M p)^[n] (uniform I)

theorem shift (M : I → J → ℝ) (p : J → ℕ) (s h : ℕ) :
    orbit M p (s+h) = (advance M p)^[h] (orbit M p s) := by
  rw [Nat.add_comm]
  exact Function.iterate_add_apply _ _ _ _

theorem trajectory [Nonempty I] {M : I → J → ℝ} (hs : SignMatrix M)
    (hm : MixedColumns M) (p : J → ℕ) :
    Trajectory M (orbit M p) (pick M p ∘ orbit M p) := by
  have hst (n : ℕ) : Distribution (orbit M p n) ∧ Positive (orbit M p n) := by
    induction n with
    | zero => exact ⟨uniform_distribution, uniform_positive⟩
    | succ n ih =>
      rw [shift]
      have hr : Regular M (orbit M p n) (pick M p (orbit M p n)) :=
        regular_of_positive hs hm ih.1 ih.2
      exact ⟨update_distribution hs hr ih.1, update_positive hs hr ih.2⟩
  exact ⟨fun n => (hst n).1, fun n => (pick_spec M p _).1,
    fun n => regular_of_positive hs hm (hst n).1 (hst n).2, fun n => shift M p n 1⟩


section Prefix

variable {R : Type*} [Fintype R] [DecidableEq R]

omit [Nonempty J] [Fintype J] in
/-- Uniform initialization makes rows with identical mistake histories
exactly equal, even if a numerical enclosure has appreciable width. -/
theorem same_history {M : I → J → ℝ} {w : ℕ → I → ℝ} {c : ℕ → J}
    (ht : Trajectory M w c) (hw : w 0 = uniform I) {i j : I} (t : ℕ)
    (hh : ∀ k < t, M i (c k) = M j (c k)) : w t i = w t j := by
  induction t with
  | zero => rw [hw]; rfl
  | succ t ih =>
    rw [ht.step]
    simp only [update, ih (fun k hk => hh k (by omega)), hh t (by omega)]

/-- An exchange of rows with identical past signs certifies a true tie. -/
theorem exchange_tie {F : Finset (Finset R)} {w : ℕ → R → ℝ} {c : ℕ → ↥F}
    (ht : Trajectory (matrix F) w c) (hw : w 0 = uniform R) {i j : R} (t : ℕ)
    (hh : ∀ k < t, i ∈ (c k).val ↔ j ∈ (c k).val)
    {A B : Finset R} (hi : A \ B = {i}) (hj : B \ A = {j}) :
    ∑ k ∈ A, w t k = ∑ k ∈ B, w t k := by
  have h := same_history ht hw (i := i) (j := j) t
    (fun k hk => by simp only [matrix, hh k hk])
  apply sub_eq_zero.mp
  rw [Propagation.cancel_overlap, hi, hj, Finset.sum_singleton, Finset.sum_singleton, h, sub_self]

theorem edge_eq {F : Finset (Finset R)} {v : R → ℝ} (hv : Distribution v) (j : ↥F) :
    edge (matrix F) v j = 1 - 2 * ∑ i ∈ j.val, v i := by
  have eq (i : R) : v i * matrix F i j =
      v i - 2 * (if i ∈ j.val then v i else 0) := by
    unfold matrix
    split <;> ring
  simp only [edge, eq]
  rw [Finset.sum_sub_distrib, hv.2, ← Finset.mul_sum, ← Finset.sum_filter]
  simp

/-- To certify a prefix decision for a fixed tie order, it suffices
to prove strict interval separation or equality with priority. -/
theorem pick_interval {F : Finset (Finset R)} [Nonempty ↥F]
    {p : ↥F → ℕ} (hp : Function.Injective p) {v lo hi : R → ℝ}
    (hv : Distribution v) (hl : ∀ i, lo i ≤ v i) (hu : ∀ i, v i ≤ hi i)
    (j : ↥F) (h : ∀ k : ↥F, (∑ i ∈ j.val, hi i) < ∑ i ∈ k.val, lo i ∨
      ((∑ i ∈ j.val, v i) = ∑ i ∈ k.val, v i) ∧ p j ≤ p k) :
    pick (matrix F) p v = j := by
  have alt (k : ↥F) : edge (matrix F) v k < edge (matrix F) v j ∨
      edge (matrix F) v k = edge (matrix F) v j ∧ p j ≤ p k := by
    rw [edge_eq hv, edge_eq hv]
    rcases h k with hs|⟨he,hp'⟩
    · have h₁ := Finset.sum_le_sum (s := j.val) fun i _ => hu i
      have h₂ := Finset.sum_le_sum (s := k.val) fun i _ => hl i
      left
      linarith
    · exact Or.inr ⟨by rw [he],hp'⟩
  refine pick_eq hp (fun k => ?_) (fun k hk => ?_)
  · exact (alt k).elim le_of_lt (fun h => h.1.le)
  · exact ((alt k).resolve_left (not_lt.mpr (hk j))).2

/-- The interval product for a single positive sign group. -/
theorem prefix_row {x m l u a b S : ℝ} (hS : 0 < S) (hl : 0 ≤ l) (hlx : l ≤ x)
    (hxu : x ≤ u) (ha : 0 < a) (ham : a ≤ m) (hmb : m ≤ b) :
    Propagation.down S (l * Propagation.down S (1/(2*b))) ≤ x/(2*m) ∧
    x/(2*m) ≤ Propagation.up S (u * Propagation.up S (1/(2*a))) := by
  have hd (v : ℝ) : Propagation.down S v ≤ v := (div_le_iff₀ hS).mpr
    (by simpa only [mul_comm v S] using Int.floor_le (S*v))
  have hp := ha.trans_le ham
  have hb := hp.trans_le hmb
  have hx := hl.trans hlx
  rw [show x/(2*m) = x*(1/(2*m)) by ring]
  constructor
  · exact (hd _).trans ((mul_le_mul_of_nonneg_left (hd _) hl).trans
      (mul_le_mul hlx (div_le_div₀ zero_le_one le_rfl (by positivity) (by linarith))
        (by positivity) hx))
  · apply le_trans _ (Propagation.le_up hS _)
    exact mul_le_mul hxu ((div_le_div₀ zero_le_one le_rfl (by positivity : 0 < 2*a)
      (by linarith : 2*a ≤ 2*m)).trans (Propagation.le_up hS _)) (by positivity) (hx.trans hxu)

end Prefix

/-- A local witness uses only a finite prefix and a single finite return.
The condition on the region quantifies over input states, never over an
unbounded sequence of future times. -/
structure LocalReturn (M : I → J → ℝ) where
  signs : SignMatrix M
  mixed : MixedColumns M
  priority : J → ℕ
  injective : Function.Injective priority
  start : ℕ
  period : ℕ
  positive : 0 < period
  word : ℕ → J
  core : Set I
  region : Set (I → ℝ)
  entry : orbit M priority start ∈ region
  dim : ℕ
  retained : (I → ℝ) → (Fin dim → ℝ)
  extra : (I → ℝ) → ℝ
  readout : (Fin dim → ℝ) → I → ℝ
  ideal : (Fin dim → ℝ) → Fin dim → ℝ
  center : Fin dim → ℝ
  radius : ℝ
  slope : ℝ
  drift : ℝ
  forcing : ℝ
  bound : ℝ
  rate : ℝ
  cost : ℝ
  estimates : ReturnBounds ideal center radius slope drift forcing bound rate
  continuity : ContinuousOn readout (closedBall center radius)
  support : ∀ p ∈ closedBall center radius, ideal p = p → ∀ i ∉ core, readout p i = 0
  regular : ∀ p ∈ closedBall center radius, ideal p = p →
    ∀ n < period, Regular M (wordState M word (readout p) n) (word n)
  domain : ∀ v ∈ region,
    retained v ∈ closedBall center radius ∧ 0 ≤ extra v ∧ extra v ≤ bound ∧
    dist (readout (retained v)) v ≤ cost * extra v
  columns : ∀ v ∈ region, ∀ n < period, ∀ i ∈ core,
    M i (pick M priority ((advance M priority)^[n] v)) = M i (word n)
  oneReturn : ∀ v ∈ region, let u := (advance M priority)^[period] v
    u ∈ region ∧ dist (retained u) (ideal (retained v)) ≤ forcing * extra v ∧
    extra u ≤ rate * extra v

theorem LocalReturn.cycles [Nonempty I] {M : I → J → ℝ} (H : LocalReturn M) :
    Cycles M := by
  let w := orbit M H.priority
  let v := fun k => w (H.start + k*H.period)
  have hs (k : ℕ) : v (k+1) = (advance M H.priority)^[H.period] (v k) := by
    simp only [v, w, Nat.succ_mul, ← Nat.add_assoc]
    exact shift _ _ _ _
  have hmem (k : ℕ) : v k ∈ H.region := by
    induction k with
    | zero => simpa [v,w] using H.entry
    | succ k ih => rw [hs]; exact (H.oneReturn _ ih).1
  have hd := fun k => H.domain _ (hmem k)
  have hr : RunBounds H.ideal H.center H.radius H.forcing H.bound H.rate
      (H.retained ∘ v) (H.extra ∘ v) := by
    refine ⟨(hd 0).1, (hd 0).2.2.1, fun k => (hd k).2.1, ?_⟩
    intro k _ _
    simp only [Function.comp_apply, hs]
    exact (H.oneReturn _ (hmem k)).2
  have ht := trajectory H.signs H.mixed H.priority
  refine ⟨w, pick M H.priority ∘ w, H.priority, H.injective, rfl, ht, ?_, ?_⟩
  · exact fun t => (pick_spec M H.priority (w t)).2
  refine finiteCycle_of_variants (a := H.start) H.estimates hr H.signs ht H.positive
    H.word H.core H.readout H.cost H.continuity (fun k _ _ => (hd k).2.2.2)
    H.support ?_ H.regular
  intro n hn k i hi
  rw [Function.comp_apply, shift]
  exact H.columns _ (hmem k) n hn i hi

variable {R : Type*} [Fintype R] [DecidableEq R]

/-- Remaining finite tasks for one row count. Every possible reduced
family must be represented and each representative needs local data. -/
def Covered (R : Type*) [Fintype R] [DecidableEq R] : Prop :=
  ∃ W : Finset (Finset (Finset R)),
    OnCandidates (fun F => ∃ G ∈ W, Represents F G) ∧
    ∀ G ∈ W, ∃ _h : Nonempty ↥G, Nonempty (LocalReturn (matrix G))

theorem of_covered [Nonempty R] (hc : Covered R) : ReducedCases R := by
  obtain ⟨W,hcov,hw⟩ := hc
  apply ofRepresentatives W hcov
  intro G hG
  obtain ⟨_,⟨H⟩⟩ := hw G hG
  exact H.cycles

/-- The only remaining inputs are the finite families and their
local return certificates for row counts four, five and six. -/
theorem through_six_of_local_returns [Nonempty I]
    (hc : ∀ n, 4 ≤ n → n ≤ 6 → Covered (Fin n))
    (hI : Fintype.card I ≤ 6) {M : I → J → ℝ} (hs : SignMatrix M)
    (hn : ∀ j, ∃ i, M i j = -1) (hm : 0 < weakLearningMargin M) : Cycles M := by
  refine throughSix_of_four_to_six ?_ hI hs hn hm
  intro n hn' h
  let _ : Nonempty (Fin n) := ⟨⟨0, by omega⟩⟩
  exact of_covered (hc n hn' h)

end Priority


end AdaBoost.GlobalConvergence
