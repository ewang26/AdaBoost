import AdaBoost.Basic

/-!
# Reduction to a finite family of maximal-edge candidates

For a fixed finite row type, only inclusion-minimal error sets matter.
The reduction retains a single copy of each such set.  A cycling trajectory
for a fixed tie order on the reduced family lifts with the same weights to
a fixed tie order on the full matrix, including duplicate columns.
-/

namespace AdaBoost.GlobalReduction

open scoped BigOperators
variable {I J K : Type*} [Fintype I]

/-- A single fixed total priority order gives a cycling uniform run. -/
def Cycles (M : I → J → ℝ) : Prop :=
  ∃ (w : ℕ → I → ℝ) (j : ℕ → J) (p : J → ℕ),
    Function.Injective p ∧ w 0 = uniform I ∧ Trajectory M w j ∧
    (∀ t k, Maximizing M (w t) k → p (j t) ≤ p k) ∧ FiniteCycle w

/-- A fixed priority on a subfamily extends to the entire column set. -/
theorem extendPriority [Fintype J] [Fintype K] [Nonempty K]
    {f : K → J} (hf : Function.Injective f) {p : K → ℕ} (hp : Function.Injective p) :
    ∃ q : J → ℕ, Function.Injective q ∧
      (∀ k, q (f k) = p k) ∧ (∀ j, j ∉ Set.range f → ∀ k, p k < q j) := by
  classical
  let B := Finset.univ.sup p
  let q : J → ℕ := fun j =>
    if j ∈ Set.range f then p (Function.invFun f j)
    else B + 1 + ((Fintype.equivFin J) j).val
  have hin (k : K) : q (f k) = p k := by
    simp only [q, ite_eq_left (Set.mem_range_self k), Function.leftInverse_invFun hf k]
  have hlt (j : J) (hj : j ∉ Set.range f) (k : K) : p k < q j := by
    have h : p k ≤ B := Finset.le_sup (Finset.mem_univ k)
    simp only [q, ite_eq_right hj]
    omega
  refine ⟨q, ?_, hin, hlt⟩
  intro i j he
  by_cases hi : i ∈ Set.range f
  · obtain ⟨a, rfl⟩ := hi
    by_cases hj : j ∈ Set.range f
    · obtain ⟨b, rfl⟩ := hj
      rw [hin, hin] at he
      exact congrArg f (hp he)
    · rw [hin] at he
      exact ((hlt j hj a).ne he).elim
  · by_cases hj : j ∈ Set.range f
    · obtain ⟨b, rfl⟩ := hj
      rw [hin] at he
      exact ((hlt i hi b).ne he.symm).elim
    · apply (Fintype.equivFin J).injective
      apply Fin.ext
      simpa only [q, ite_eq_right hi, ite_eq_right hj, Nat.add_left_cancel_iff] using he

/-- Dominated columns can be added after the selected representatives in priority order. -/
theorem liftCycles [Fintype J] [Fintype K] [Nonempty K]
    {M : I → J → ℝ} {A : I → K → ℝ} {f : K → J}
    (hf : Function.Injective f) (hrep : ∀ i k, M i (f k) = A i k)
    (hdom : ∀ j, ∃ k, ∀ i, M i j ≤ A i k) (hc : Cycles A) : Cycles M := by
  obtain ⟨w, j, p, hp, h0, hw, ht, hcyc⟩ := hc
  obtain ⟨q, hq, hin, hout⟩ := extendPriority hf hp
  have hedge (v : I → ℝ) (k : K) : edge M v (f k) = edge A v k := by
    simp only [edge, hrep]
  refine ⟨w, f ∘ j, q, hq, h0, ⟨hw.distribution, ?_, ?_, ?_⟩, ?_, hcyc⟩
  · intro t a
    obtain ⟨k, hk⟩ := hdom a
    rw [Function.comp_apply, hedge]
    refine le_trans ?_ (hw.maximizing t k)
    exact Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (hk i) ((hw.distribution t).1 i))
  · intro t
    simpa only [Regular, Function.comp_apply, hedge] using hw.regular t
  · intro t
    rw [hw.step t]
    funext i
    simp only [update, Function.comp_apply, hedge, hrep]
  · intro t a ha
    rw [Function.comp_apply, hin]
    by_cases hr : a ∈ Set.range f
    · obtain ⟨k, rfl⟩ := hr
      rw [hin]
      apply ht
      intro l
      simpa only [hedge] using ha (f l)
    · exact (hout a hr (j t)).le

/-- The edge is positive for some column at every probability distribution. -/
def HasPositiveEdge (M : I → J → ℝ) : Prop :=
  ∀ w, Distribution w → ∃ j, 0 < edge M w j

theorem positiveEdge_of_margin [Fintype J] [Nonempty J] {M : I → J → ℝ}
    (hs : SignMatrix M) (hm : 0 < weakLearningMargin M) : HasPositiveEdge M := by
  have hb : BddBelow {r | ∃ w, Distribution w ∧ maxEdge M w = r} := by
    refine ⟨-1, ?_⟩
    rintro _ ⟨a, ha, rfl⟩
    obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty (edge M a)
    rw [maxEdge, hj]
    have hl : ∑ i, -a i ≤ ∑ i, a i * M i j := by
      apply Finset.sum_le_sum
      intro i _
      rcases hs i j with h | h <;> rw [h] <;> nlinarith [ha.1 i]
    simpa only [Finset.sum_neg_distrib, ha.2, edge] using hl
  intro w hw
  obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty (edge M w)
  have hle : weakLearningMargin M ≤ maxEdge M w := csInf_le hb ⟨w, hw, rfl⟩
  exact ⟨j, lt_of_lt_of_eq (hm.trans_le hle) hj⟩

variable [DecidableEq I]

/-- Encode an error set as one sign column. -/
def matrix (F : Finset (Finset I)) (i : I) (s : ↥F) : ℝ := if i ∈ s.val then -1 else 1

noncomputable def errors (M : I → J → ℝ) (j : J) : Finset I :=
  Finset.univ.filter (fun i => M i j = -1)

omit [DecidableEq I] in
@[simp] theorem mem_errors {M : I → J → ℝ} {j : J} {i : I} :
    i ∈ errors M j ↔ M i j = -1 := by simp [errors]

/-- Restrict a finite family to its inclusion-minimal members. -/
def minimal (A : Finset (Finset I)) : Finset (Finset I) :=
  A.filter (fun s => ∀ t ∈ A, t ⊆ s → t = s)

theorem minimal_subset (A : Finset (Finset I)) {s : Finset I} (hs : s ∈ A) :
    ∃ t ∈ minimal A, t ⊆ s := by
  let L := A.filter (fun t => t ⊆ s)
  obtain ⟨t, ht, hcard⟩ := Finset.exists_min_image L Finset.card
    ⟨s, Finset.mem_filter.mpr ⟨hs, Finset.Subset.refl s⟩⟩
  obtain ⟨htA, hts⟩ := Finset.mem_filter.mp ht
  refine ⟨t, Finset.mem_filter.mpr ⟨htA, ?_⟩, hts⟩
  intro a ha hat
  exact Finset.eq_of_subset_of_card_le hat
    (hcard a (Finset.mem_filter.mpr ⟨ha, Finset.Subset.trans hat hts⟩))

theorem minimal_antichain (A : Finset (Finset I)) :
    IsAntichain (· ⊆ ·) (minimal A : Set (Finset I)) := by
  intro s hs t ht hne hst
  exact hne ((Finset.mem_filter.mp ht).2 s (Finset.mem_filter.mp hs).1 hst)

/-- A positive-margin family passes all integer distribution tests of total at most 12. -/
def Passes (F : Finset (Finset I)) : Prop :=
  ∀ v : I → ℕ, 0 < ∑ i, v i → ∑ i, v i ≤ 12 →
    ∃ s ∈ F, 2 * ∑ i ∈ s, v i < ∑ i, v i

theorem passes_of_positive {F : Finset (Finset I)}
    (h : HasPositiveEdge (matrix F)) : Passes F := by
  intro v hpos _
  let a : I → ℝ := fun i => (v i : ℝ)
  let Z := ∑ i, a i
  have hZ : 0 < Z := by
    change 0 < ∑ i, (v i : ℝ)
    exact_mod_cast hpos
  have hd : Distribution (fun i => a i / Z) := by
    refine ⟨fun i => div_nonneg (by simp [a]) hZ.le, ?_⟩
    rw [← Finset.sum_div]
    exact div_self hZ.ne'
  obtain ⟨s, hs⟩ := h _ hd
  have heq : edge (matrix F) (fun i => a i / Z) s =
      (Z - 2 * ∑ i ∈ s.val, a i) / Z := by
    unfold edge
    have he (i : I) : a i / Z * matrix F i s =
        (a i - 2 * (if i ∈ s.val then a i else 0)) / Z := by
      unfold matrix
      split <;> ring
    simp_rw [he]
    rw [← Finset.sum_div, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_filter]
    simp [Z]
  rw [heq] at hs
  have hn : 2 * ∑ i ∈ s.val, a i < Z :=
    sub_pos.mp ((div_pos_iff_of_pos_right hZ).mp hs)
  refine ⟨s.val, s.property, ?_⟩
  dsimp [Z, a] at hn
  exact_mod_cast hn

/-- A family meeting every error set on a single pair cannot survive the tests. -/
theorem avoids_pair {F : Finset (Finset I)} (hp : Passes F) (a b : I) :
    ∃ s ∈ F, a ∉ s ∧ b ∉ s := by
  let v (i : I) : ℕ := (if i = a then 1 else 0) + (if i = b then 1 else 0)
  have hv : ∑ i, v i = 2 := by simp [v, Finset.sum_add_distrib]
  obtain ⟨s, hs, h⟩ := hp v (by omega) (by omega)
  simp [hv, v, Finset.sum_add_distrib] at h
  refine ⟨s, hs, ?_⟩
  split_ifs at h <;> simp_all

theorem three_columns {F : Finset (Finset I)} (hp : Passes F)
    (hs : ∀ s ∈ F, s.Nonempty ∧ s ≠ Finset.univ) (hF : F.Nonempty) :
    3 ≤ F.card := by
  have hpos := Finset.card_pos.mpr hF
  by_contra! hlt
  have hcases : F.card = 1 ∨ F.card = 2 := by omega
  rcases hcases with h | h
  · obtain ⟨s, rfl⟩ := Finset.card_eq_one.mp h
    obtain ⟨a, ha⟩ := (hs s (by simp)).1
    obtain ⟨t, ht, hta, _⟩ := avoids_pair hp a a
    exact hta ((Finset.mem_singleton.mp ht).symm ▸ ha)
  · obtain ⟨s, t, _, rfl⟩ := Finset.card_eq_two.mp h
    obtain ⟨a, ha⟩ := (hs s (by simp)).1
    obtain ⟨b, hb⟩ := (hs t (by simp)).1
    obtain ⟨u, hu, hua, hub⟩ := avoids_pair hp a b
    simp only [Finset.mem_insert, Finset.mem_singleton] at hu
    rcases hu with rfl | rfl
    · exact hua ha
    · exact hub hb

/-- Restrict a property to the antichains that survive every necessary condition. -/
def OnCandidates {ι : Type*} [Fintype ι] [DecidableEq ι]
    (P : Finset (Finset ι) → Prop) : Prop :=
  ∀ F : Finset (Finset ι), F.Nonempty →
    IsAntichain (· ⊆ ·) (F : Set (Finset ι)) →
    (∀ s ∈ F, s.Nonempty ∧ s ≠ Finset.univ) →
    3 ≤ F.card → (∀ a b : ι, ∃ s ∈ F, a ∉ s ∧ b ∉ s) → Passes F → P F

/-- The remaining obligation is to certify cycling on a finite family. -/
def ReducedCases (ι : Type*) [Fintype ι] [DecidableEq ι] : Prop :=
  OnCandidates (fun F : Finset (Finset ι) => Cycles (matrix F))

theorem reduction_of_positive [Nonempty I] [Fintype J] [Nonempty J]
    {M : I → J → ℝ} (hs : SignMatrix M)
    (hn : ∀ j, ∃ i, M i j = -1) (hm : HasPositiveEdge M)
    (hc : ReducedCases I) : Cycles M := by
  classical
  let A := Finset.univ.image (errors M)
  let F := minimal A
  have cover (j : J) : ∃ s : ↥F, s.val ⊆ errors M j := by
    obtain ⟨s, hsF, hsub⟩ := minimal_subset A
      (Finset.mem_image.mpr ⟨j, Finset.mem_univ _, rfl⟩ : errors M j ∈ A)
    exact ⟨⟨s, hsF⟩, hsub⟩
  have hF : F.Nonempty := by
    obtain ⟨s, _⟩ := cover (Classical.arbitrary J)
    exact ⟨s.val, s.property⟩
  let _ : Nonempty ↥F := hF.to_subtype
  have hcol (s : ↥F) : ∃ j, errors M j = s.val := by
    have hmem : s.val ∈ A := (Finset.mem_filter.mp s.property).1
    obtain ⟨j, _, hj⟩ := Finset.mem_image.mp hmem
    exact ⟨j, hj⟩
  choose f hf using hcol
  have hinj : Function.Injective f := by
    intro s t e
    exact Subtype.ext ((hf s).symm.trans ((congrArg (errors M) e).trans (hf t)))
  have hrep (i : I) (s : ↥F) : M i (f s) = matrix F i s := by
    rw [matrix, ← hf s]
    rcases hs i (f s) with h | h <;> norm_num [h]
  have hdom (j : J) : ∃ s : ↥F, ∀ i, M i j ≤ matrix F i s := by
    obtain ⟨s, hsub⟩ := cover j
    refine ⟨s, ?_⟩
    intro i
    rw [matrix]
    split
    · next h => exact (mem_errors.mp (hsub h)).le
    · rcases hs i j with h | h <;> norm_num [h]
  have hpos : HasPositiveEdge (matrix F) := by
    intro w hw
    obtain ⟨j, hj⟩ := hm w hw
    obtain ⟨s, h⟩ := hdom j
    exact ⟨s, hj.trans_le (Finset.sum_le_sum (fun i _ =>
      mul_le_mul_of_nonneg_left (h i) (hw.1 i)))⟩
  have hp := passes_of_positive hpos
  suffices hproper : ∀ s ∈ F, s.Nonempty ∧ s ≠ Finset.univ by
    exact liftCycles hinj hrep hdom
      (hc F hF (minimal_antichain A) hproper (three_columns hp hproper hF) (avoids_pair hp) hp)
  intro s hsF
  constructor
  · obtain ⟨i, hi⟩ := hn (f ⟨s, hsF⟩)
    refine ⟨i, ?_⟩
    have hj : errors M (f ⟨s, hsF⟩) = s := hf _
    rw [← hj]
    exact mem_errors.mpr hi
  · intro he
    let i := Classical.arbitrary I
    obtain ⟨t, ht, hti, _⟩ := avoids_pair hp i i
    have hts : t ⊆ s := he.symm ▸ Finset.subset_univ t
    have hne : t ≠ s := fun e => hti (by rw [e, he]; exact Finset.mem_univ i)
    exact minimal_antichain A ht hsF hne hts

theorem reduction [Nonempty I] [Fintype J] [Nonempty J]
    {M : I → J → ℝ} (hs : SignMatrix M)
    (hn : ∀ j, ∃ i, M i j = -1) (hm : 0 < weakLearningMargin M)
    (hc : ReducedCases I) : Cycles M :=
  reduction_of_positive hs hn (positiveEdge_of_margin hs hm) hc

theorem small_rows [Nonempty I] (hI : Fintype.card I ≤ 2) : ReducedCases I := by
  intro F _ _ hvalid _ _ hp
  have hz := Fintype.card_pos (α := I)
  obtain ⟨s, hs, h⟩ := hp (fun _ => 1) (by simpa using hz) (by simp; omega)
  have hcard := Finset.card_pos.mpr (hvalid s hs).1
  simp at h
  omega

section Rows
omit [DecidableEq I]
variable [Fintype K]

def reorder (M : I → J → ℝ) (e : I ≃ K) : K → J → ℝ := fun k => M (e.symm k)

theorem distribution_comp (e : I ≃ K) {w : K → ℝ} (hw : Distribution w) :
    Distribution (w ∘ e) :=
  ⟨fun i => hw.1 (e i), (e.sum_comp w).trans hw.2⟩

theorem edge_reorder (M : I → J → ℝ) (e : I ≃ K) (w : K → ℝ) (j : J) :
    edge M (w ∘ e) j = edge (reorder M e) w j := by
  simpa [edge, reorder, Function.comp_def] using
    (e.sum_comp (fun k => w k * M (e.symm k) j))

/-- Row names have no effect on the existence of a cycling fixed priority order. -/
theorem liftRows {M : I → J → ℝ} (e : I ≃ K) (hc : Cycles (reorder M e)) :
    Cycles M := by
  obtain ⟨w, j, p, hp, h0, hw, ht, hcyc⟩ := hc
  refine ⟨fun t => (w t) ∘ e, j, p, hp, ?_,
    ⟨fun t => distribution_comp e (hw.distribution t), ?_, ?_, ?_⟩, ?_, ?_⟩
  · change (w 0) ∘ e = uniform I
    rw [h0]
    funext i
    simp only [uniform, Function.comp_apply, Fintype.card_congr e]
  · intro t k
    simpa only [edge_reorder] using hw.maximizing t k
  · intro t
    simpa only [Regular, edge_reorder] using hw.regular t
  · intro t
    rw [hw.step t]
    funext i
    simp only [Function.comp_apply, update, edge_reorder, reorder, Equiv.symm_apply_apply]
  · intro t k hk
    apply ht
    simpa only [Maximizing, edge_reorder] using hk
  · obtain ⟨h, hh, v, hv⟩ := hcyc
    refine ⟨h, hh, fun i => v i ∘ e, ?_⟩
    intro i
    exact tendsto_pi_nhds.mpr (fun a => tendsto_pi_nhds.mp (hv i) (e a))

/-- Finite outstanding cases on three to six rows. -/
def CertificatesThroughSix : Prop :=
  ∀ n : ℕ, 3 ≤ n → n ≤ 6 → ReducedCases (Fin n)

/-- A proof of the finite certificate obligations suffices for the universal bound. -/
theorem throughSix [Nonempty I] [Fintype J] [Nonempty J]
    (cases : CertificatesThroughSix) (hI : Fintype.card I ≤ 6)
    {M : I → J → ℝ} (hs : SignMatrix M) (hn : ∀ j, ∃ i, M i j = -1)
    (hm : 0 < weakLearningMargin M) : Cycles M := by
  let e := Fintype.equivFin I
  have hc : ReducedCases (Fin (Fintype.card I)) := by
    by_cases hsmall : Fintype.card I ≤ 2
    · let _ : Nonempty (Fin (Fintype.card I)) := ⟨e (Classical.arbitrary I)⟩
      exact small_rows (by simpa using hsmall)
    · exact cases _ (by omega) hI
  let _ : Nonempty (Fin (Fintype.card I)) := ⟨e (Classical.arbitrary I)⟩
  apply liftRows e
  refine reduction_of_positive (fun i j => hs (e.symm i) j) ?_ ?_ hc
  · intro j
    obtain ⟨i, hi⟩ := hn j
    exact ⟨e i, by simpa [reorder] using hi⟩
  · intro w hw
    obtain ⟨j, hj⟩ := positiveEdge_of_margin hs hm _ (distribution_comp e hw)
    exact ⟨j, by simpa only [edge_reorder] using hj⟩

end Rows

/-- An equivalence of incidence matrices allows simultaneous row and column permutations. -/
def Represents (F G : Finset (Finset I)) : Prop :=
  ∃ (e : I ≃ I) (f : ↥G ≃ ↥F), ∀ i s, i ∈ (f s).val ↔ e i ∈ s.val

theorem liftRepresentative {F G : Finset (Finset I)} (hr : Represents F G)
    (hc : Cycles (matrix G)) : Cycles (matrix F) := by
  obtain ⟨e, f, he⟩ := hr
  have hrep (i : I) (s : ↥G) : reorder (matrix F) e i (f s) = matrix G i s := by
    simp only [reorder, matrix, he, Equiv.apply_symm_apply]
  have hdom (t : ↥F) : ∃ s : ↥G, ∀ i, reorder (matrix F) e i t ≤ matrix G i s := by
    obtain ⟨s, rfl⟩ := f.surjective t
    exact ⟨s, fun i => (hrep i s).le⟩
  have hG : Nonempty ↥G := by
    obtain ⟨_, j, _⟩ := hc
    exact ⟨j 0⟩
  exact liftRows e (liftCycles f.injective hrep hdom hc)

/-- Separate the coverage check from the trajectory check for each representative. -/
theorem ofRepresentatives (W : Finset (Finset (Finset I)))
    (cover : OnCandidates (fun F => ∃ G ∈ W, Represents F G))
    (cycles : ∀ G ∈ W, Cycles (matrix G)) : ReducedCases I := by
  intro F hF ha hp hn hpair htest
  obtain ⟨G, hG, hr⟩ := cover F hF ha hp hn hpair htest
  exact liftRepresentative hr (cycles G hG)

end AdaBoost.GlobalReduction
