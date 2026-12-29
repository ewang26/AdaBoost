import Minimum.GlobalThree

/-!
# Four rows

Every positive-margin family of minimal error sets on four rows consists of
some singletons and every pair among the remaining rows. Exactly four
families survive up to relabeling. A pair of singletons and its complementary
pair is a three-state process with a duplicated row.
-/
namespace AdaBoost.GlobalReduction.Four

abbrev R := Fin 4
abbrev Family := Finset (Finset R)

def form (S : Finset R) : Family :=
  Finset.univ.filter (fun t =>
    (t.card = 1 ∧ ∀ i ∈ t, i ∈ S) ∨ (t.card = 2 ∧ ∀ i ∈ t, i ∉ S))

theorem mem_form {S t : Finset R} : t ∈ form S ↔
    (t.card = 1 ∧ ∀ i ∈ t, i ∈ S) ∨ (t.card = 2 ∧ ∀ i ∈ t, i ∉ S) := by
  simp only [form, Finset.mem_filter, Finset.mem_univ, true_and]

/-- Every pair of unused rows must occur. Test its complement. -/
theorem unused_pair {F : Family} (hval : ∀ s ∈ F, s.Nonempty ∧ s ≠ Finset.univ)
    (hp : ∀ a b : R, ∃ s ∈ F, a ∉ s ∧ b ∉ s)
    {t : Finset R} (hc : t.card = 2) (hn : ∀ i ∈ t, ({i} : Finset R) ∉ F) :
    t ∈ F := by
  have hcomp : tᶜ.card = 2 := by simp [Finset.card_compl, hc, R]
  obtain ⟨a, b, _, hab⟩ := Finset.card_eq_two.mp hcomp
  obtain ⟨s, hs, ha, hb⟩ := hp a b
  have hsub : s ⊆ t := by
    intro i hi
    by_contra hh
    have h : i ∈ tᶜ := Finset.mem_compl.mpr hh
    rw [hab, Finset.mem_insert, Finset.mem_singleton] at h
    rcases h with rfl | rfl
    · exact ha hi
    · exact hb hi
  have hpos := Finset.card_pos.mpr (hval s hs).1
  have hne : s.card ≠ 1 := by
    intro he
    obtain ⟨i, rfl⟩ := Finset.card_eq_one.mp he
    exact hn i (hsub (by simp)) hs
  have he := Finset.eq_of_subset_of_card_le hsub (by omega)
  exact he ▸ hs

theorem shape {F : Family}
    (ha : IsAntichain (· ⊆ ·) (F : Set (Finset R)))
    (hv : ∀ s ∈ F, s.Nonempty ∧ s ≠ Finset.univ)
    (hp : ∀ a b : R, ∃ s ∈ F, a ∉ s ∧ b ∉ s) (hpass : Passes F) :
    ∃ S : Finset R, S.Nonempty ∧ F = form S := by
  let S : Finset R := Finset.univ.filter (fun i => ({i} : Finset R) ∈ F)
  have mem (i : R) : i ∈ S ↔ ({i} : Finset R) ∈ F := by simp [S]
  refine ⟨S, ?_, ?_⟩
  · obtain ⟨s, hs, h⟩ := hpass (fun _ => 1) (by simp [R]) (by simp [R])
    have hpos := Finset.card_pos.mpr (hv s hs).1
    simp [R] at h
    obtain ⟨i, rfl⟩ := Finset.card_eq_one.mp (show s.card = 1 by omega)
    exact ⟨i, (mem i).mpr hs⟩
  ext t
  rw [mem_form]
  constructor
  · intro ht
    by_cases hone : t.card = 1
    · obtain ⟨i, rfl⟩ := Finset.card_eq_one.mp hone
      exact Or.inl ⟨hone, by simpa only [Finset.mem_singleton, forall_eq] using (mem i).mpr ht⟩
    have hpos := Finset.card_pos.mpr (hv t ht).1
    have hnot (i : R) (hi : i ∈ t) : ({i} : Finset R) ∉ F := by
      intro hs
      exact ha hs ht (fun e => hone (Finset.card_eq_one.mpr ⟨i,e.symm⟩))
        (Finset.singleton_subset_iff.mpr hi)
    obtain ⟨u, hus, hcu⟩ := Finset.exists_subset_card_eq (show 2 ≤ t.card by omega)
    have hu := unused_pair hv hp hcu (fun i hi => hnot i (hus hi))
    have he : u = t := by
      by_contra h
      exact ha hu ht h hus
    exact Or.inr ⟨he ▸ hcu, fun i hi hh => hnot i hi ((mem i).mp hh)⟩
  · rintro (⟨h1, hs⟩ | ⟨h2, hs⟩)
    · obtain ⟨i, rfl⟩ := Finset.card_eq_one.mp h1
      exact (mem i).mp (hs i (by simp))
    · exact unused_pair hv hp h2 (fun i hi hh => hs i hi ((mem i).mpr hh))

theorem permutes {S T : Finset R} (h : S.card = T.card) :
    ∃ e : R ≃ R, ∀ i, i ∈ S ↔ e i ∈ T := by
  have h' : Sᶜ.card = Tᶜ.card := by rw [Finset.card_compl, Finset.card_compl, h]
  let e := finSumEquivOfFinset h h'
  let d := finSumEquivOfFinset (rfl : T.card = T.card) (rfl : Tᶜ.card = Tᶜ.card)
  refine ⟨e.symm.trans d, ?_⟩
  intro i
  obtain ⟨j, rfl⟩ := e.surjective i
  rw [Equiv.trans_apply, Equiv.symm_apply_apply]
  cases j with
  | inl a => exact iff_of_true (S.orderEmbOfFin_mem h a) (T.orderEmbOfFin_mem rfl a)
  | inr a =>
    exact iff_of_false (Finset.mem_compl.mp (Sᶜ.orderEmbOfFin_mem h' a))
      (Finset.mem_compl.mp (Tᶜ.orderEmbOfFin_mem rfl a))

theorem representative {S T : Finset R} (h : S.card = T.card) :
    Represents (form S) (form T) := by
  obtain ⟨e, he⟩ := permutes h
  have hh (t : Finset R) : t ∈ form T ↔ e.symm.finsetCongr t ∈ form S := by
    rw [mem_form, mem_form, Equiv.finsetCongr_apply, Finset.card_map]
    have eqv (i : R) : e.symm i ∈ S ↔ i ∈ T := by rw [he, Equiv.apply_symm_apply]
    simp only [Finset.forall_mem_map, Equiv.coe_toEmbedding, eqv]
  refine ⟨e, Equiv.subtypeEquiv e.symm.finsetCongr hh, ?_⟩
  intro i s
  change i ∈ s.val.map e.symm.toEmbedding ↔ e i ∈ s.val
  rw [Finset.mem_map_equiv, Equiv.symm_symm]

def one := form {0}
def two := form {0,1}
def three := form {0,1,2}
def four := form {0,1,2,3}

theorem classification : OnCandidates (fun F : Family =>
    Represents F one ∨ Represents F two ∨ Represents F three ∨ Represents F four) := by
  intro F _ ha hv _ hp hpass
  obtain ⟨S,hS,rfl⟩ := shape ha hv hp hpass
  have hu : S.card ≤ 4 := by simpa [R] using Finset.card_le_univ S
  have hl := Finset.card_pos.mpr hS
  interval_cases h : S.card
  · exact Or.inl (representative (h.trans (by decide)))
  · exact Or.inr (Or.inl (representative (h.trans (by decide))))
  · exact Or.inr (Or.inr (Or.inl (representative (h.trans (by decide)))))
  · exact Or.inr (Or.inr (Or.inr (representative (h.trans (by decide)))))


theorem table {F : Family} {n : ℕ} [NeZero n] (c : Fin n → Finset R)
    (hinj : ∀ i j, c i = c j → i = j) (hmem : ∀ j, c j ∈ F)
    (hcov : ∀ s ∈ F, ∃ j, s = c j) {A : R → Fin n → ℝ}
    (hA : ∀ i j, (if i ∈ c j then (-1 : ℝ) else 1) = A i j)
    (hc : Cycles A) : Cycles (matrix F) := by
  let f : Fin n → ↥F := fun j => ⟨c j, hmem j⟩
  have hf : Function.Injective f := fun i j h => hinj i j (congrArg Subtype.val h)
  refine liftCycles hf hA ?_ hc
  intro s
  obtain ⟨j, hj⟩ := hcov s.val s.property
  refine ⟨j, ?_⟩
  intro i
  rw [matrix, hj, hA]

namespace Split

/-- The two duplicated rows play the role of row zero. -/
def row : R → Fin 3 := ![1, 2, 0, 0]
noncomputable def game (i : R) (j : Fin 3) : ℝ := Three.game (row i) j
noncomputable def lift (w : Fin 3 → ℝ) : R → ℝ := ![w 1, w 2, w 0 / 2, w 0 / 2]

theorem edge_lift (w : Fin 3 → ℝ) (j : Fin 3) :
    edge game (lift w) j = edge Three.game w j := by
  simp [edge, game, lift, row, R, Three.R, Fin.sum_univ_succ]
  ring

theorem lift_dist {w : Fin 3 → ℝ} (hw : Distribution w) : Distribution (lift w) := by
  constructor
  · intro i
    fin_cases i <;> simp [lift] <;> linarith [hw.1 0, hw.1 1, hw.1 2]
  · have h := hw.2
    simp [lift, R, Fin.sum_univ_succ] at h ⊢
    linarith

theorem lift_update (w : Fin 3 → ℝ) (j : Fin 3) :
    lift (update Three.game w j) = update game (lift w) j := by
  funext i
  change _ = lift w i / (1 + edge game (lift w) j * game i j)
  rw [edge_lift]
  fin_cases i <;> simp [lift, update, game, row] <;> ring

theorem lift_continuous : Continuous lift := by
  apply continuous_pi
  intro i
  fin_cases i <;> simp [lift] <;> fun_prop

theorem cycle : Cycles game := by
  let w := Three.weights
  let j := Three.phase
  have hd (t : ℕ) := lift_dist (Three.valid t).1
  refine ⟨fun t => lift (w (t+1)), fun t => j (t+1), Fin.val, Fin.val_injective, ?_,
    ⟨fun t => hd (t+1), ?_, ?_, ?_⟩, ?_, ?_⟩
  · change lift (Three.state 1 (1/4)) = uniform R
    funext i
    fin_cases i <;> norm_num [lift, Three.state, show Three.rot 1 = 2 by decide,
      uniform, R, Three.R]
  · intro t k
    rw [edge_lift, edge_lift]
    exact Three.winner (t+1) k
  · intro t
    rw [Regular, edge_lift]
    exact regular_of_positive Three.sign Three.mixed (Three.valid (t+1)).1
      (Three.valid (t+1)).2
  · intro t
    dsimp only [w,j]
    rw [Three.advance (t+1) (Three.valid (t+1)).1, lift_update]
  · intro t k hk
    apply Three.priority
    simpa only [Maximizing, edge_lift] using hk
  · refine ⟨3, by decide, fun i => lift (Three.state (Three.rot i) Three.limit), ?_⟩
    intro i
    have ht : Filter.Tendsto (fun k : ℕ => k*3 + i.val) Filter.atTop Filter.atTop :=
      Filter.tendsto_atTop_mono (fun k => by simp only [id]; omega) Filter.tendsto_id
    have hc : Continuous (Three.state (Three.rot i)) := by
      apply continuous_pi
      intro a
      unfold Three.state
      split_ifs <;> fun_prop
    refine (lift_continuous.continuousAt.tendsto.comp
      (hc.continuousAt.tendsto.comp (Three.scalar_limit.comp ht))).congr'
      (Filter.Eventually.of_forall ?_)
    intro k
    change lift (Three.state (Three.rot i) (Three.scalar (k*3+i.val))) =
      lift (Three.weights (k*3+i.val+1))
    have he : Three.phase (k*3+i.val) = i := by
      apply Fin.ext
      simp only [Three.phase]
      omega
    rw [Three.weights, Three.phase_succ, he]

end Split

theorem two_cycle : Cycles (matrix two) := by
  let c : Fin 3 → Finset R := ![{2,3},{0},{1}]
  refine table c ?_ ?_ ?_ ?_ Split.cycle
  · unfold c; decide
  · unfold c; decide
  · unfold c; decide
  · have eqv : ∀ i j, i ∈ c j ↔ Split.row i = j := by unfold c; decide
    intro i j
    simp only [eqv, Split.game, Three.game]

theorem of_remaining (h1 : Cycles (matrix one))
    (h3 : Cycles (matrix three)) (h4 : Cycles (matrix four)) : ReducedCases (Fin 4) := by
  intro F hF ha hv hn hp hpass
  rcases classification F hF ha hv hn hp hpass with h | h | h | h
  · exact liftRepresentative h h1
  · exact liftRepresentative h two_cycle
  · exact liftRepresentative h h3
  · exact liftRepresentative h h4

end AdaBoost.GlobalReduction.Four
