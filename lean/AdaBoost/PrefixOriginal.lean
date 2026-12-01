import AdaBoost.ConcretePrefix

/-! The strict negation-closed entry certificate also forces the same choices
on the original eight-column matrix. -/

namespace AdaBoost.ConcretePrefix

theorem choices_are_original :
    ∀ j ∈ choices, ∃ k : CompactColumn, columns j = Sum.inl k := by
  decide

private theorem forced_original
    {a endpoint : Fin 20 → ℝ} {word : List (Fin 16)}
    (run : Prefix.StrictRun gap signs a word endpoint)
    {states : ℕ → CompactRow → ℝ} {select : ℕ → CompactColumn}
    (tr : Trajectory M0 states select) {t : ℕ} (ht : states t ∘ rows = a)
    (honly : ∀ u ∈ word, ∃ k : CompactColumn, columns u = .inl k) :
    states (t + word.length) ∘ rows = endpoint ∧
      ∀ k : Fin word.length, Sum.inl (select (t + k.val)) = columns (word[k.val]) := by
  induction run generalizing t with
  | nil a =>
    exact ⟨by simpa using ht, fun k => Fin.elim0 k⟩
  | @cons a endpoint word j _ strict _ ih =>
    obtain ⟨c, hc⟩ := honly j (List.mem_cons_self (a := j) (l := word))
    have hdist : Distribution (states t ∘ rows) :=
      ⟨fun i => (tr.distribution t).1 (rows i), (rows.sum_comp (states t)).trans (tr.distribution t).2⟩
    have hedge (u : Fin 16) :
        edge (augment M0) (states t) (columns u) =
          2 * Prefix.mass (fun i => signs i u) a - 1 := by
      rw [← edge_flatten, show flatMatrix = (fun i j => if signs i j then 1 else -1) from rfl,
        edge_mass signs _ hdist, ht]
    have hsel : select t = c := by
      apply maximizing_eq_of_strict (tr.maximizing t)
      intro k hk
      let u : Fin 16 := columns.symm (.inl k)
      have hu : columns u = .inl k := columns.apply_symm_apply _
      have hne : u ≠ j := by
        intro he
        apply hk
        have h := he ▸ hu
        rw [hc] at h
        exact (Sum.inl.inj h).symm
      have he1 := hedge u
      have he2 := hedge j
      rw [hu, edge_augment_inl] at he1
      rw [hc, edge_augment_inl] at he2
      have hgap : 0 ≤ (gap : ℝ) := by norm_num [gap]
      linarith [strict u hne]
    have hnext : states (t + 1) ∘ rows = Prefix.next signs a j := by
      rw [← ht, next_eq_update signs hdist j]
      funext i
      change states (t + 1) (rows i) = update flatMatrix (states t ∘ rows) j i
      rw [tr.step t, hsel]
      unfold update
      rw [edge_flatten, hc, edge_augment_inl]
      simp only [flatMatrix, flatten_matrix, hc, augment, Sum.elim_inl, Function.comp_apply]
    obtain ⟨hend, hrest⟩ := ih hnext (fun u hu => honly u (List.mem_cons_of_mem j hu))
    constructor
    · simpa only [List.length_cons, Nat.add_assoc, Nat.add_comm 1 word.length] using hend
    · intro k
      refine Fin.cases ?_ (fun l => ?_) k
      · simpa only [Fin.val_zero, Nat.add_zero, List.getElem_cons_zero, hsel] using hc.symm
      · simpa only [Fin.val_succ, Nat.add_assoc, Nat.add_comm 1 l.val, List.getElem_cons_succ]
          using hrest l

/-- Every original-matrix trajectory must use the published prefix choices. -/
theorem all_original_trajectories_choose_prefix {states : ℕ → CompactRow → ℝ}
    {select : ℕ → CompactColumn} (tr : Trajectory M0 states select) (hstart : states 0 = start) :
    ∀ k : Fin choices.length, Sum.inl (select k.val) = columns (choices[k.val]) := by
  obtain ⟨_, run⟩ := strict_prefix
  have h := forced_original run tr (t := 0) (by simp only [hstart]) choices_are_original
  simpa using h.2

/-- Adding the negatives leaves the 140-step entry state unchanged, for any
maximizing choices allowed by either matrix. -/
theorem original_and_augmented_endpoints_equal
    {states originalNext : ℕ → CompactRow → ℝ}
    {select : ℕ → CompactColumn} {selectedNext : ℕ → Column}
    (tr : Trajectory M0 states select) (tr' : Trajectory (augment M0) originalNext selectedNext)
    (hstart : states 0 = start) (hstart' : originalNext 0 = start) :
    states 140 = originalNext 140 := by
  obtain ⟨endpoint, run⟩ := strict_prefix
  have horiginal : states 140 ∘ rows = endpoint := by
    simpa only [choices_length, zero_add] using
      (forced_original run tr (t := 0) (by simp only [hstart]) choices_are_original).1
  have haugmented : originalNext 140 ∘ rows = endpoint := by
    simpa only [choices_length, zero_add] using
      (forced_run run (by norm_num [gap]) (flatten_trajectory tr') (by simp only [hstart'])).1
  funext x
  have h := congrFun (horiginal.trans haugmented.symm) (rows.symm x)
  simpa only [Function.comp_apply, Equiv.apply_symm_apply] using h

/-- In particular the original trajectory's endpoint occurs in at least one
regular augmented trajectory from the same initial product distribution. -/
theorem original_endpoint_of_augmented {states : ℕ → CompactRow → ℝ}
    {select : ℕ → CompactColumn} (tr : Trajectory M0 states select) (hstart : states 0 = start) :
    ∃ w j, Trajectory (augment M0) w j ∧ w 0 = start ∧ w 140 = states 140 := by
  obtain ⟨w, j, h₀, ht⟩ := exists_trajectory (signMatrix_augment signMatrix_M0)
    (mixedColumns_augment mixedColumns_M0) distribution_start positive_start
  exact ⟨w, j, ht, h₀, (original_and_augmented_endpoints_equal tr ht hstart h₀).symm⟩

end AdaBoost.ConcretePrefix
