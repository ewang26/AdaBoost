import AdaBoost.PrefixWitness

/-! Soundness and trajectory consequences of the checked concrete entry prefix. -/

namespace AdaBoost
namespace ConcretePrefix

theorem replay_accepted : result.isSome = true := by
  simp [result_eq_checkedEndpoint]

theorem edge_mass {n m : ℕ} (s : Signs n m) (w : Fin n → ℝ)
    (hw : Distribution w) (j : Fin m) :
    edge (fun i k => if s i k then 1 else -1) w j =
      2 * Prefix.mass (fun i => s i j) w - 1 := by
  calc
    _ = ∑ i, (2 * (if s i j then w i else 0) - w i) := by
      apply Finset.sum_congr rfl
      intro i _
      cases h : s i j <;> simp [h] <;> ring
    _ = _ := by
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hw.2]
      rfl

private theorem mass_complement {n : ℕ} (p : Fin n → Bool) (w : Fin n → ℝ)
    (hw : Distribution w) : Prefix.mass (fun i => !p i) w = 1 - Prefix.mass p w := by
  unfold Prefix.mass
  rw [← hw.2, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  cases h : p i <;> simp [h]

theorem next_eq_update {n m : ℕ} (s : Signs n m) {w : Fin n → ℝ}
    (hw : Distribution w) (j : Fin m) :
    Prefix.next s w j = update (fun i k => if s i k then 1 else -1) w j := by
  funext i
  unfold Prefix.next update
  rw [edge_mass s w hw]
  cases h : s i j
  · have hg : Prefix.signGroup s j i = fun k => !s k j := by
      funext k
      cases h' : s k j <;> simp [Prefix.signGroup, h, h']
    rw [hg, mass_complement _ w hw]
    simp [h]
    ring_nf
  · have hg : Prefix.signGroup s j i = fun k => s k j := by
      funext k
      cases h' : s k j <;> simp [Prefix.signGroup, h, h']
    rw [hg]
    simp [h]

theorem positiveA_sign (i j : Fin 4) : (if positiveA i j then (1 : ℝ) else -1) = LA i j := by
  fin_cases i <;> fin_cases j <;> rfl

theorem positiveB_sign (i : Fin 5) (j : Fin 4) :
    (if positiveB i j then (1 : ℝ) else -1) = LB i j := by
  fin_cases i <;> fin_cases j <;> rfl

private theorem original_sign (i : Fin 20) (j : Fin 4 ⊕ Fin 4) :
    (if original i j then (1 : ℝ) else -1) = M0 (rows i) j := by
  cases j with
  | inl j => exact positiveA_sign _ j
  | inr j => exact positiveB_sign _ j

theorem flatten_matrix (i : Fin 20) (j : Fin 16) :
    (if signs i j then (1 : ℝ) else -1) = augment M0 (rows i) (columns j) := by
  unfold signs augment
  cases columns j with
  | inl k => exact original_sign i k
  | inr k =>
    have h := original_sign i k
    cases hb : original i k <;> simp [hb] at h ⊢ <;> rw [← h] <;> norm_num

private theorem flatten_start (i : Fin 20) : (startingWeight i : ℝ) = start (rows i) := by
  simp only [startingWeight, Rat.cast_div, Rat.cast_mul, Rat.cast_natCast, Rat.cast_ofNat]
  unfold start product a0 b0
  ring

def flatMatrix : Fin 20 → Fin 16 → ℝ :=
  fun i j => if signs i j then 1 else -1

theorem edge_flatten (w : Fin 4 × Fin 5 → ℝ) (j : Fin 16) :
    edge flatMatrix (w ∘ rows) j = edge (augment M0) w (columns j) := by
  unfold edge
  simp only [Function.comp_apply, flatMatrix, flatten_matrix]
  exact Equiv.sum_comp rows (fun i => w i * augment M0 i (columns j))

theorem flatten_trajectory {w : ℕ → (Fin 4 × Fin 5) → ℝ} {j : ℕ → Column}
    (tr : Trajectory (augment M0) w j) :
    Trajectory flatMatrix (fun t => w t ∘ rows) (fun t => columns.symm (j t)) where
  distribution t := ⟨fun i => (tr.distribution t).1 (rows i),
    (Equiv.sum_comp rows (w t)).trans (tr.distribution t).2⟩
  maximizing t k := by
    simpa only [edge_flatten, Equiv.apply_symm_apply] using tr.maximizing t (columns k)
  regular t := by
    simpa only [Regular, edge_flatten, Equiv.apply_symm_apply] using tr.regular t
  step t := by
    funext i
    simp only [Function.comp_apply, update, edge_flatten, Equiv.apply_symm_apply,
      flatMatrix, flatten_matrix]
    exact congrFun (tr.step t) (rows i)

theorem forced_run {n m : ℕ} {s : Signs n m} {δ : ℚ}
    {w w' : Fin n → ℝ} {word : List (Fin m)}
    (run : Prefix.StrictRun δ s w word w') (hgap : 0 ≤ δ)
    {states : ℕ → Fin n → ℝ} {selected : ℕ → Fin m}
    (tr : Trajectory (fun i j => if s i j then 1 else -1) states selected)
    {t : ℕ} (hstart : states t = w) :
    states (t + word.length) = w' ∧
      ∀ k : Fin word.length, selected (t + k.val) = word[k.val] := by
  induction run generalizing t with
  | nil w =>
    exact ⟨by simpa using hstart, fun k => Fin.elim0 k⟩
  | @cons w w' word j _ strict _ ih =>
    have hsel : selected t = j := by
      apply maximizing_eq_of_strict (tr.maximizing t)
      intro k hk
      have gap_nonneg : (0 : ℝ) ≤ (δ : ℝ) := by exact_mod_cast hgap
      rw [edge_mass s _ (tr.distribution t), edge_mass s _ (tr.distribution t), hstart]
      linarith [strict k hk]
    have hnext : states (t + 1) = Prefix.next s w j := by
      rw [← hstart, next_eq_update s (tr.distribution t), tr.step t, hsel]
    obtain ⟨endpoint, selected_rest⟩ := ih hnext
    constructor
    · simpa only [List.length_cons, Nat.add_assoc, Nat.add_comm 1 word.length] using endpoint
    · intro k
      refine Fin.cases ?_ (fun n => ?_) k
      · simpa using hsel
      · simpa [Nat.add_left_comm, Nat.add_comm, Nat.add_assoc] using selected_rest n

theorem strict_prefix :
    ∃ endpoint, Prefix.StrictRun gap signs (start ∘ rows) choices endpoint := by
  obtain ⟨endpoint, run, _⟩ := Prefix.replay_sound
    (fun i => by
      simpa only [initial, Vector.getElem_ofFn, Function.comp_apply, flatten_start]
        using Interval.contains_point (startingWeight i))
    result_eq_checkedEndpoint
  exact ⟨endpoint, run⟩

/-- The rational enclosures produced by the certified replay. -/
def endpointBounds : Vector Interval 20 := checkedEndpoint

theorem endpoint_enclosed {w : ℕ → (Fin 4 × Fin 5) → ℝ} {j : ℕ → Column}
    (tr : Trajectory (augment M0) w j) (hstart : w 0 = start) (i : Fin 20) :
    endpointBounds[i.val].Contains (w 140 (rows i)) := by
  have hr : Prefix.replay gap signs initial choices = some endpointBounds :=
    result_eq_checkedEndpoint
  obtain ⟨endpoint, run, henclosed⟩ := Prefix.replay_sound
    (w := start ∘ rows)
    (fun k => by
      simpa only [initial, Vector.getElem_ofFn, Function.comp_apply, flatten_start]
        using Interval.contains_point (startingWeight k)) hr
  have force := forced_run run (by norm_num [gap]) (flatten_trajectory tr)
    (t := 0) (congrArg (fun u => u ∘ rows) hstart)
  have state_eq : w 140 ∘ rows = endpoint := by
    simpa only [Nat.zero_add, choices_length] using force.1
  rw [← state_eq] at henclosed
  exact henclosed i

/-- Every trajectory, regardless of its tie rule, uses the published sequence of
140 columns from the paper's exact initial state on the negation-closed matrix. -/
theorem all_trajectories_choose_prefix {w : ℕ → (Fin 4 × Fin 5) → ℝ} {j : ℕ → Column}
    (tr : Trajectory (augment M0) w j) (hstart : w 0 = start) :
    ∀ k : Fin choices.length, j k.val = columns (choices[k.val]) := by
  obtain ⟨_, run⟩ := strict_prefix
  have force := forced_run run (by norm_num [gap]) (flatten_trajectory tr)
    (t := 0) (congrArg (fun u => u ∘ rows) hstart)
  intro k
  simpa using congrArg columns (force.2 k)

end ConcretePrefix
end AdaBoost
