import Minimum.GlobalReduction

/-!
# Three rows, without a computational certificate

The pair test forces all three singleton errors. After the first update the
weights in cyclic order have the form (x, 1/2 − x, 1/2). Moving the least
weight to the back leaves a single contracting scalar recurrence.
-/

namespace AdaBoost.GlobalReduction.Three
open Filter
open scoped Topology
noncomputable section

def step (x : ℝ) := (1 / 2 - x) / (2 - 2*x)
def scalar : ℕ → ℝ
  | 0 => 1 / 4
  | n + 1 => step (scalar n)

theorem step_bounds {x : ℝ} (hx : 0 < x) (hx' : x ≤ 1 / 4) :
    0 < step x ∧ step x < 1 / 4 := by
  have hd : 0 < 2 - 2*x := by linarith
  exact ⟨div_pos (by linarith) hd, (div_lt_iff₀ hd).mpr (by linarith)⟩

theorem bounds (n : ℕ) : 0 < scalar n ∧ scalar n ≤ 1 / 4 := by
  induction n with
  | zero => norm_num [scalar]
  | succ n ih =>
    obtain ⟨h, h'⟩ := step_bounds ih.1 ih.2
    exact ⟨h, h'.le⟩

theorem step_contraction {x y : ℝ} (hx : x ≤ 1 / 4) (hy : y ≤ 1 / 4) :
    |step x - step y| ≤ (1 / 2) * |x-y| := by
  have xden : 0 < 2 - 2*x := by linarith
  have yden : 0 < 2 - 2*y := by linarith
  have hden : 2 ≤ (2 - 2*x) * (2 - 2*y) := by
    have hh := mul_le_mul (show (3:ℝ)/2 ≤ 2 - 2*x by linarith)
      (show (3:ℝ)/2 ≤ 2 - 2*y by linarith) (by norm_num) xden.le
    linarith
  have hid : step x - step y = (y-x) / ((2 - 2*x) * (2 - 2*y)) := by
    unfold step
    have hx0 : 0 < 1-x := by linarith
    have hy0 : 0 < 1-y := by linarith
    field_simp
    ring
  rw [hid, abs_div, abs_of_pos (mul_pos xden yden), abs_sub_comm y x]
  exact (div_le_iff₀ (mul_pos xden yden)).mpr (by
    nlinarith [mul_le_mul_of_nonneg_left hden (abs_nonneg (x-y))])

def limit : ℝ := (3 - Real.sqrt 5) / 4

theorem fixed : limit ≤ 1 / 4 ∧ step limit = limit := by
  have hsq : Real.sqrt 5 ^ 2 = 5 := Real.sq_sqrt (by norm_num)
  have hlo : 2 ≤ Real.sqrt 5 := by nlinarith [Real.sqrt_nonneg 5]
  have h : limit ≤ 1 / 4 := by unfold limit; linarith
  refine ⟨h, ?_⟩
  apply (div_eq_iff (show 2 - 2*limit ≠ 0 by linarith)).mpr
  unfold limit
  nlinarith

theorem scalar_limit : Tendsto scalar atTop (𝓝 limit) := by
  have h (n : ℕ) : |scalar n - limit| ≤ (1 / 2 : ℝ)^n * |scalar 0 - limit| := by
    induction n with
    | zero => simp
    | succ n ih =>
      have hstep := step_contraction (bounds n).2 fixed.1
      rw [fixed.2] at hstep
      rw [scalar, pow_succ', mul_assoc]
      exact hstep.trans (mul_le_mul_of_nonneg_left ih (by norm_num))
  have hu : Tendsto (fun n : ℕ => (1 / 2 : ℝ)^n * |scalar 0 - limit|) atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one
      (show (0:ℝ) ≤ 1/2 by norm_num) (by norm_num)).mul_const |scalar 0 - limit|
  apply tendsto_iff_dist_tendsto_zero.mpr
  simp only [Real.dist_eq]
  exact squeeze_zero (fun n => abs_nonneg _) h hu

abbrev R := Fin 3

def phase (n : ℕ) : R := ⟨n % 3, Nat.mod_lt _ (by decide)⟩
def rot (j : R) : R := phase (j.val + 1)

theorem phase_succ (n : ℕ) : phase (n+1) = rot (phase n) := by
  apply Fin.ext
  simp only [rot, phase]
  omega

theorem rot_ne : ∀ j : R, rot j ≠ j := by decide
theorem rot2_ne : ∀ j : R, rot (rot j) ≠ j := by decide
theorem cover : ∀ i j : R, i = j ∨ i = rot j ∨ i = rot (rot j) := by decide

def state (j : R) (x : ℝ) (i : R) : ℝ :=
  if i = j then x else if i = rot j then 1/2-x else 1/2

def game (i j : R) : ℝ := if i = j then -1 else 1

theorem sign : SignMatrix game := by
  intro i j
  unfold game
  split <;> simp

theorem edge_game {w : R → ℝ} (hw : Distribution w) (j : R) :
    edge game w j = 1 - 2*w j := by
  have e (i : R) : w i * game i j = w i - (if i = j then 2*w i else 0) := by
    unfold game
    split <;> ring
  unfold edge
  simp_rw [e]
  rw [Finset.sum_sub_distrib, hw.2]
  simp

theorem updated {j : R} {x : ℝ} (hx : 0 < x) (hx' : x ≤ 1 / 4)
    (hd : Distribution (state j x)) :
    state (rot j) (step x) = update game (state j x) j := by
  have hx1 : 0 < 2 - 2*x := by linarith
  have hx2 : 1 + (1 - 2*x) * (-1) = 2*x := by ring
  have hx3 : 1 + (1 - 2*x) * 1 = 2 - 2*x := by ring
  funext i
  rw [update, edge_game hd]
  rcases cover i j with rfl | rfl | rfl
  · simp only [state, game, ite_true, ite_eq_right (Ne.symm (rot_ne _)),
      ite_eq_right (Ne.symm (rot2_ne _)), hx2]
    field_simp
  · simp only [state, game, ite_true, ite_eq_right (rot_ne _), hx3, step]
  · simp only [state, game, ite_true, ite_eq_right (rot_ne _), ite_eq_right (rot2_ne _), hx3, step]
    have hx0 : 0 < 1 - x := by linarith
    field_simp
    ring

def weights : ℕ → R → ℝ
  | 0 => uniform R
  | n + 1 => state (phase (n+1)) (scalar n)

theorem initial_step : weights 1 = update game (weights 0) (phase 0) := by
  funext i
  rw [update, weights, weights, edge_game uniform_distribution]
  change state 1 (1/4) i = uniform R i / (1 + (1 - 2 * uniform R 0) * game i 0)
  rw [state, game, show rot 1 = 2 by decide]
  fin_cases i <;> norm_num [uniform, R]

theorem mixed : MixedColumns game := by
  intro j
  exact ⟨⟨rot j, by simp [game, rot_ne]⟩, ⟨j, by simp [game]⟩⟩

theorem advance (n : ℕ) (hd : Distribution (weights n)) :
    weights (n+1) = update game (weights n) (phase n) := by
  cases n with
  | zero => exact initial_step
  | succ n =>
    rw [weights, weights, scalar, phase_succ (n+1)]
    exact updated (bounds n).1 (bounds n).2 hd

theorem valid (n : ℕ) : Distribution (weights n) ∧ Positive (weights n) := by
  induction n with
  | zero => exact ⟨uniform_distribution, uniform_positive⟩
  | succ n ih =>
    have hr : Regular game (weights n) (phase n) :=
      regular_of_positive sign mixed ih.1 ih.2
    rw [advance n ih.1]
    exact ⟨update_distribution sign hr ih.1, update_positive sign hr ih.2⟩

theorem winner (n : ℕ) : Maximizing game (weights n) (phase n) := by
  intro k
  rw [edge_game (valid n).1, edge_game (valid n).1]
  cases n with
  | zero => simp [weights, uniform]
  | succ n =>
    have h := (bounds n).2
    simp only [weights, state, ite_true]
    split_ifs <;> linarith

theorem priority (n : ℕ) (k : R) (hk : Maximizing game (weights n) k) :
    (phase n).val ≤ k.val := by
  have h := hk (phase n)
  rw [edge_game (valid n).1, edge_game (valid n).1] at h
  cases n with
  | zero => exact Nat.zero_le _
  | succ n =>
    by_cases he : k = phase (n+1)
    · exact he.symm ▸ (le_refl _)
    simp only [weights, state, ite_true, ite_eq_right he] at h
    cases n with
    | zero =>
      by_cases hz : k = 0
      · subst k
        rw [ite_eq_right (show (0 : R) ≠ rot (phase (0+1)) by decide)] at h
        norm_num [scalar] at h
      · change 1 ≤ k.val
        exact Nat.one_le_iff_ne_zero.mpr (fun e => hz (Fin.ext e))
    | succ n =>
      have hn : scalar (n+1) < 1/4 := (step_bounds (bounds n).1 (bounds n).2).2
      split at h <;> linarith

theorem converges : FiniteCycle weights := by
  refine ⟨3, by decide, fun i => state i limit, ?_⟩
  intro i
  apply (tendsto_add_atTop_iff_nat 1).mp
  have hc : Continuous (state i) := by
    apply continuous_pi
    intro j
    unfold state
    split_ifs <;> fun_prop
  have ht : Tendsto (fun k : ℕ => k*3 + 2 + i.val) atTop atTop :=
    tendsto_atTop_mono (fun k => by simp only [id]; omega) tendsto_id
  refine (hc.continuousAt.tendsto.comp (scalar_limit.comp ht)).congr' (Eventually.of_forall ?_)
  intro k
  change state i (scalar (k*3+2+i.val)) = weights ((k+1)*3+i.val)
  rw [show (k+1)*3+i.val = k*3+2+i.val+1 by omega, weights]
  have he : phase (k*3+2+i.val+1) = i := by
    apply Fin.ext
    simp only [phase]
    omega
  rw [he]

theorem singleton_cycle : Cycles game :=
  ⟨weights, phase, Fin.val, Fin.val_injective, rfl, ⟨fun t => (valid t).1,
    winner, fun t => regular_of_positive sign mixed (valid t).1 (valid t).2,
    fun t => advance t (valid t).1⟩, priority, converges⟩

/-- The two other rows must miss an entire nonempty error set. -/
theorem three : ReducedCases (Fin 3) := by
  intro F _ _ hvalid _ hp _
  have mem (i : R) : ({i} : Finset R) ∈ F := by
    obtain ⟨s, hs, h1, h2⟩ := hp (rot i) (rot (rot i))
    have sub (j : R) (hj : j ∈ s) : j = i := by
      rcases cover j i with e | rfl | rfl
      · exact e
      · exact (h1 hj).elim
      · exact (h2 hj).elim
    have he : s = {i} := by
      ext j
      simp only [Finset.mem_singleton]
      refine ⟨sub j, ?_⟩
      obtain ⟨k, hk⟩ := (hvalid s hs).1
      intro e
      rwa [e, ← sub k hk]
    exact he ▸ hs
  let f : R → ↥F := fun i => ⟨{i}, mem i⟩
  have hf : Function.Injective f := by
    intro i j he
    simpa [f] using congrArg Subtype.val he
  refine liftCycles (M := matrix F) hf ?_ ?_ singleton_cycle
  · intro i j
    simp [matrix, f, game]
  · intro s
    obtain ⟨i, hi⟩ := (hvalid s.val s.property).1
    refine ⟨i, ?_⟩
    intro j
    by_cases hj : j = i
    · simp [matrix, game, hj, hi]
    · simp [matrix, game, hj]
      split <;> norm_num

end
end AdaBoost.GlobalReduction.Three

namespace AdaBoost.GlobalReduction
variable {I J : Type*} [Fintype I] [Nonempty I] [Fintype J] [Nonempty J]

/-- The unrestricted three-row conclusion, with no missing finite obligations. -/
theorem throughThree (hI : Fintype.card I ≤ 3) {M : I → J → ℝ}
    (hs : SignMatrix M) (hn : ∀ j, ∃ i, M i j = -1)
    (hm : 0 < weakLearningMargin M) : Cycles M := by
  let e := Fintype.equivFin I
  have hc : ReducedCases (Fin (Fintype.card I)) := by
    by_cases hsmall : Fintype.card I ≤ 2
    · let _ : Nonempty (Fin (Fintype.card I)) := ⟨e (Classical.arbitrary I)⟩
      exact small_rows (by simpa using hsmall)
    · rw [show Fintype.card I = 3 by omega]
      exact Three.three
  let _ : Nonempty (Fin (Fintype.card I)) := ⟨e (Classical.arbitrary I)⟩
  apply liftRows e
  refine reduction_of_positive (fun i j => hs (e.symm i) j) ?_ ?_ hc
  · intro j
    obtain ⟨i, hi⟩ := hn j
    exact ⟨e i, by simpa [reorder] using hi⟩
  · intro w hw
    obtain ⟨j, hj⟩ := positiveEdge_of_margin hs hm _ (distribution_comp e hw)
    exact ⟨j, by simpa only [edge_reorder] using hj⟩

theorem throughSix_of_four_to_six (remaining : ∀ n, 4 ≤ n → n ≤ 6 → ReducedCases (Fin n))
    (hI : Fintype.card I ≤ 6) {M : I → J → ℝ}
    (hs : SignMatrix M) (hn : ∀ j, ∃ i, M i j = -1)
    (hm : 0 < weakLearningMargin M) : Cycles M := by
  refine throughSix ?_ hI hs hn hm
  intro n hlo hhi
  by_cases h : n = 3
  · exact h.symm ▸ Three.three
  · exact remaining n (by omega) hhi

end AdaBoost.GlobalReduction
