import Minimum.GlobalFour

/-!
# Three singleton columns and a row that is always correct

After the initial two ties, the three active rows rotate. The remaining
row's mass e decreases geometrically. The new least mass is the three-row
recurrence with the new e subtracted. A single contracting estimate handles both.
-/
namespace AdaBoost.GlobalReduction.Four.Fading

open Filter
open scoped Topology
noncomputable section

abbrev J := Fin 3

def next (p : ℝ × ℝ) : ℝ × ℝ :=
  ((1/2 - p.1 - p.2) / (2 - 2*p.1), p.2 / (2 - 2*p.1))

def point : ℕ → ℝ × ℝ
  | 0 => (1/6, 1/6)
  | n + 1 => next (point n)

def Valid (p : ℝ × ℝ) : Prop :=
  0 < p.1 ∧ 0 < p.2 ∧ p.1 ≤ 1/2 - p.1 - p.2

theorem next_valid {p : ℝ × ℝ} (h : Valid p) :
    Valid (next p) ∧ (next p).1 < 1/2 - (next p).1 - (next p).2 ∧
    (next p).2 ≤ (2/3)*p.2 := by
  obtain ⟨ha, he, hb⟩ := h
  have hd : 0 < 2-2*p.1 := by linarith
  have hstrict : (next p).1 < 1/2 - (next p).1 - (next p).2 := by
    dsimp [next]
    rw [lt_sub_iff_add_lt, lt_sub_iff_add_lt, ← add_div, ← add_div, div_lt_iff₀ hd]
    linarith
  exact ⟨⟨div_pos (by linarith) hd, div_pos he hd, hstrict.le⟩, hstrict,
    (div_le_iff₀ hd).mpr (by nlinarith [mul_le_mul_of_nonneg_left hb he.le])⟩

theorem valid (n : ℕ) : Valid (point n) := by
  induction n with
  | zero => norm_num [point, Valid]
  | succ n ih => exact (next_valid ih).1

def distance (p : ℝ × ℝ) := |p.1 - Three.limit| + 4*p.2

theorem decay {p : ℝ × ℝ} (h : Valid p) :
    distance (next p) ≤ 5/6 * distance p := by
  have ha : p.1 ≤ 1/4 := by unfold Valid at h; linarith
  have ht := Three.step_contraction ha Three.fixed.1
  rw [Three.fixed.2] at ht
  have hid : (next p).1 = Three.step p.1 - (next p).2 := by
    simp only [next, Three.step, sub_div]
  have hnew : |(next p).1 - Three.limit| ≤ |Three.step p.1 - Three.limit| + (next p).2 := by
    rw [hid, sub_right_comm]
    exact (abs_sub _ _).trans (by rw [abs_of_pos (next_valid h).1.2.1])
  unfold distance
  linarith [(next_valid h).2.2, abs_nonneg (p.1-Three.limit)]

theorem converges : Tendsto point atTop (𝓝 (Three.limit, (0:ℝ))) := by
  have h (n : ℕ) : distance (point n) ≤ (5/6:ℝ)^n * distance (point 0) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [point, pow_succ', mul_assoc]
      exact (decay (valid n)).trans (mul_le_mul_of_nonneg_left ih (by norm_num))
  have ht : Tendsto (fun n : ℕ => (5/6:ℝ)^n * distance (point 0)) atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one
      (show (0:ℝ) ≤ 5/6 by norm_num) (by norm_num)).mul_const (distance (point 0))
  apply tendsto_iff_dist_tendsto_zero.mpr
  apply squeeze_zero (fun _ => dist_nonneg) _ ht
  intro n
  refine le_trans ?_ (h n)
  have he := (valid n).2.1
  simp only [Prod.dist_eq, Real.dist_eq, sub_zero, abs_of_pos he, distance]
  exact max_le (by linarith) (by linarith [abs_nonneg ((point n).1-Three.limit)])

@[simp] theorem ne3 : ∀ j : J, j.castSucc ≠ (3 : R) := by decide
@[simp] theorem ne3' : ∀ j : J, (3 : R) ≠ j.castSucc := by decide

def game (i : R) (j : J) : ℝ := if i = j.castSucc then -1 else 1

def state (j : J) (p : ℝ × ℝ) (i : R) : ℝ :=
  if i = (3 : R) then p.2 else
  if i = j.castSucc then p.1 else
  if i = (Three.rot j).castSucc then 1/2-p.1-p.2 else 1/2

def weights : ℕ → R → ℝ
  | 0 => uniform R
  | n + 1 => state (Three.phase (n+1)) (point n)

theorem sign : SignMatrix game := by
  intro i j
  unfold game
  split <;> simp

theorem mixed : MixedColumns game := by
  intro j
  exact ⟨⟨(3 : R), by simp [game]⟩, ⟨j.castSucc, by simp [game]⟩⟩

theorem edge_game {w : R → ℝ} (hw : Distribution w) (j : J) :
    edge game w j = 1 - 2*w j.castSucc := by
  have e (i : R) : w i * game i j = w i - (if i = j.castSucc then 2*w i else 0) := by
    unfold game
    split <;> ring
  unfold edge
  simp_rw [e]
  rw [Finset.sum_sub_distrib, hw.2]
  simp

theorem advance {p : ℝ × ℝ} (h : Valid p) (j : J)
    (hd : Distribution (state j p)) :
    state (Three.rot j) (next p) = update game (state j p) j := by
  have ha := h.1
  have hb : 0 < 1-p.1 := by unfold Valid at h; linarith
  have hneg : 1 + (1-2*p.1)*(-1) = 2*p.1 := by ring
  have hpos : 1 + (1-2*p.1)*1 = 2-2*p.1 := by ring
  funext i
  rw [update, edge_game hd]
  have hi : i = (3 : R) ∨ ∃ k : J, i = k.castSucc :=
    (show ∀ a : R, a = (3 : R) ∨ ∃ k : J, a = k.castSucc by decide) i
  rcases hi with rfl | ⟨k, rfl⟩
  · simp only [game, state, next, ite_true, ite_eq_right (ne3 _), ite_eq_right (ne3' _), hpos]
  rcases Three.cover k j with rfl | rfl | rfl
  · simp only [game, state, next, ite_true, ite_eq_right (ne3 _), Fin.castSucc_inj,
      ite_eq_right (Ne.symm (Three.rot_ne _)), ite_eq_right (Ne.symm (Three.rot2_ne _)), hneg]
    field_simp
  · simp only [game, state, next, ite_true, ite_eq_right (ne3 _), Fin.castSucc_inj,
      ite_eq_right (Three.rot_ne _), hpos]
  · simp only [game, state, next, ite_true, ite_eq_right (ne3 _), Fin.castSucc_inj,
      ite_eq_right (Three.rot_ne _), ite_eq_right (Three.rot2_ne _), hpos]
    field_simp
    ring

theorem single_step (n : ℕ) (hd : Distribution (weights n)) :
    weights (n+1) = update game (weights n) (Three.phase n) := by
  cases n with
  | zero =>
    funext i
    rw [update, edge_game hd]
    change state 1 (1/6,1/6) i =
      uniform R i / (1 + (1 - 2*uniform R 0) * game i 0)
    rw [state, game, show Three.rot 1 = 2 by decide]
    fin_cases i <;> norm_num [uniform, R, J, Three.R, Fin.ext_iff, Fin.last]
  | succ n =>
    rw [weights, weights, point, Three.phase_succ (n+1)]
    exact advance (valid n) _ hd

theorem invariant (n : ℕ) : Distribution (weights n) ∧ Positive (weights n) := by
  induction n with
  | zero => exact ⟨uniform_distribution, uniform_positive⟩
  | succ n ih =>
    have hr : Regular game (weights n) (Three.phase n) :=
      regular_of_positive sign mixed ih.1 ih.2
    rw [single_step n ih.1]
    exact ⟨update_distribution sign hr ih.1, update_positive sign hr ih.2⟩

theorem winner (n : ℕ) : Maximizing game (weights n) (Three.phase n) := by
  intro k
  rw [edge_game (invariant n).1, edge_game (invariant n).1]
  cases n with
  | zero => simp [weights, uniform]
  | succ n =>
    obtain ⟨ha,he,hb⟩ := valid n
    simp [weights, state]
    split_ifs <;> linarith

theorem priority (n : ℕ) (k : J) (hk : Maximizing game (weights n) k) :
    (Three.phase n).val ≤ k.val := by
  have h := hk (Three.phase n)
  rw [edge_game (invariant n).1, edge_game (invariant n).1] at h
  cases n with
  | zero => exact Nat.zero_le _
  | succ n =>
    by_cases he : k = Three.phase (n+1)
    · exact he.symm ▸ (le_refl _)
    simp [weights, state, he] at h
    cases n with
    | zero =>
      by_cases hz : k = 0
      · subst k
        rw [ite_eq_right (show (0 : J) ≠ Three.rot (Three.phase (0+1)) by decide)] at h
        norm_num [point] at h
      · change 1 ≤ k.val
        exact Nat.one_le_iff_ne_zero.mpr (fun e => hz (Fin.ext e))
    | succ n =>
      have hstrict : (point (n+1)).1 < 1/2 - (point (n+1)).1 - (point (n+1)).2 :=
        (next_valid (valid n)).2.1
      have hh := (valid (n+1)).2.1
      split at h <;> linarith

theorem finite : FiniteCycle weights := by
  refine ⟨3, by decide, fun i => state i (Three.limit, 0), ?_⟩
  intro i
  apply (tendsto_add_atTop_iff_nat 1).mp
  have hc : Continuous (state i) := by
    apply continuous_pi
    intro j
    unfold state
    split_ifs <;> fun_prop
  have ht : Tendsto (fun k : ℕ => k*3 + 2 + i.val) atTop atTop :=
    tendsto_atTop_mono (fun k => by simp only [id]; omega) tendsto_id
  refine (hc.continuousAt.tendsto.comp (converges.comp ht)).congr' (Eventually.of_forall ?_)
  intro k
  change state i (point (k*3+2+i.val)) = weights ((k+1)*3+i.val)
  rw [show (k+1)*3+i.val = k*3+2+i.val+1 by omega, weights]
  have he : Three.phase (k*3+2+i.val+1) = i := by
    apply Fin.ext
    simp only [Three.phase]
    omega
  rw [he]

theorem cycle : Cycles game :=
  ⟨weights, Three.phase, Fin.val, Fin.val_injective, rfl, ⟨fun t => (invariant t).1,
    winner, fun t => regular_of_positive sign mixed (invariant t).1 (invariant t).2,
    fun t => single_step t (invariant t).1⟩, priority, finite⟩

end
end AdaBoost.GlobalReduction.Four.Fading

namespace AdaBoost.GlobalReduction.Four
theorem three_cycle : Cycles (matrix three) := by
  let c : Fin 3 → Finset R := fun j => {j.castSucc}
  refine table c ?_ ?_ ?_ ?_ Fading.cycle
  · unfold c; decide
  · unfold c; decide
  · unfold c; decide
  · intro i j
    simp [c, Fading.game]
end AdaBoost.GlobalReduction.Four
