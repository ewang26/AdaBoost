import Minimum.GlobalFading

/-!
# Four singleton error sets

In cyclic order the weights after a step are (x,b,z/2,1/2), with
b = 1/2 - x - z/2. The next two coordinates are b/(2-2x) and 1/(2-2x).
The maximum norm on (x,z) makes this recurrence a contraction.
-/
namespace AdaBoost.GlobalReduction.Four.Single
open Filter
open scoped Topology
noncomputable section

def middle (p : ℝ × ℝ) : ℝ := 1/2-p.1-p.2/2
def next (p : ℝ × ℝ) := (middle p / (2-2*p.1), 1 / (2-2*p.1))

def Valid (p : ℝ × ℝ) := 0 < p.1 ∧ p.1 ≤ middle p ∧ middle p ≤ p.2/2 ∧ p.2 ≤ 3/5

theorem first {p : ℝ × ℝ} (h : Valid p) : p.1 ≤ 1/6 := by
  unfold Valid middle at h
  linarith

theorem den {p : ℝ × ℝ} (h : Valid p) : 0 < 2 - 2*p.1 := by linarith [first h]

theorem mid {p : ℝ × ℝ} (h : Valid p) :
    middle (next p) = (p.2/2) / (2-2*p.1) := by
  have hd : 0 < 1-p.1 := by linarith [first h]
  dsimp [middle, next]
  field_simp
  ring

theorem advance {p : ℝ × ℝ} (h : Valid p) :
    Valid (next p) ∧ middle (next p) < (next p).2/2 := by
  have hd := den h
  have hs : middle (next p) < (next p).2/2 := by
    rw [mid h]
    dsimp [next]
    rw [div_right_comm 1, div_lt_div_iff_of_pos_right hd]
    linarith [h.2.2.2]
  refine ⟨⟨div_pos (h.1.trans_le h.2.1) hd, ?_, hs.le,
    (div_le_iff₀ hd).mpr (by linarith [first h])⟩, hs⟩
  rw [mid h]
  exact (div_le_div_iff_of_pos_right hd).mpr h.2.2.1

theorem eqns {p : ℝ × ℝ} (h : Valid p) :
    (2-2*p.1)*(next p).1 = middle p ∧ (2-2*p.1)*(next p).2 = 1 := by
  simp [next, mul_div_cancel₀ _ (den h).ne', mul_inv_cancel₀ (den h).ne']

theorem contraction {p q : ℝ × ℝ} (hp : Valid p) (hq : Valid q) :
    dist (next p) (next q) ≤ dist p q * (9/10) := by
  let D := dist p q
  have hD : 0 ≤ D := dist_nonneg
  have h1 : |p.1-q.1| ≤ D := by simp [D, Prod.dist_eq, Real.dist_eq]
  have h2 : |p.2-q.2| ≤ D := by simp [D, Prod.dist_eq, Real.dist_eq]
  have solve (u : ℝ) (hu : |(2-2*p.1)*u| ≤ 3/2*D) : |u| ≤ D*(9/10) := by
    rw [abs_mul, abs_of_pos (den hp)] at hu
    nlinarith [mul_le_mul_of_nonneg_right (first hp) (abs_nonneg u)]
  obtain ⟨hpx, hpz⟩ := eqns hp
  obtain ⟨hqx, hqz⟩ := eqns hq
  have hq' := (advance hq).1
  rw [Prod.dist_eq, Real.dist_eq, Real.dist_eq]
  refine max_le (solve _ ?_) (solve _ ?_)
  · have he : (2-2*p.1)*((next p).1-(next q).1) =
        (2*(next q).1-1)*(p.1-q.1) - (p.2-q.2)/2 := by
      unfold middle at hpx hqx
      linarith
    rw [he]
    refine (abs_sub _ _).trans ?_
    rw [abs_mul, abs_div, abs_of_pos (by norm_num : (0:ℝ) < 2)]
    have hx : |2*(next q).1-1| ≤ 1 := abs_le.mpr (by constructor <;> linarith [hq'.1, first hq'])
    nlinarith [mul_le_mul hx h1 (abs_nonneg _) zero_le_one]
  · have he : (2-2*p.1)*((next p).2-(next q).2) = 2*(next q).2*(p.1-q.1) := by
      linarith
    rw [he, abs_mul]
    have hz : |2*(next q).2| ≤ 3/2 := by
      apply abs_le.mpr
      constructor <;> linarith [hq'.1, hq'.2.1, hq'.2.2.1, hq'.2.2.2]
    exact mul_le_mul hz h1 (abs_nonneg _) (by norm_num)

def point : ℕ → ℝ × ℝ
  | 0 => (1/6,1/3)
  | n+1 => next (point n)

theorem valid (n : ℕ) : Valid (point n) := by
  induction n with
  | zero => norm_num [Valid, middle, point]
  | succ n ih => exact (advance ih).1

theorem strict (n : ℕ) : (point (n+2)).1 < middle (point (n+2)) := by
  rw [point, mid (valid (n+1))]
  exact (div_lt_div_iff_of_pos_right (den (valid (n+1)))).mpr (advance (valid n)).2

theorem converges : ∃ p, Tendsto point atTop (𝓝 p) := by
  apply cauchySeq_tendsto_of_complete
  apply cauchySeq_of_le_geometric (9/10) (dist (point 0) (point 1)) (by norm_num)
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ, ← mul_assoc]
    exact (contraction (valid n) (valid (n+1))).trans
      (mul_le_mul_of_nonneg_right ih (by norm_num))

def phase (n : ℕ) : R := ⟨n % 4, Nat.mod_lt _ (by decide)⟩
def rot (j : R) : R := phase (j.val + 1)

theorem phase_succ (n : ℕ) : phase (n+1) = rot (phase n) := by
  apply Fin.ext
  simp only [rot, phase]
  omega

theorem n1 : ∀ j : R, rot j ≠ j := by decide
theorem n2 : ∀ j : R, rot (rot j) ≠ j := by decide
theorem n3 : ∀ j : R, rot (rot (rot j)) ≠ j := by decide
theorem cover : ∀ i j : R, i = j ∨ i = rot j ∨ i = rot (rot j) ∨ i = rot (rot (rot j)) := by decide

def state (j : R) (p : ℝ × ℝ) (i : R) : ℝ :=
  if i = j then p.1 else if i = rot j then middle p else
  if i = rot (rot j) then p.2/2 else 1/2

def game (i j : R) : ℝ := if i = j then -1 else 1

def weights : ℕ → R → ℝ
  | 0 => uniform R
  | n+1 => state (phase (n+1)) (point n)

theorem sign : SignMatrix game := by
  intro i j
  unfold game
  split <;> simp

theorem mixed : MixedColumns game := by
  intro j
  exact ⟨⟨rot j, by simp [game, n1]⟩, ⟨j, by simp [game]⟩⟩

theorem edge_game {w : R → ℝ} (hw : Distribution w) (j : R) :
    edge game w j = 1 - 2*w j := by
  have e (i : R) : w i * game i j = w i - (if i = j then 2*w i else 0) := by
    unfold game
    split <;> ring
  unfold edge
  simp_rw [e]
  rw [Finset.sum_sub_distrib, hw.2]
  simp

theorem state_step {j : R} {p : ℝ × ℝ} (h : Valid p) (hd : Distribution (state j p)) :
    state (rot j) (next p) = update game (state j p) j := by
  have hx := h.1
  have hn : 1 + (1 - 2*p.1) * (-1) = 2*p.1 := by ring
  have hp : 1 + (1 - 2*p.1) * 1 = 2 - 2*p.1 := by ring
  funext i
  rw [update, edge_game hd]
  rcases cover i j with rfl | rfl | rfl | rfl
  · simp only [state, game, ite_true, ite_eq_right (Ne.symm (n1 _)),
      ite_eq_right (Ne.symm (n2 _)), ite_eq_right (Ne.symm (n3 _)), hn]
    field_simp
  · simp only [state, game, ite_true, ite_eq_right (n1 _), hp, next]
  · simp only [state, game, ite_true, ite_eq_right (n1 _), ite_eq_right (n2 _), hp, mid h]
  · simp only [state, game, ite_true, ite_eq_right (n1 _), ite_eq_right (n2 _),
      ite_eq_right (n3 _), hp, next]
    exact div_right_comm _ _ _


theorem single_step (n : ℕ) (hd : Distribution (weights n)) :
    weights (n+1) = update game (weights n) (phase n) := by
  cases n with
  | zero =>
    funext i
    rw [update, edge_game hd]
    change state 1 (1/6,1/3) i =
      uniform R i / (1 + (1 - 2*uniform R 0) * game i 0)
    rw [state, game, show rot 1 = 2 by decide, show rot 2 = 3 by decide]
    fin_cases i <;> norm_num [uniform, R, middle]
  | succ n =>
    rw [weights, weights, point, phase_succ (n+1)]
    exact state_step (valid n) hd

theorem invariant (n : ℕ) : Distribution (weights n) ∧ Positive (weights n) := by
  induction n with
  | zero => exact ⟨uniform_distribution, uniform_positive⟩
  | succ n ih =>
    have hr : Regular game (weights n) (phase n) :=
      regular_of_positive sign mixed ih.1 ih.2
    rw [single_step n ih.1]
    exact ⟨update_distribution sign hr ih.1, update_positive sign hr ih.2⟩

theorem winner (n : ℕ) : Maximizing game (weights n) (phase n) := by
  intro k
  rw [edge_game (invariant n).1, edge_game (invariant n).1]
  cases n with
  | zero => simp [weights, uniform]
  | succ n =>
    obtain ⟨ha,hb,hc,hd⟩ := valid n
    simp only [weights, state, ite_true]
    split_ifs <;> linarith

theorem priority (n : ℕ) (k : R) (hk : Maximizing game (weights n) k) :
    (phase n).val ≤ k.val := by
  have h := hk (phase n)
  rw [edge_game (invariant n).1, edge_game (invariant n).1] at h
  match n with
  | 0 => exact Nat.zero_le _
  | 1 =>
    change 1 ≤ k.val
    by_cases he : k = 0
    · subst k
      change 1 - 2*(1/6:ℝ) ≤ 1-2*(1/2) at h
      norm_num at h
    · exact Nat.one_le_iff_ne_zero.mpr (fun e => he (Fin.ext e))
  | 2 =>
    change 2 ≤ k.val
    by_contra! hh
    have hk' : k = 0 ∨ k = 1 := by
      have hval : k.val = 0 ∨ k.val = 1 := by omega
      exact hval.imp (fun e => Fin.ext e) (fun e => Fin.ext e)
    rcases hk' with rfl | rfl
    · change 1 - 2*(point 1).1 ≤ 1-2*((point 1).2/2) at h
      norm_num [point, next, middle] at h
    · change 1 - 2*(point 1).1 ≤ 1-2*(1/2) at h
      norm_num [point, next, middle] at h
  | n+3 =>
    by_cases he : k = phase (n+3)
    · exact he.symm ▸ (le_refl _)
    simp only [weights, state, ite_true, ite_eq_right he] at h
    obtain ⟨ha,hb,hc,hd⟩ := valid (n+2)
    split_ifs at h <;> linarith [strict n]

theorem finite : FiniteCycle weights := by
  obtain ⟨p, hlim⟩ := converges
  refine ⟨4, by decide, fun i => state i p, ?_⟩
  intro i
  apply (tendsto_add_atTop_iff_nat 1).mp
  have hc : Continuous (state i) := by
    apply continuous_pi
    intro j
    unfold state middle
    split_ifs <;> fun_prop
  have ht : Tendsto (fun k : ℕ => k*4 + 3 + i.val) atTop atTop :=
    tendsto_atTop_mono (fun k => by simp only [id]; omega) tendsto_id
  refine (hc.continuousAt.tendsto.comp (hlim.comp ht)).congr' (Eventually.of_forall ?_)
  intro k
  change state i (point (k*4+3+i.val)) = weights ((k+1)*4+i.val)
  rw [show (k+1)*4+i.val = k*4+3+i.val+1 by omega, weights]
  have he : phase (k*4+3+i.val+1) = i := by
    apply Fin.ext
    simp only [phase]
    omega
  rw [he]

theorem cycle : Cycles game :=
  ⟨weights, phase, Fin.val, Fin.val_injective, rfl, ⟨fun t => (invariant t).1,
    winner, fun t => regular_of_positive sign mixed (invariant t).1 (invariant t).2,
    fun t => single_step t (invariant t).1⟩, priority, finite⟩

end
end AdaBoost.GlobalReduction.Four.Single

namespace AdaBoost.GlobalReduction.Four

theorem four_cycle : Cycles (matrix four) := by
  let c : R → Finset R := fun j => {j}
  refine table c ?_ ?_ ?_ ?_ Single.cycle
  · unfold c; decide
  · unfold c; decide
  · unfold c; decide
  · intro i j
    simp [c, Single.game]

theorem of_one (h : Cycles (matrix one)) : ReducedCases (Fin 4) :=
  of_remaining h three_cycle four_cycle

end AdaBoost.GlobalReduction.Four
