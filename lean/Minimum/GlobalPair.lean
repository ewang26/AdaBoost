import Minimum.GlobalConvergence

/-!
# Pairwise contraction along a single orbit

A comparison of two actual returns suffices for convergence. The estimates
may contain errors proportional to a geometrically decaying mass. No
extension of the return map off the reachable states is required.
-/

open Filter Metric
open scoped Topology

namespace AdaBoost.GlobalConvergence

variable {X : Type*} [MetricSpace X] {x y : ℕ → X} {r L C q : ℝ}

/-- Bound the diameter of each tail by a scalar recurrence. -/
theorem cauchy_of_pairs (hL : 0 ≤ L) (hl : L < 1) (hq : 0 ≤ q) (hq' : q < 1)
    (hC : 0 ≤ C) (hd : ∀ j k, dist (x j) (x k) ≤ 2 * r)
    (hp : ∀ j k, dist (x (j+1)) (x (k+1)) ≤ L * dist (x j) (x k) + C * (q^j + q^k)) :
    CauchySeq x := by
  let d : ℕ → ℝ := Nat.rec (2*r) (fun n t => L*t + C*(q^n + q^n))
  have bound (n j k : ℕ) (hj : n ≤ j) (hk : n ≤ k) : dist (x j) (x k) ≤ d n := by
    induction n generalizing j k with
    | zero => exact hd j k
    | succ n ih =>
      cases j with
      | zero => omega
      | succ j =>
        cases k with
        | zero => omega
        | succ k =>
          have hj' := Nat.le_of_succ_le_succ hj
          have hk' := Nat.le_of_succ_le_succ hk
          exact (hp j k).trans (add_le_add
            (mul_le_mul_of_nonneg_left (ih j k hj' hk') hL)
            (mul_le_mul_of_nonneg_left (add_le_add
              (pow_le_pow_of_le_one hq hq'.le hj') (pow_le_pow_of_le_one hq hq'.le hk')) hC))
  refine cauchySeq_of_le_tendsto_0 d (fun j k n => bound n j k) ?_
  have t := tendsto_pow_atTop_nhds_zero_of_lt_one hq hq'
  have noise : Tendsto (fun n : ℕ => C*(q^n + q^n)) atTop (𝓝 0) := by
    simpa using (t.add t).const_mul C
  exact decay hL hl (fun n => dist_nonneg.trans (bound n n n le_rfl le_rfl)) noise
    (fun _ => le_rfl)

theorem converge_of_pairs [CompleteSpace X] (hL : 0 ≤ L) (hl : L < 1)
    (hq : 0 ≤ q) (hq' : q < 1) (hC : 0 ≤ C)
    (hd : ∀ j k, dist (x j) (x k) ≤ 2 * r)
    (hp : ∀ j k, dist (x (j+1)) (x (k+1)) ≤ L * dist (x j) (x k) + C * (q^j + q^k))
    (he : Tendsto (fun j => dist (x j) (y j)) atTop (𝓝 0)) :
    ∃ v, Tendsto x atTop (𝓝 v) ∧ Tendsto y atTop (𝓝 v) := by
  obtain ⟨v,hv⟩ := cauchySeq_tendsto_of_complete (cauchy_of_pairs hL hl hq hq' hC hd hp)
  exact ⟨v,hv,hv.congr_dist he⟩

variable {I J : Type*} [Fintype I] {M : I → J → ℝ}

/-- Regularity follows from a positive weight on each sign. -/
theorem regular_of_both {v : I → ℝ} {j : J} (hm : SignMatrix M) (hd : Distribution v)
    (hn : ∃ i, 0 < v i ∧ M i j = -1) (hp : ∃ i, 0 < v i ∧ M i j = 1) :
    Regular M v j := by
  obtain ⟨p,hp,hpM⟩ := hp
  obtain ⟨n,hn,hnM⟩ := hn
  apply abs_lt.mpr
  constructor
  · have hh : ∑ i, -v i < ∑ i, v i * M i j := by
      apply Finset.sum_lt_sum
      · intro i _
        rcases hm i j with h | h <;> rw [h] <;> nlinarith [hd.1 i]
      · exact ⟨p, Finset.mem_univ p, by rw [hpM]; nlinarith⟩
    simpa only [Finset.sum_neg_distrib, hd.2, edge] using hh
  · have hh : ∑ i, v i * M i j < ∑ i, v i := by
      apply Finset.sum_lt_sum
      · intro i _
        rcases hm i j with h | h <;> rw [h] <;> nlinarith [hd.1 i]
      · exact ⟨n, Finset.mem_univ n, by rw [hnM]; nlinarith⟩
    simpa only [hd.2, edge] using hh

theorem distribution_limit {w : ℕ → I → ℝ} {v : I → ℝ}
    (hd : ∀ k, Distribution (w k)) (hv : Tendsto w atTop (𝓝 v)) : Distribution v := by
  refine ⟨fun i => ge_of_tendsto' (tendsto_pi_nhds.mp hv i) (fun k => (hd k).1 i), ?_⟩
  have total : Tendsto (fun k => ∑ i, w k i) atTop (𝓝 (∑ i, v i)) :=
    tendsto_finsetSum _ (fun i _ => tendsto_pi_nhds.mp hv i)
  exact tendsto_nhds_unique total (by simpa only [fun k => (hd k).2] using
    (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1)))

/-- A uniform lower bound on each sign group passes to the limit.
Some individual rows may vanish, including rows in the core. -/
theorem regular_of_group_floor {w : ℕ → I → ℝ} {v : I → ℝ} {j : J} (core : Set I)
    [DecidablePred (· ∈ core)]
    (hm : SignMatrix M) (hd : ∀ k, Distribution (w k)) (hv : Tendsto w atTop (𝓝 v))
    (hreg : ∀ s : ℝ, s = 1 ∨ s = -1 → ∃ α : ℝ, 0 < α ∧
      ∀ k, α ≤ ∑ i, if i ∈ core ∧ M i j = s then w k i else 0) :
    Regular M v j := by
  have key (s : ℝ) (hs : s = 1 ∨ s = -1) : ∃ i, 0 < v i ∧ M i j = s := by
    obtain ⟨α,hα,hb⟩ := hreg s hs
    have ht : Tendsto (fun k => ∑ i, if i ∈ core ∧ M i j = s then w k i else 0)
        atTop (𝓝 (∑ i, if i ∈ core ∧ M i j = s then v i else 0)) := by
      apply tendsto_finsetSum
      intro i _
      by_cases hi : i ∈ core ∧ M i j = s
      · simp only [ite_eq_left hi]; exact tendsto_pi_nhds.mp hv i
      · simp only [ite_eq_right hi]; exact tendsto_const_nhds
    have pos := hα.trans_le (ge_of_tendsto' ht hb)
    by_contra! h
    refine pos.not_ge (Finset.sum_nonpos ?_)
    intro i _
    split
    · next hi => exact le_of_not_gt fun hpos => h i hpos hi.2
    · exact le_rfl
  exact regular_of_both hm (distribution_limit hd hv) (key _ (.inr rfl)) (key _ (.inl rfl))

/-- The contraction is checked on the core projection of each return.
The full state is asymptotically equal to its projection. -/
theorem finiteCycle_of_pairs [Finite J] {w : ℕ → I → ℝ} {c : ℕ → J}
    (hm : SignMatrix M) (ht : Trajectory M w c)
    {a h : ℕ} (hh : 0 < h) (j : ℕ → J) (core : Set I) (u : ℕ → I → ℝ)
    (hL : 0 ≤ L) (hl : L < 1) (hq : 0 ≤ q) (hq' : q < 1) (hC : 0 ≤ C)
    (hd : ∀ j k, dist (u j) (u k) ≤ 2 * r)
    (hp : ∀ j k, dist (u (j+1)) (u (k+1)) ≤ L * dist (u j) (u k) + C * (q^j + q^k))
    (he : Tendsto (fun k => dist (u k) (w (a+k*h))) atTop (𝓝 0))
    (hz : ∀ k i, i ∉ core → u k i = 0)
    (hc : ∀ n < h, ∀ k i, i ∈ core → M i (c (a+k*h+n)) = M i (j n))
    (hreg : ∀ t < h, ∀ v, Tendsto (fun k => w (a+k*h+t)) atTop (𝓝 v) →
      Regular M v (j t)) :
    FiniteCycle w := by
  obtain ⟨v,hv,hw⟩ := converge_of_pairs (y := fun k => w (a+k*h)) hL hl hq hq' hC hd hp he
  have hs (i : I) (hi : i ∉ core) : v i = 0 :=
    tendsto_nhds_unique (tendsto_pi_nhds.mp hv i)
      (tendsto_const_nhds.congr' (Eventually.of_forall fun k => (hz k i hi).symm))
  refine cycle_of_core_word (a := a) hm ht hh j core hw hs hc ?_
  have aux (t : ℕ) (ht' : t < h) :
      Tendsto (fun k => w (a+k*h+t)) atTop (𝓝 (wordState M j v t)) := by
    induction t with
    | zero => exact hw
    | succ t ih =>
      have hn : t < h := by omega
      simp only [Nat.add_succ, ht.step, wordState]
      refine tendsto_variant_update hm (ih hn) (hreg t hn _ (ih hn)) ?_
      intro k i hne
      refine hc t hn k i ?_
      exact Classical.byContradiction fun h => hne (wordState_zero (hs i h) t)
  exact fun t ht' => hreg t ht' _ (aux t ht')

end AdaBoost.GlobalConvergence
