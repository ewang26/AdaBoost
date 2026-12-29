import Minimum.SevenPrefix

/-! Follow any maximal-edge choices through the opening. A negative column
would lose to an original one. At ties every possible original winner is
included in the replay. -/
namespace AdaBoost.Seven
variable {w : ℕ → State} {j : ℕ → Choice}

structure Run (w : ℕ → State) (j : ℕ → Choice) : Prop where
  start : w 0 = uniform (Fin 7)
  dist : ∀ t, Distribution (w t)
  maximum : ∀ t k, edge matrix (w t) k ≤ edge (augment matrix) (w t) (j t)
  step : ∀ t, w (t+1) = update (augment matrix) (w t) (j t)

theorem Run.original {sel : ℕ → Fin 8} (tr : Trajectory matrix w sel)
    (start : w 0 = uniform (Fin 7)) : Run w (fun t => .inl (sel t)) :=
  ⟨start,tr.distribution,tr.maximizing,tr.step⟩

theorem Run.augmented (tr : Trajectory (augment matrix) w j)
    (start : w 0 = uniform (Fin 7)) : Run w j :=
  ⟨start,tr.distribution,fun t k => tr.maximizing t (.inl k),tr.step⟩

theorem Run.positive (h : Run w j) (t : ℕ) : Positive (w t) := by
  induction t with
  | zero => rw [h.start]; exact uniform_positive
  | succ t ih =>
    rw [h.step]
    exact update_positive signsAugment
      (regular_of_positive signsAugment mixedAugment (h.dist t) ih) ih

namespace Replay
open GlobalPrefix (Box Contains mass group advanceBox)
variable {v : State} {b : Box 7}

/-- Convert a column's error mass to an exact edge identity. -/
theorem edge_error (hd : Distribution v) (k : Fin 8) :
    edge matrix v k = 1 - 2 * group X[k.val] true v := by
  rw [matrix_eq]
  exact GlobalPrefix.edge_mass (X:=X) hd k

theorem score_bounds (hc : Contains b v) (k : Fin 8) :
    ((scores b.lo)[k.val] : ℝ) ≤ (b.S : ℝ) * group X[k.val] true v ∧
      (b.S : ℝ) * group X[k.val] true v ≤ (scores b.hi)[k.val] := by
  simp only [scores,Vector.getElem_ofFn]
  exact GlobalPrefix.mass_bounds hc _ _

theorem not_negative (hd : Distribution v) (hc : Contains b v) (hr : ready b (scores b.hi))
    (k : Fin 8) (hh : ∀ i, edge matrix v i ≤ edge (augment matrix) v (.inr k)) : False := by
  obtain ⟨a,ha⟩ := hr
  have hlo : ((scores b.hi)[a.val] : ℝ) + (scores b.hi)[k.val] < (b.S : ℝ) :=
    by exact_mod_cast ha k
  have hle := hh a
  rw [edge_augment_inr,edge_error hd,edge_error hd] at hle
  have hS : 0 < (b.S : ℝ) := by exact_mod_cast hc.1
  linarith only [hlo,(score_bounds hc a).2,(score_bounds hc k).2,
    mul_le_mul_of_nonneg_left hle hS.le]

theorem possible_of_max (hd : Distribution v) (hc : Contains b v) {k : Fin 8}
    (hh : Maximizing matrix v k) : possible (scores b.lo) (scores b.hi) k := by
  intro i
  have h := hh i
  rw [edge_error hd,edge_error hd] at h
  have hp : group X[k.val] true v ≤ group X[i.val] true v := by linarith
  have hS : 0 < (b.S : ℝ) := by exact_mod_cast hc.1
  exact_mod_cast (score_bounds hc k).1.trans
    ((mul_le_mul_of_nonneg_left hp hS.le).trans (score_bounds hc i).2)

theorem step_bound (hd : Distribution v) (hc : Contains b v) {k : Fin 8}
    (h : ∀ s : Bool, 0 < mass b.lo X[k.val] s) :
    Contains (advanceBox b X[k.val] scale) (update matrix v k) := by
  rw [matrix_eq]
  have hm : 0 < scale := by unfold scale; positivity
  exact GlobalPrefix.advance_contains (X:=X) hc hd k hm h

theorem sound (tr : Run w j) {n t : ℕ} (hc : Contains b (w t)) (ok : check n b = true) :
    ∃ m, Landed (w m) ∧ edge matrix (w m) 0 = 0 := by
  induction n generalizing b t with
  | zero => simp [check] at ok
  | succ n ih =>
    rw [check] at ok
    simp only [Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true] at ok
    obtain ⟨hr,branches⟩ := ok
    have hd := tr.dist t
    have hmax := tr.maximum t
    have hs := tr.step t
    cases h : j t with
    | inr k =>
      rw [h] at hmax
      exact (not_negative hd hc hr k hmax).elim
    | inl k =>
      simp only [h,edge_augment_inl] at hmax
      rw [h,update_augment_inl] at hs
      have possibleK := possible_of_max hd hc (k:=k) hmax
      have branch := branches k (by simp)
      simp only [possibleK,ite_true,Bool.and_eq_true,Bool.or_eq_true,decide_eq_true_eq] at branch
      obtain ⟨hp,stop|go⟩ := branch
      · obtain ⟨rfl,hm⟩ := stop
        obtain ⟨a,_,hf⟩ := of_decide_eq_true hm
        refine ⟨t+1,?_,?_⟩
        · rw [hs]
          exact ⟨a, GlobalPrefix.fit_contains (step_bound hd hc hp) hf⟩
        · rw [hs]
          exact edge_update_self signs (regular_of_positive signs mixed hd (tr.positive t)) hd
      · have hc' := step_bound hd hc (k:=k) hp
        rw [← hs] at hc'
        exact ih hc' go

end Replay

theorem Run.entry (h : Run w j) :
    ∃ t, Replay.Landed (w t) ∧ edge matrix (w t) 0 = 0 := by
  apply Replay.sound h (t:=0) _ Replay.accepted
  rw [h.start]
  exact GlobalPrefix.start_contains (by decide)

end AdaBoost.Seven
