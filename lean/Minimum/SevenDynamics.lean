import Minimum.SevenCut

/-! In the regular region a word can repeat or a switch can start
nineteen further forced words. The small potential is carried through
both alternatives. -/
namespace AdaBoost.Seven
variable {w : ℕ → State} {j : ℕ → Choice} {t : ℕ} {b d : Bool}

def Safe (x : State) : Prop :=
  Tube x ∨ ∃ (n : ℕ) (p : Forms), Covers p x ∧ recovery (n+1) p = true

def Zone (w : ℕ → State) (t : ℕ) (b : Bool) : Prop :=
  edge matrix (w t) 0 = 0 ∧ potential b (w t) ≤ 1/10^14 ∧ Safe (orient b (w t))

abbrev Move (j : ℕ → Choice) (t : ℕ) (x y : State) (b d : Bool) :=
  Transition j t x y b d (3/2) (246/10000) (9/10)

theorem next_potential (tr : Run w j) (hi : potential b (w t) ≤ 1/10^14)
    (h : Move j t (w t) (w (t+5)) b d) : potential d (w (t+5)) ≤ 1/10^14 := by
  have reg (i) : Regular (augment matrix) (w i) (j i) := regular_of_positive signsAugment mixedAugment (tr.dist i) (tr.positive i)
  rw [potential_burst tr.step reg t d h.chosen]
  by_cases eq : d = b
  · exact eq.symm ▸ hi
  · have r := potential_switch (tr.positive t) (h.switch eq).1
    have ee : d = !b := by cases d <;> cases b <;> first | rfl | contradiction
    rw [ee]
    linarith only [r,hi]

theorem gap_pos (tr : Run w j) (e : j t = .inl (if b then 1 else 3)) :
    0 ≤ gap (orient b (w t)) := by
  have h := tr.maximum t (if b then 3 else 1)
  rw [e,edge_augment_inl] at h
  linarith only [h,gap_eq (w t) b]

theorem gap_neg (tr : Run w j) (e : j t = .inl (if b then 3 else 1)) :
    gap (orient b (w t)) ≤ 0 := by
  have h := tr.maximum t (if b then 1 else 3)
  rw [e,edge_augment_inl] at h
  linarith only [h,gap_eq (w t) b]

theorem switch_move (tr : Run w j)
    (hy : 11 * orient b (w t) 4 ≤ 10 * orient b (w t) 1)
    (hf : 246 ≤ orient b (w t) 6 * 10000)
    (chosen : ∀ k (hk : k < (burst (!b)).length), j (t+k) = .inl (burst (!b))[k]) :
    Move j t (w t) (w (t+5)) b (!b) := by
  refine ⟨chosen,fun h => ?_,fun _ => ⟨shrink (tr.positive t) hy,?_⟩⟩
  · cases b <;> contradiction
  · have eq : w t (row b) = orient b (w t) 6 := by cases b <;> rfl
    rw [eq]; linarith

theorem repeat_move
    (chosen : ∀ k (hk : k < (burst b).length), j (t+k) = .inl (burst b)[k])
    (gain : (3/2:ℝ)*w t (row b) ≤ w (t+5) (row b)) :
    Move j t (w t) (w (t+5)) b b := ⟨chosen,fun _ => gain,fun ne => (ne rfl).elim⟩

end AdaBoost.Seven
