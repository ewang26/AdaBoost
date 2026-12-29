import Minimum.GlobalMain

/-! The two flags optionally require margin exactly 1/5 and closure under negation.
The lower bound holds without either restriction. -/
namespace AdaBoost.Size

def Possible (precise closed : Bool) (n : ℕ) : Prop :=
  0 < n ∧ ∃ (J : Type) (_ : Fintype J) (_ : Nonempty J) (M : Fin n → J → ℝ),
    SignMatrix M ∧ (∀ j, ∃ i, M i j = -1) ∧ 0 < weakLearningMargin M ∧
    (precise = true → weakLearningMargin M = 1/5) ∧
    (closed = true → ∀ j, ∃ k, ∀ i, M i k = -M i j) ∧
    (∃ w j, w 0 = uniform (Fin n) ∧ Trajectory M w j) ∧
    ∀ w j, Trajectory M w j → w 0 = uniform (Fin n) → ¬ FiniteCycle w

theorem lower {precise closed : Bool} {n : ℕ} (h : Possible precise closed n) : 7 ≤ n := by
  obtain ⟨hn,J,inst,ne,M,hs,hp,hγ,_,_,_,hall⟩ := h
  let _ : Nonempty (Fin n) := ⟨⟨0,hn⟩⟩
  by_contra! hlt
  obtain ⟨w,j,_,_,start,tr,_,hc⟩ :=
    cycling_through_six (by rw [Fintype.card_fin]; omega) hs hp hγ
  exact hall w j tr start hc

end AdaBoost.Size
