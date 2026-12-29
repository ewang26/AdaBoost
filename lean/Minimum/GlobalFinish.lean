import Minimum.GlobalCases
import Minimum.GlobalPrefixLink
import Minimum.GlobalCoverage

/-! Combine the coverage and prefix proofs with a verified return for each entry. -/
namespace AdaBoost.Grid
open GlobalPrefix

theorem confirm_sound {e : Entry} {x : String} (hc : confirm e x = true) :
    ∃ (d : Hint e.rows) (s : Seed e.rows),
      extend e.columns d.H (seed d.H e.target) d.pre = some s ∧
      checkReturn e.columns d s = true := by
  unfold confirm at hc
  split at hc
  · contradiction
  · rename_i d _
    split at hc
    · contradiction
    · rename_i s hs
      exact ⟨d,s,hs,hc⟩

theorem verify_sound {cases : List Entry} {hints : List String}
    (hv : verify cases hints = true) : ∀ e ∈ cases, ∃ x, confirm e x = true := by
  induction cases generalizing hints with
  | nil => simp
  | cons e es ih =>
    cases hints with
    | nil => simp [verify] at hv
    | cons x xs =>
      rw [verify,Bool.and_eq_true] at hv
      intro q hq
      rcases List.mem_cons.mp hq with rfl | hm
      · exact ⟨x,hv.1⟩
      · exact ih hv.2 q hm

/-- The checker uses only five- and six-row hints. The smaller cases follow
from the explicit proofs imported by GlobalPrefixLink. -/
theorem through_six {hints : List String}
    (hv : verify cases56 hints = true)
    (h : ∀ (e : Entry) (d : Hint e.rows) (s : Seed e.rows), Landed e →
      extend e.columns d.H (seed d.H e.target) d.pre = some s →
      checkReturn e.columns d s = true → GlobalReduction.Cycles (game e))
    {I J : Type*} [Fintype I] [Nonempty I] [Fintype J] [Nonempty J]
    (hI : Fintype.card I ≤ 6) {M : I → J → ℝ} (hs : SignMatrix M)
    (hn : ∀ j, ∃ i, M i j = -1) (hm : 0 < weakLearningMargin M) :
    GlobalReduction.Cycles M := by
  have cycles (e : Entry) (he : e ∈ cases56) (hl : Landed e) :
      GlobalReduction.Cycles (game e) := by
    obtain ⟨x,hx⟩ := verify_sound hv e he
    obtain ⟨d,s,hd,hs⟩ := confirm_sound hx
    exact h e d s hl hd hs
  exact GlobalPrefix.through_six_of_cycles
    (fun e he => cycles e (List.mem_append.mpr (.inl he)) (GlobalCoverage.entries_land he).2)
    (fun e he => cycles e (List.mem_append.mpr (.inr he)) (GlobalCoverage.entries_land he).2)
    hI hs hn hm

end AdaBoost.Grid
