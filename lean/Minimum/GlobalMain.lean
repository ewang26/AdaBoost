import Minimum.GlobalCycle
import Minimum.GlobalTailCheck
import Minimum.GlobalExtend

/-! A fixed priority makes the uniform orbit approach a finite cycle on
every eligible matrix with at most six examples, regardless of its width. -/
namespace AdaBoost
open Grid

theorem cycling_through_six {I J : Type*} [Fintype I] [Nonempty I] [Fintype J] [Nonempty J]
    (hI : Fintype.card I ≤ 6) {M : I → J → ℝ} (hs : SignMatrix M)
    (hn : ∀ j, ∃ i, M i j = -1) (hm : 0 < weakLearningMargin M) :
    GlobalReduction.Cycles M :=
  Grid.through_six Grid.verified (record_cycle (@cycle_of_checked)) hI hs hn hm

end AdaBoost
