import AdaBoost.PrefixWitnessPart1
import AdaBoost.PrefixWitnessPart2
import AdaBoost.PrefixWitnessPart3
import AdaBoost.PrefixWitnessPart4

/-! This theorem combines the twenty-eight exact segment certificates with
no reduction of the full 140-step expression. -/

namespace AdaBoost.ConcretePrefix

open Witness

def checkedEndpoint : Vector Interval 20 := after140

set_option maxRecDepth 40000 in
theorem result_eq_checkedEndpoint : result = some checkedEndpoint := by
  have hwords : choices = group1 ++ group2 ++ group3 ++ group4 := rfl
  have tail₃ := joinChecked (b := after70) (middle := after105) (out := after140)
    (left := group3) (right := group4) group3_checked group4_checked
  have tail₂ := joinChecked (b := after35) (middle := after70) (out := after140)
    (left := group2) (right := group3 ++ group4) group2_checked tail₃
  have tail₁ := joinChecked (b := initial) (middle := after35) (out := after140)
    (left := group1) (right := group2 ++ group3 ++ group4) group1_checked tail₂
  exact (congrArg (Prefix.replay gap signs initial) hwords).trans tail₁

end AdaBoost.ConcretePrefix
