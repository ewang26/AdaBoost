import AdaBoost.PrefixWitnessData

namespace AdaBoost.ConcretePrefix.Witness

set_option maxRecDepth 40000
set_option maxHeartbeats 0

private theorem check15 : Prefix.replay gap signs after70 word15 = some after75 := by
  decide +kernel

private theorem check16 : Prefix.replay gap signs after75 word16 = some after80 := by
  decide +kernel

private theorem check17 : Prefix.replay gap signs after80 word17 = some after85 := by
  decide +kernel

private theorem check18 : Prefix.replay gap signs after85 word18 = some after90 := by
  decide +kernel

private theorem check19 : Prefix.replay gap signs after90 word19 = some after95 := by
  decide +kernel

private theorem check20 : Prefix.replay gap signs after95 word20 = some after100 := by
  decide +kernel

private theorem check21 : Prefix.replay gap signs after100 word21 = some after105 := by
  decide +kernel

def group3 : List (Fin 16) := word15 ++ word16 ++ word17 ++ word18 ++ word19 ++ word20 ++ word21

theorem group3_checked : Prefix.replay gap signs after70 group3 = some after105 := by
  have joined20 := joinChecked (b := after95) (middle := after100)
    (out := after105) (left := word20) (right := word21)
    check20 check21
  have joined19 := joinChecked (b := after90) (middle := after95)
    (out := after105) (left := word19) (right := word20 ++ word21)
    check19 joined20
  have joined18 := joinChecked (b := after85) (middle := after90)
    (out := after105) (left := word18) (right := word19 ++ word20 ++ word21)
    check18 joined19
  have joined17 := joinChecked (b := after80) (middle := after85)
    (out := after105) (left := word17) (right := word18 ++ word19 ++ word20 ++ word21)
    check17 joined18
  have joined16 := joinChecked (b := after75) (middle := after80)
    (out := after105) (left := word16) (right := word17 ++ word18 ++ word19 ++ word20 ++ word21)
    check16 joined17
  have joined15 := joinChecked (b := after70) (middle := after75)
    (out := after105) (left := word15) (right := word16 ++ word17 ++ word18 ++ word19 ++ word20 ++ word21)
    check15 joined16
  exact joined15

end AdaBoost.ConcretePrefix.Witness
