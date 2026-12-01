import AdaBoost.PrefixWitnessData

namespace AdaBoost.ConcretePrefix.Witness

set_option maxRecDepth 40000
set_option maxHeartbeats 0

private theorem check22 : Prefix.replay gap signs after105 word22 = some after110 := by
  decide +kernel

private theorem check23 : Prefix.replay gap signs after110 word23 = some after115 := by
  decide +kernel

private theorem check24 : Prefix.replay gap signs after115 word24 = some after120 := by
  decide +kernel

private theorem check25 : Prefix.replay gap signs after120 word25 = some after125 := by
  decide +kernel

private theorem check26 : Prefix.replay gap signs after125 word26 = some after130 := by
  decide +kernel

private theorem check27 : Prefix.replay gap signs after130 word27 = some after135 := by
  decide +kernel

private theorem check28 : Prefix.replay gap signs after135 word28 = some after140 := by
  decide +kernel

def group4 : List (Fin 16) := word22 ++ word23 ++ word24 ++ word25 ++ word26 ++ word27 ++ word28

theorem group4_checked : Prefix.replay gap signs after105 group4 = some after140 := by
  have joined27 := joinChecked (b := after130) (middle := after135)
    (out := after140) (left := word27) (right := word28)
    check27 check28
  have joined26 := joinChecked (b := after125) (middle := after130)
    (out := after140) (left := word26) (right := word27 ++ word28)
    check26 joined27
  have joined25 := joinChecked (b := after120) (middle := after125)
    (out := after140) (left := word25) (right := word26 ++ word27 ++ word28)
    check25 joined26
  have joined24 := joinChecked (b := after115) (middle := after120)
    (out := after140) (left := word24) (right := word25 ++ word26 ++ word27 ++ word28)
    check24 joined25
  have joined23 := joinChecked (b := after110) (middle := after115)
    (out := after140) (left := word23) (right := word24 ++ word25 ++ word26 ++ word27 ++ word28)
    check23 joined24
  have joined22 := joinChecked (b := after105) (middle := after110)
    (out := after140) (left := word22) (right := word23 ++ word24 ++ word25 ++ word26 ++ word27 ++ word28)
    check22 joined23
  exact joined22

end AdaBoost.ConcretePrefix.Witness
