import AdaBoost.PrefixWitnessData

namespace AdaBoost.ConcretePrefix.Witness

set_option maxRecDepth 40000
set_option maxHeartbeats 0

private theorem check8 : Prefix.replay gap signs after35 word8 = some after40 := by
  decide +kernel

private theorem check9 : Prefix.replay gap signs after40 word9 = some after45 := by
  decide +kernel

private theorem check10 : Prefix.replay gap signs after45 word10 = some after50 := by
  decide +kernel

private theorem check11 : Prefix.replay gap signs after50 word11 = some after55 := by
  decide +kernel

private theorem check12 : Prefix.replay gap signs after55 word12 = some after60 := by
  decide +kernel

private theorem check13 : Prefix.replay gap signs after60 word13 = some after65 := by
  decide +kernel

private theorem check14 : Prefix.replay gap signs after65 word14 = some after70 := by
  decide +kernel

def group2 : List (Fin 16) := word8 ++ word9 ++ word10 ++ word11 ++ word12 ++ word13 ++ word14

theorem group2_checked : Prefix.replay gap signs after35 group2 = some after70 := by
  have joined13 := joinChecked (b := after60) (middle := after65)
    (out := after70) (left := word13) (right := word14)
    check13 check14
  have joined12 := joinChecked (b := after55) (middle := after60)
    (out := after70) (left := word12) (right := word13 ++ word14)
    check12 joined13
  have joined11 := joinChecked (b := after50) (middle := after55)
    (out := after70) (left := word11) (right := word12 ++ word13 ++ word14)
    check11 joined12
  have joined10 := joinChecked (b := after45) (middle := after50)
    (out := after70) (left := word10) (right := word11 ++ word12 ++ word13 ++ word14)
    check10 joined11
  have joined9 := joinChecked (b := after40) (middle := after45)
    (out := after70) (left := word9) (right := word10 ++ word11 ++ word12 ++ word13 ++ word14)
    check9 joined10
  have joined8 := joinChecked (b := after35) (middle := after40)
    (out := after70) (left := word8) (right := word9 ++ word10 ++ word11 ++ word12 ++ word13 ++ word14)
    check8 joined9
  exact joined8

end AdaBoost.ConcretePrefix.Witness
