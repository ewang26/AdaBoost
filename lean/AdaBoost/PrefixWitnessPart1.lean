import AdaBoost.PrefixWitnessData

namespace AdaBoost.ConcretePrefix.Witness

set_option maxRecDepth 40000
set_option maxHeartbeats 0

private theorem check1 : Prefix.replay gap signs initial word1 = some after5 := by
  decide +kernel

private theorem check2 : Prefix.replay gap signs after5 word2 = some after10 := by
  decide +kernel

private theorem check3 : Prefix.replay gap signs after10 word3 = some after15 := by
  decide +kernel

private theorem check4 : Prefix.replay gap signs after15 word4 = some after20 := by
  decide +kernel

private theorem check5 : Prefix.replay gap signs after20 word5 = some after25 := by
  decide +kernel

private theorem check6 : Prefix.replay gap signs after25 word6 = some after30 := by
  decide +kernel

private theorem check7 : Prefix.replay gap signs after30 word7 = some after35 := by
  decide +kernel

def group1 : List (Fin 16) := word1 ++ word2 ++ word3 ++ word4 ++ word5 ++ word6 ++ word7

theorem group1_checked : Prefix.replay gap signs initial group1 = some after35 := by
  have joined6 := joinChecked (b := after25) (middle := after30)
    (out := after35) (left := word6) (right := word7)
    check6 check7
  have joined5 := joinChecked (b := after20) (middle := after25)
    (out := after35) (left := word5) (right := word6 ++ word7)
    check5 joined6
  have joined4 := joinChecked (b := after15) (middle := after20)
    (out := after35) (left := word4) (right := word5 ++ word6 ++ word7)
    check4 joined5
  have joined3 := joinChecked (b := after10) (middle := after15)
    (out := after35) (left := word3) (right := word4 ++ word5 ++ word6 ++ word7)
    check3 joined4
  have joined2 := joinChecked (b := after5) (middle := after10)
    (out := after35) (left := word2) (right := word3 ++ word4 ++ word5 ++ word6 ++ word7)
    check2 joined3
  have joined1 := joinChecked (b := initial) (middle := after5)
    (out := after35) (left := word1) (right := word2 ++ word3 ++ word4 ++ word5 ++ word6 ++ word7)
    check1 joined2
  exact joined1

end AdaBoost.ConcretePrefix.Witness
