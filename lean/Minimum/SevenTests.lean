import Minimum.SevenChecks
namespace AdaBoost.Seven

theorem local_ok : ∀ i : Fin 456, localTest i = true := by native_decide

theorem switch_ok : ∀ i : Fin 105, switchTest i = true := by native_decide

end AdaBoost.Seven
