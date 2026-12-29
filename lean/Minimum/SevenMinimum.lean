import Minimum.GlobalRange
import Minimum.SevenMain

/-! Exact minimum under each of the four combinations of assumptions.
The witness in SevenMain also works without augmenting the columns. -/
namespace AdaBoost.Size

theorem seven_possible (precise closed : Bool) : Possible precise closed 7 := by
  obtain ⟨⟨hs,hm,hγ,hex,hall⟩,hc⟩ := Seven.seven_augmented
  exact ⟨by decide,Seven.Choice,inferInstance,inferInstance,augment Seven.matrix,
    hs,fun j => (hm j).2,by rw [hγ]; norm_num,fun _ => hγ,fun _ => hc,hex,hall⟩

theorem seven_minimum (precise closed : Bool) :
    IsLeast {n | Possible precise closed n} 7 :=
  ⟨seven_possible precise closed,fun _ h => lower h⟩
end AdaBoost.Size
