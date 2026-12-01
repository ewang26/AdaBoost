import AdaBoost.Prefix
import AdaBoost.Product

/-! The 140-step strict prefix of the published 2,500-example construction. -/

namespace AdaBoost
namespace ConcretePrefix

abbrev Column := (Fin 4 ⊕ Fin 4) ⊕ (Fin 4 ⊕ Fin 4)

def rows : Fin 20 ≃ Fin 4 × Fin 5 := (finProdFinEquiv (m := 4) (n := 5)).symm

def columns : Fin 16 ≃ Column :=
  (finSumFinEquiv (m := 8) (n := 8)).symm.trans
    (Equiv.sumCongr (finSumFinEquiv (m := 4) (n := 4)).symm
      (finSumFinEquiv (m := 4) (n := 4)).symm)

def positiveA : Fin 4 → Fin 4 → Bool :=
  ![![true, true, false, false], ![false, true, true, true],
    ![true, false, false, true], ![true, false, true, false]]

def positiveB (i : Fin 5) (j : Fin 4) : Bool :=
  if h : i.val < 4 then positiveA ⟨i.val, h⟩ j else ![true, false, true, true] j

def original (i : Fin 20) (j : Fin 4 ⊕ Fin 4) : Bool :=
  j.elim (positiveA (rows i).1) (positiveB (rows i).2)

def signs : Signs 20 16 := fun i j =>
  (columns j).elim (original i) (fun k => !(original i k))

def startingWeight (i : Fin 20) : ℚ :=
  ((aNumerator (rows i).1 : ℚ) * (bNumerator (rows i).2 : ℚ)) / 2500

def initial : Vector Interval 20 := Vector.ofFn (Interval.point ∘ startingWeight)

/-- Within each five-column block, H₀ and H₁ are reflections of each other. -/
def choices : List (Fin 16) :=
  [4, 6, 7, 4, 5,
   4, 7, 6, 4, 5,
   4, 6, 7, 4, 5,
   0, 2, 3, 0, 1,
   4, 7, 6, 4, 5,
   0, 3, 2, 0, 1,
   4, 6, 7, 4, 5,
   4, 7, 6, 4, 5,
   0, 2, 3, 0, 1,
   4, 6, 7, 4, 5,
   0, 3, 2, 0, 1,
   4, 7, 6, 4, 5,
   4, 6, 7, 4, 5,
   0, 2, 3, 0, 1,
   4, 7, 6, 4, 5,
   0, 3, 2, 0, 1,
   4, 6, 7, 4, 5,
   4, 7, 6, 4, 5,
   0, 2, 3, 0, 1,
   4, 6, 7, 4, 5,
   0, 3, 2, 0, 1,
   4, 7, 6, 4, 5,
   4, 6, 7, 4, 5,
   0, 2, 3, 0, 1,
   4, 7, 6, 4, 5,
   0, 3, 2, 0, 1,
   4, 6, 7, 4, 5,
   4, 7, 6, 4, 5]

set_option maxRecDepth 2048 in
theorem choices_length : choices.length = 140 := rfl

def gap : ℚ := 1 / 200000000

def result : Option (Vector Interval 20) := Prefix.replay gap signs initial choices

end ConcretePrefix
end AdaBoost
