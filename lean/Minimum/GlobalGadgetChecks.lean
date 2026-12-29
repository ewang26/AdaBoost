import AdaBoost.ConeMapBounds
import AdaBoost.BurstLock
import AdaBoost.AlgebraBranch

namespace AdaBoost.GlobalReduction.Gadget
open _root_.AdaBoost.Algebra ConeExpr

def unit : Fin 2 → Interval := fun _ => ⟨-1, 1⟩
def rad : Interval := ⟨0, 1/1000000⟩
def axis : Fin 2 → ℚ := ![1, 0]
def linearCap : Interval := ⟨-1/3,1/3⟩

set_option maxRecDepth 60000
set_option maxHeartbeats 0

theorem quadratic :
    quadraticBound exprAP rad ConcreteCone.boxA unit 400000 = true ∧
    quadraticBound exprAD rad ConcreteCone.boxA unit 400000 = true := by
  decide +kernel

theorem linear :
    linearIn exprAP ConcreteCone.boxA (ConcreteCone.toBox axis) linearCap = true ∧
    linearIn exprAD ConcreteCone.boxA (ConcreteCone.toBox axis) linearCap = true := by
  decide +kernel

def pBox : Interval := ⟨0.6371158,0.6371179⟩
def dBox : Interval := ⟨0.2579943,0.2579964⟩

def box : Fin 4 → Interval :=
  ![pBox.sub (Interval.point (1/2)), (Interval.point 1).sub pBox,
    (Interval.point (1/2)).sub dBox, dBox]

theorem strict : Locking.replay Locking.signsA true box word0 = true := by
  decide +kernel

def start : Vector Interval 4 :=
  Vector.ofFn (Interval.point ∘ (![1/6, 5/14, 1/3, 1/7] : Fin 4 → ℚ))

def word : List (Fin 4) :=
  [3,0,1] ++ word1 ++ (List.replicate 4 (word0 ++ word1)).flatten

def initialRun := Prefix.replay 0 Locking.signsA start word

def accepted : Bool :=
  match initialRun with
  | none => false
  | some out => decide ((0.3628829 : ℚ) ≤ out[1].lo ∧ out[1].hi ≤ 0.3628834 ∧
                         (0.2579951 : ℚ) ≤ out[3].lo ∧ out[3].hi ≤ 0.2579956)

theorem entry : accepted = true := by decide +kernel

end AdaBoost.GlobalReduction.Gadget
