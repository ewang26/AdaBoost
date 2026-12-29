import Minimum.SevenMatrix
import Minimum.GlobalPrefix

/-! Outward-rounded replay for every maximizing rule, including the negated
columns. We stop each branch immediately after column D when it reaches its
specified entry box. All comparisons use integer arithmetic. -/
namespace AdaBoost.Seven.Replay
open GlobalPrefix (Box mass advanceBox fits bad Cols)

def X : Array ℕ := #[101,88,67,14,21,40,18,52]

theorem matrix_eq : matrix = GlobalPrefix.matrix 7 X := by
  funext i j
  fin_cases i <;> fin_cases j <;> rfl

def center (a : Fin 4) : Fin 7 → ℕ :=
  ![![2294912373812,1946959648769,707,1401306309907,1651734041324,2705063943515,23681966],
    ![2294912542987,1946960024628,677,1401306159446,1651733815926,2705065047131,22409205],
    ![2294931586585,1946956244051,1016,1401311116342,1651732639608,2705051660962,16751437],
    ![2294920822839,1946958248448,832,1401308336922,1651733414630,2705058964887,20211441]] a

def target (a : Fin 4) : Box 7 :=
  ⟨10^13, Vector.ofFn (fun i => center a i - 10), Vector.ofFn (fun i => center a i + 10)⟩

def Landed (w : State) : Prop := ∃ a : Fin 4, GlobalPrefix.Contains (target a) w

def length (a : Fin 4) : ℕ := ![10766,10736,10815,10787] a

def rounds : ℕ := 10815
def scale : ℕ := 2 ^ (rounds+180)

def hit (n : ℕ) (b : Box 7) : Bool :=
  decide (∃ a : Fin 4, length a = rounds-n ∧ fits b (target a))

abbrev Scores := Vector ℕ 8

def scores (u : Vector ℕ 7) : Scores :=
  Vector.ofFn (fun j : Fin 8 => mass u X[j.val] true)

def ready (b : Box 7) (U : Scores) : Prop :=
  ∃ j : Fin 8, ∀ k : Fin 8, U[j.val] + U[k.val] < b.S

instance (b : Box 7) (U : Scores) : Decidable (ready b U) := by
  unfold ready
  infer_instance

def possible (L U : Scores) (j : Fin 8) : Prop := ∀ k : Fin 8, L[j.val] ≤ U[k.val]

instance (L U : Scores) (j : Fin 8) : Decidable (possible L U j) := by
  unfold possible
  infer_instance

def check : ℕ → Box 7 → Bool
  | 0, _ => false
  | n+1, b =>
    let L := scores b.lo
    let U := scores b.hi
    decide (ready b U) && (List.finRange 8).all (fun j =>
      if possible L U j then
        let b' := advanceBox b X[j.val] scale
        decide (∀ s : Bool, 0 < mass b.lo X[j.val] s) &&
          ((decide (j = 0) && hit n b') || check n b')
      else true)

set_option maxRecDepth 500000 in
theorem accepted : check rounds (GlobalPrefix.start 7) = true := by native_decide

end AdaBoost.Seven.Replay
