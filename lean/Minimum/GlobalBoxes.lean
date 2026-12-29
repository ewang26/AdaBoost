import Minimum.GlobalGroups
import Minimum.GlobalPrefix

/-! Upper bounds on omitted rows for all variants of a projected column. -/
namespace AdaBoost.Grid.Extras
variable {n : ℕ}
abbrev Mask (n : ℕ) := Fin n → Bool

noncomputable def restrict (H : Mask n) (x : R n) : R n :=
  fun i => if H i then x i else 0

def outside (H : Mask n) : Mask n := fun i => !(H i)

def Covered (H : Mask n) (B : List (V n)) (x : R n) (b : ℝ) : Prop :=
  ∃ p ∈ B, ∀ i : Fin n, H i = false → x i ≤ vec p i * b

def sumBox (H : Mask n) (B : List (V n)) : ℤ :=
  B.foldr (fun p z => max (group p (outside H) (fun _ => true) true) z) 0

def agrees (H c d : Mask n) : Bool :=
  decide (∀ i, H i = true → d i = c i)

def variants (H c : Mask n) (X : Array ℕ) : List ℕ :=
  X.toList.filter (fun k => agrees H c (GlobalPrefix.bad k))

def mult (H c : Mask n) (v : V n) (T : ℤ) (s : Bool) : ℤ :=
  hi (1 / (2 * (rat (group v H c s) - (G H c s).card * rat T)))

def strict (H c d : Mask n) (v : V n) (T E : ℤ) : Bool :=
  let A := G H c true
  let B := G H d true
  decide (group v H c true + ((A \ B).card + (B \ A).card : ℤ) * T + E < group v H d true)

def valid (H c : Mask n) (X : Array ℕ) (v : V n) (T E : ℤ) : Bool :=
  !(variants H c X).isEmpty &&
  X.toList.all (fun k => agrees H c (GlobalPrefix.bad k) ||
    strict H c (GlobalPrefix.bad k) v T E) &&
  decide (∀ s : Bool, (G H c s).card * T < group v H c s)

/-- If the selected column a misses i and a competing variant d is correct
there, the mass at i cannot exceed the total mass missed only by d. -/
def tighten (H a : Mask n) (p : V n) (D : List ℕ) (i : Fin n) : ℤ :=
  D.foldr (fun k z =>
    let d : Mask n := GlobalPrefix.bad k
    if a i && !d i then
      min (group p (outside H) (fun j => d j && !a j) true) z
    else z) p[i.val]

def advance (H a : Mask n) (m : Bool → ℤ) (p : V n) (D : List ℕ) : V n :=
  tab (fun i => if H i then 0 else inc (tighten H a p D i) (m (a i)))

def dominates (p q : V n) : Bool :=
  decide (∀ i : Fin n, q[i.val] ≤ p[i.val])

/-- Discard a box only when another box contains it. -/
def retain (p : V n) (B : List (V n)) : List (V n) :=
  if B.any (fun q => dominates q p) then B
  else p :: B.filter (fun q => !dominates p q)

def propagate (H c : Mask n) (X : Array ℕ) (m : Bool → ℤ) (B : List (V n)) : List (V n) :=
  let D := variants H c X
  (B.flatMap fun p => D.map fun k => advance H (GlobalPrefix.bad k) m p D).foldr retain []

end AdaBoost.Grid.Extras
