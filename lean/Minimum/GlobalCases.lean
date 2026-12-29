import Minimum.GlobalStart
import Minimum.GlobalProgram
import Minimum.GlobalCoverageBase

/-! Independent validation of the proposed return words. Nothing in the
generator is trusted, including the length of the opening continuation. -/
namespace AdaBoost.Grid
open Extras GlobalPrefix
variable {n : ℕ}

structure Hint (n : ℕ) where
  pre : List ℕ
  H : Mask n
  A : M n
  r : ℤ
  T : ℤ
  word : List ℕ

def moreT : ℤ := S / 10^24
def moreP (X : Array ℕ) (H : Mask n) (s : Seed n) : Params n := ⟨H,X,moreT,s.b,s.δ⟩
def extend (X : Array ℕ) (H : Mask n) (s : Seed n) (pre : List ℕ) : Option (Seed n) :=
  if pre = [] then some s
  else if (∀ i, H i = true) ∧ 0 ≤ s.b ∧ s.δ ≤ moreT then
    match trace (moreP X H s) pre (init s.v) with
    | none => none
    | some f =>
      match joined f.stack with
      | none => none
      | some a => some ⟨f.v,spread a s.δ,0⟩
  else none

def params (X : Array ℕ) (d : Hint n) (s : Seed n) : Params n :=
  ⟨d.H, X, d.T, s.b, d.r + s.δ⟩

def checkReturn (X : Array ℕ) (d : Hint n) (s : Seed n) : Bool :=
  decide (0 < d.word.length ∧ 0 ≤ s.b ∧ d.r + s.δ ≤ d.T) &&
  chartOK d.H d.A s.v d.r s.δ &&
  d.word.all (fun k => compatible d.H d.A (bad k)) &&
  match trace (params X d s) d.word (init s.v) with
  | none => false
  | some f =>
    match joined f.stack with
    | none => false
    | some a => decide (0 ≤ rate d.H f.B ∧ rate d.H f.B < S ∧
       closes a (chart d.A s.v d.r s.δ) s.v f.v d.r s.δ)

def unpack (x : String) : List ℕ :=
  if x = "-" then [] else x.toList.map fun c => c.toNat - 65

def hint (e : Entry) (x : String) : Option (Hint e.rows) := do
  let [n,i,pre,h,a,r,t,w] := x.splitOn " " | none
  guard ((← n.toNat?) = e.rows ∧ (← i.toNat?) = e.id)
  let H ← h.toNat?
  let A := a.toList.toArray
  let B : M e.rows := tab fun k => tab fun j =>
    (((A[k.val*e.rows+j.val]?.getD '0').toNat : ℤ) - 49)
  return ⟨unpack pre, bad H, B, ← r.toInt?, ← t.toInt?, unpack w⟩

def confirm (e : Entry) (x : String) : Bool :=
  match hint e x with
  | none => false
  | some d =>
    match extend e.columns d.H (seed d.H e.target) d.pre with
    | none => false
    | some s => checkReturn e.columns d s

def cases56 := GlobalCoverage.entries 5 ++ GlobalCoverage.entries 6

def verify : List Entry → List String → Bool
  | [], [] => true
  | e::es, x::xs => confirm e x && verify es xs
  | _, _ => false
end AdaBoost.Grid
