import Minimum.GlobalMatched
import Minimum.GlobalFast
import Minimum.GlobalChart
namespace AdaBoost.Grid
open Extras GlobalPrefix
variable {n : ℕ}

structure Params (n : ℕ) where
  H : Mask n
  X : Array ℕ
  T : ℤ
  b : ℤ
  width : ℤ

structure Frame (n : ℕ) where
  v : V n
  B : List (V n)
  stack : Stack n

def init (v : V n) : Frame n := ⟨v,[Vector.replicate n S],[]⟩

def charge (p : Params n) (f : Frame n) (c : Mask n) : ℤ :=
  let m := mult p.H c f.v p.T
  inc (max (m true) (m false)) (sumBox p.H f.B)

def allowed (p : Params n) (f : Frame n) (c : Mask n) : Prop :=
  valid p.H c p.X f.v p.T p.T = true ∧
  (∀ i : Fin n, 0 ≤ f.v[i.val]) ∧
  (∀ s : Bool, (n : ℤ)*p.T < group f.v p.H c s) ∧
  0 ≤ sumBox p.H f.B ∧ inc (sumBox p.H f.B) p.b ≤ p.T ∧ 0 ≤ charge p f c
instance (p : Params n) (f : Frame n) (c : Mask n) : Decidable (allowed p f c) := by
  unfold allowed; infer_instance

def block (p : Params n) (f : Frame n) (c : Mask n) : Block n :=
  { (Grid.calc f.v p.H c p.T).2 with add := 1 + inc (charge p f c) p.b }

def next (p : Params n) (f : Frame n) (c : Mask n) : Frame n :=
  ⟨(Grid.calc f.v p.H c p.T).1, propagate p.H c p.X (mult p.H c f.v p.T) f.B,
   push 0 (block p f c) f.stack⟩

def fitsTube (p : Params n) (f : Frame n) : Bool :=
  match joined f.stack with
  | none => false
  | some a => decide (spread a p.width ≤ p.T)

def trace (p : Params n) : List ℕ → Frame n → Option (Frame n)
  | [], f => some f
  | k::ks, f =>
    if allowed p f (bad k) then
      let g := next p f (bad k)
      if fitsTube p g then trace p ks g else none
    else none

def distance (v w : V n) : ℤ := big fun i : Fin n => |v[i.val]-w[i.val]|
def rate (H : Mask n) (B : List (V n)) : ℤ :=
  B.foldr (fun p z => max (big fun i : Fin n => if H i then 0 else p[i.val]) z) 0

def closes (a l : Block n) (w v : V n) (r δ : ℤ) : Prop :=
  0 ≤ a.add ∧ 0 ≤ gain (comp a l) ∧ gain (comp a l) < S ∧
  distance v w + δ + spread a δ + 2*a.add + inc (gain (comp a l)) r < r
instance (a l : Block n) (w v : V n) (r δ : ℤ) : Decidable (closes a l w v r δ) := by
  unfold closes; infer_instance

end AdaBoost.Grid
