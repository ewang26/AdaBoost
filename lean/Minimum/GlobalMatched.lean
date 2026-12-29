import Minimum.GlobalBoxes
import Minimum.GlobalStack
namespace AdaBoost.Grid
open Extras GlobalPrefix
variable {n : ℕ} {X : Array ℕ}

/-- Every occurrence of a word has the same signs on the core, and
each sign has core mass of at least one grid unit. -/
structure Matched (H : Mask n) (w : ℕ → R n) (j : ℕ → Cols X) (a : ℕ) (s : List ℕ) : Prop where
  agree : ∀ t (ht : t < s.length) (i : Fin n), H i = true →
    bad X[(j (a+t)).val] i = bad s[t] i
  floor : ∀ t (ht : t < s.length) b, val 1 ≤ ∑ i ∈ G H (bad s[t]) b, w (a+t) i

def Small (H : Mask n) (x : R n) (b : ℝ) : Prop := ∀ i, H i = false → x i ≤ b
end AdaBoost.Grid
