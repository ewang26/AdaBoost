import Minimum.GlobalStack

/-! Affine relations of signs yield exact linear relations of log increments.
The resulting secant matrix controls differences of two reachable states. -/
namespace AdaBoost.Grid
variable {n : ℕ}

def direct (A : M n) (i : Fin n) : Bool :=
  decide (∀ j : Fin n, A[i.val][j.val] = if i = j then 1 else 0)

def chartOK (H : Fin n → Bool) (A : M n) (v : V n) (r δ : ℤ) : Bool :=
  decide (0 ≤ r ∧ 0 ≤ δ ∧ ∀ i : Fin n, direct A i = true ∨
    H i = true ∧ |v[i.val]| ≤ S ∧ total (fun j : Fin n => A[i.val][j.val]) = 1 ∧
    ∀ j : Fin n, A[i.val][j.val] ≠ 0 → H j = true ∧ 2 * (r + δ) < v[j.val] ∧ v[j.val] ≤ S)

def compatible (H : Fin n → Bool) (A : M n) (c : Fin n → Bool) : Bool :=
  decide (∀ i : Fin n, H i = true →
    total (fun j : Fin n => A[i.val][j.val] * (if c j then -1 else 1)) =
      if c i then -1 else 1)

def chartEntry (a p w : ℤ) : ℤ := lo ((a:ℚ) * rat p / rat w)

def chartError (a w r δ : ℤ) : ℤ :=
  if a = 0 then 0 else hi (4 * |(a:ℚ)| * (rat r + rat δ) / rat w ^ 2) + 1

def chart (A : M n) (v : V n) (r δ : ℤ) : Block n :=
  ⟨tab (fun i : Fin n => tab fun j : Fin n =>
    if direct A i then (if i = j then S else 0)
    else chartEntry A[i.val][j.val] v[i.val] v[j.val]),
   big (fun i : Fin n => if direct A i then 0
     else total fun j : Fin n => chartError A[i.val][j.val] v[j.val] r δ), 0⟩

def LogInvariant (H : Fin n → Bool) (A : M n) (z x : R n) : Prop :=
  ∀ i : Fin n, H i = true →
    ∑ j : Fin n, (A[i.val][j.val] : ℝ) * (Real.log (x j) - Real.log (z j)) =
      Real.log (x i) - Real.log (z i)

end AdaBoost.Grid
