import AdaBoost.Interval

/-!
A sound interval replay for a finite list of AdaBoost choices on a sign matrix.
The executable part never compares floating-point values.
-/

namespace AdaBoost

open scoped BigOperators

/-- The value true encodes a +1, and false encodes a -1. -/
abbrev Signs (n m : ℕ) := Fin n → Fin m → Bool

namespace Prefix

variable {n m : ℕ}

/-- Mass of a sign group, which is `(1 + edge) / 2` for the positive group
on a normalized distribution. -/
def mass (p : Fin n → Bool) (w : Fin n → ℝ) : ℝ :=
  ∑ i, if p i then w i else 0

def massBounds (p : Fin n → Bool) (b : Fin n → Interval) : Interval :=
  Interval.sum fun i => if p i then b i else Interval.point 0

theorem massBounds_contains (p : Fin n → Bool) {b : Fin n → Interval} {w : Fin n → ℝ}
    (h : ∀ i, (b i).Contains (w i)) : (massBounds p b).Contains (mass p w) := by
  apply Interval.sum_contains
  intro i
  cases e : p i
  · simpa [e] using Interval.contains_point 0
  · simpa [e] using h i

def signGroup (s : Signs n m) (j : Fin m) (i : Fin n) : Fin n → Bool :=
  fun k => s k j == s i j

noncomputable def next (s : Signs n m) (w : Fin n → ℝ) (j : Fin m) (i : Fin n) : ℝ :=
  w i / (2 * mass (signGroup s j i) w)

def nextBounds (s : Signs n m) (b : Fin n → Interval) (j : Fin m) (i : Fin n) : Interval :=
  ((b i).divPos (massBounds (signGroup s j i) b).twice).round

/-- Certification conditions for one prescribed step. The gap is on positive mass,
so the corresponding edge gap is twice this value. -/
def StepOK (gap : ℚ) (s : Signs n m) (b : Fin n → Interval) (j : Fin m) : Prop :=
  (∀ i, 0 ≤ (b i).lo) ∧
  (∀ g : Bool, 0 < (massBounds (fun i => s i j == g) b).lo) ∧
  ∀ k : Fin m, k ≠ j →
    (massBounds (fun i => s i k) b).hi + gap < (massBounds (fun i => s i j) b).lo

instance (gap : ℚ) (s : Signs n m) (b : Fin n → Interval) (j : Fin m) :
    Decidable (StepOK gap s b j) := by
  unfold StepOK
  infer_instance

/-- A real-valued run with strict, unambiguous choices including all columns
of the supplied matrix. -/
inductive StrictRun (gap : ℚ) (s : Signs n m) :
    (Fin n → ℝ) → List (Fin m) → (Fin n → ℝ) → Prop
  | nil (w) : StrictRun gap s w [] w
  | cons {w w' js} (j : Fin m)
      (regular : ∀ g : Bool, 0 < mass (fun i => s i j == g) w)
      (strict : ∀ k : Fin m, k ≠ j →
        mass (fun i => s i k) w + (gap : ℝ) < mass (fun i => s i j) w)
      (rest : StrictRun gap s (next s w j) js w') :
      StrictRun gap s w (j :: js) w'

def replay (gap : ℚ) (s : Signs n m) (b : Vector Interval n) :
    List (Fin m) → Option (Vector Interval n)
  | [] => some b
  | j :: js =>
    if StepOK gap s (fun i => b[i.val]) j then
      replay gap s (Vector.ofFn (nextBounds s (fun i => b[i.val]) j)) js
    else none

theorem replay_sound {gap : ℚ} {s : Signs n m} {b : Vector Interval n}
    {w : Fin n → ℝ} {js : List (Fin m)} {out : Vector Interval n}
    (initial : ∀ i : Fin n, b[i.val].Contains (w i))
    (accepted : replay gap s b js = some out) :
    ∃ w', StrictRun gap s w js w' ∧ ∀ i : Fin n, out[i.val].Contains (w' i) := by
  induction js generalizing b w with
  | nil =>
    simp only [replay, Option.some.injEq] at accepted
    subst out
    exact ⟨w, .nil w, initial⟩
  | cons j js ih =>
    rw [replay] at accepted
    split at accepted
    next checked =>
      obtain ⟨nonneg, positive, larger⟩ := checked
      have positive' (g : Bool) : 0 < mass (fun i => s i j == g) w :=
        (by exact_mod_cast positive g : (0 : ℝ) < _).trans_le
          (massBounds_contains _ initial).1
      have nextContains (i : Fin n) :
          (nextBounds s (fun k => b[k.val]) j i).Contains (next s w j i) := by
        apply Interval.round_contains
        apply Interval.divPos_contains (initial i) (Interval.twice_contains (massBounds_contains _ initial))
        · exact nonneg i
        · exact mul_pos (by norm_num) (positive (s i j))
      obtain ⟨w', run, endpoint⟩ := ih
        (fun i => by simpa only [Vector.getElem_ofFn] using nextContains i) accepted
      refine ⟨w', .cons j positive' ?_ run, endpoint⟩
      intro k hk
      have compare : ((massBounds (fun i => s i k) (fun i => b[i.val])).hi : ℝ) + (gap : ℝ) <
          ((massBounds (fun i => s i j) (fun i => b[i.val])).lo : ℝ) := by exact_mod_cast larger k hk
      exact ((add_le_add (massBounds_contains (fun i => s i k) initial).2 le_rfl).trans_lt
        compare).trans_le (massBounds_contains (fun i => s i j) initial).1
    next => contradiction

end Prefix
end AdaBoost
