import Minimum.SevenInvariant
import Minimum.SevenPrefixProof

/-! From a verified local transition to noncycling for a whole trajectory. -/
namespace AdaBoost.Seven

/-- The mode at a visit records the preceding word. If the word changes,
the previously growing row must already be large. -/
structure Transition (j : ℕ → Choice) (t : ℕ) (x y : State) (b b' : Bool) (g ε q : ℝ) : Prop where
  chosen : ∀ k (hk : k < (burst b').length), j (t+k) = .inl (burst b')[k]
  growth : b' = b → g * x (row b) ≤ y (row b)
  switch : b' ≠ b → (if b then x 4 else x 1)^2 ≤ q * (if b then x 1 else x 4)^2 ∧ ε ≤ x (row b)

/-- The region may carry any extra data, such as the stage of a finite
sequence after a switch. It need not determine the next mode uniquely. -/
theorem Updates.no_cycle_of_region {J σ : Type*} {M : Fin 7 → J → ℝ} {w : ℕ → State}
    {k : ℕ → J} {j : ℕ → Choice}
    (hm : SignMatrix M) (tr : Updates M w k) (pos : ∀ t, Positive (w t))
    (step : ∀ i, w (i+1) = update (augment matrix) (w i) (j i))
    (reg : ∀ i, Regular (augment matrix) (w i) (j i))
    (a : ℕ) (mode : σ → Bool) (R : ℕ → σ → Prop) {c g ε q : ℝ}
    (hc : 0 < c) (hg : 1 < g) (he : 0 < ε) (hq : 0 ≤ q) (hq1 : q < 1)
    (start : ∃ s, R a s)
    (lower : ∀ t s, R t s → c ≤ if mode s then w t 1 else w t 4)
    (advance : ∀ t s, R t s → ∃ s', R (t+5) s' ∧
      Transition j t (w t) (w (t+5)) (mode s) (mode s') g ε q) :
    ¬ FiniteCycle w := by
  classical
  let T (n : ℕ) := a + n*5
  have shift (n : ℕ) : T (n+1) = T n + 5 := by simp [T,Nat.add_mul,Nat.add_assoc]
  let A (n : ℕ) := {s : σ // R (T n) s}
  have next (n : ℕ) (s : A n) : ∃ s' : A (n+1),
      Transition j (T n) (w (T n)) (w (T (n+1))) (mode s.val) (mode s'.val) g ε q := by
    obtain ⟨s',hr,ht⟩ := advance (T n) s.val s.property
    rw [← shift] at hr ht
    exact ⟨⟨s',hr⟩,ht⟩
  obtain ⟨s₀,hs₀⟩ := start
  let path (n : ℕ) : A n := Nat.rec (motive := A) ⟨s₀,by simpa [T] using hs₀⟩
    (fun n s => (next n s).choose) n
  let b (n : ℕ) := mode (path n).val
  have move (n : ℕ) :
      Transition j (T n) (w (T n)) (w (T (n+1))) (b n) (b (n+1)) g ε q :=
    (next n (path n)).choose_spec
  have pot (n : ℕ) : potential (b (n+1)) (w (T (n+1))) =
      potential (b (n+1)) (w (T n)) := by
    rw [shift]
    exact potential_burst step reg (T n) (b (n+1)) (move n).chosen
  let I (n : ℕ) := potential (b n) (w (T n))
  refine Updates.no_cycle hm tr pos a b I hc hg he hq hq1 ?_ ?_ ?_
  · intro n
    exact potential_lower (b := b n) (tr.distribution _) (pos _)
      (lower _ _ (path n).property)
  · intro n h
    refine ⟨?_,(move n).growth h⟩
    unfold I
    rw [pot,h]
  · intro n h
    obtain ⟨ratio,big⟩ := (move n).switch h
    refine ⟨?_,big⟩
    have flip : ∀ x y : Bool, x ≠ y → x = !y := by decide
    unfold I
    rw [pot,flip _ _ h]
    exact potential_switch (pos _) ratio

theorem no_cycle_of_region {J σ : Type*} {M : Fin 7 → J → ℝ} {w : ℕ → State}
    {k : ℕ → J} {j : ℕ → Choice}
    (hm : SignMatrix M) (tr : Trajectory M w k) (pos : ∀ t, Positive (w t))
    (step : ∀ i, w (i+1) = update (augment matrix) (w i) (j i))
    (reg : ∀ i, Regular (augment matrix) (w i) (j i))
    (a : ℕ) (mode : σ → Bool) (R : ℕ → σ → Prop) {c g ε q : ℝ}
    (hc : 0 < c) (hg : 1 < g) (he : 0 < ε) (hq : 0 ≤ q) (hq1 : q < 1)
    (start : ∃ s, R a s)
    (lower : ∀ t s, R t s → c ≤ if mode s then w t 1 else w t 4)
    (advance : ∀ t s, R t s → ∃ s', R (t+5) s' ∧
      Transition j t (w t) (w (t+5)) (mode s) (mode s') g ε q) :
    ¬ FiniteCycle w := by
  exact Updates.no_cycle_of_region (k := k) hm ⟨tr.distribution,tr.regular,tr.step⟩ pos step reg
    a mode R hc hg he hq hq1 start lower advance

theorem Run.no_cycle_of_region {σ : Type*} {w : ℕ → State} {j : ℕ → Choice}
    (tr : Run w j) (a : ℕ) (mode : σ → Bool) (R : ℕ → σ → Prop) {c g ε q : ℝ}
    (hc : 0 < c) (hg : 1 < g) (he : 0 < ε) (hq : 0 ≤ q) (hq1 : q < 1)
    (start : ∃ s, R a s)
    (lower : ∀ t s, R t s → c ≤ if mode s then w t 1 else w t 4)
    (advance : ∀ t s, R t s → ∃ s', R (t+5) s' ∧
      Transition j t (w t) (w (t+5)) (mode s) (mode s') g ε q) :
    ¬ FiniteCycle w := by
  have reg (t : ℕ) : Regular (augment matrix) (w t) (j t) :=
    regular_of_positive signsAugment mixedAugment (tr.dist t) (tr.positive t)
  exact Updates.no_cycle_of_region (k := j) signsAugment ⟨tr.dist,reg,tr.step⟩ tr.positive tr.step reg
    a mode R hc hg he hq hq1 start lower advance

end AdaBoost.Seven
