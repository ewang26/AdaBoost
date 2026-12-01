import AdaBoost.Structural

open Filter
open scoped Topology

namespace AdaBoost

variable {I J : Type*} [Fintype I]

/-- Every prescribed choice in the word is uniquely maximizing and regular. -/
def StrictWord (M : I → J → ℝ) : List J → (I → ℝ) → Prop
  | [], _ => True
  | j :: w, a =>
      Regular M a j ∧ (∀ k, k ≠ j → edge M a k < edge M a j) ∧
        StrictWord M w (update M a j)

theorem strictWord_endpoint {M : I → J → ℝ} {states : ℕ → I → ℝ}
    {select : ℕ → J} (ht : Trajectory M states select) {w : List J} {t : ℕ}
    (hs : StrictWord M w (states t)) :
    states (t + w.length) = updateWord M w (states t) := by
  induction w generalizing t with
  | nil => simp [updateWord]
  | cons j w ih =>
    obtain ⟨_, hstrict, htail⟩ := hs
    have hselect := maximizing_eq_of_strict (ht.maximizing t) hstrict
    have hupdate : states (t + 1) = update M (states t) j := by rw [ht.step t, hselect]
    simp only [List.length_cons, updateWord, List.foldl_cons]
    rw [show t + (w.length + 1) = (t + 1) + w.length by omega, ← hupdate]
    exact ih (by simpa only [hupdate] using htail)

theorem strictWord_choices {M : I → J → ℝ} {states : ℕ → I → ℝ}
    {select : ℕ → J} (ht : Trajectory M states select) {w : List J} {t : ℕ}
    (hs : StrictWord M w (states t)) :
    ∀ k : Fin w.length, select (t + k.val) = w[k.val] := by
  induction w generalizing t with
  | nil => exact fun k => Fin.elim0 k
  | cons j w ih =>
    obtain ⟨_, hstrict, htail⟩ := hs
    have hsel := maximizing_eq_of_strict (ht.maximizing t) hstrict
    have hup : states (t + 1) = update M (states t) j := by rw [ht.step t, hsel]
    have hrest := ih (t := t + 1) (by simpa only [hup] using htail)
    intro k
    refine Fin.cases ?_ (fun l => ?_) k
    · simpa only [Fin.val_zero, Nat.add_zero, List.getElem_cons_zero] using hsel
    · simpa only [Fin.val_succ, Nat.add_assoc, Nat.add_comm 1 l.val, List.getElem_cons_succ]
        using hrest l

theorem continuousAt_updateWord {M : I → J → ℝ} {a : I → ℝ} {w : List J}
    (hM : SignMatrix M) (hw : StrictWord M w a) :
    ContinuousAt (updateWord M w) a := by
  induction w generalizing a with
  | nil => exact continuousAt_id
  | cons j w ih =>
    obtain ⟨hreg, _, htail⟩ := hw
    change ContinuousAt (updateWord M w ∘ fun x : I → ℝ => update M x j) a
    exact ContinuousAt.comp (f := fun x : I → ℝ => update M x j)
      (ih (a := update M a j) htail) (continuousAt_update hM hreg)

theorem eventually_regular {M : I → J → ℝ} {a : I → ℝ} {j : J}
    (h : Regular M a j) : ∀ᶠ b in 𝓝 a, Regular M b j :=
  (continuous_edge M j).abs.continuousAt.eventually_lt continuousAt_const h

theorem eventually_strictly_maximizing [Finite J] {M : I → J → ℝ} {a : I → ℝ} {j : J}
    (h : ∀ k, k ≠ j → edge M a k < edge M a j) :
    ∀ᶠ b in 𝓝 a, ∀ k, k ≠ j → edge M b k < edge M b j := by
  refine eventually_all.mpr fun k => ?_
  by_cases hk : k = j
  · exact .of_forall fun _ hkj => (hkj hk).elim
  · filter_upwards [(continuous_edge M k).continuousAt.eventually_lt
      (continuous_edge M j).continuousAt (h k hk)] with _ hb
    exact fun _ => hb

/-- A strict finite prefix is stable under nearby initial weights. -/
theorem eventually_strictWord [Finite J] {M : I → J → ℝ} {a : I → ℝ} {w : List J}
    (hM : SignMatrix M) (hw : StrictWord M w a) :
    ∀ᶠ b in 𝓝 a, StrictWord M w b := by
  induction w generalizing a with
  | nil => exact .of_forall fun _ => trivial
  | cons j w ih =>
    obtain ⟨hreg, hstrict, htail⟩ := hw
    have hcont := continuousAt_update hM hreg
    filter_upwards [eventually_regular hreg, eventually_strictly_maximizing hstrict,
      hcont.eventually (ih htail)] with b hbr hbs hbt
    exact ⟨hbr, hbs, hbt⟩

theorem continuous_product {K : Type*} :
    Continuous (fun ab : (I → ℝ) × (K → ℝ) => product ab.1 ab.2) := by
  apply continuous_pi
  intro p
  exact ((continuous_apply p.1).comp continuous_fst).mul
    ((continuous_apply p.2).comp continuous_snd)

/-- An open terminal condition after a strict product-start prefix persists
for initial marginals in a neighborhood in the product topology. -/
theorem eventually_product_prefix_endpoint {K : Type*} [Fintype K] [Finite J]
    {M : I × K → J → ℝ} {a : I → ℝ} {b : K → ℝ} {w : List J}
    (hM : SignMatrix M) (hw : StrictWord M w (product a b))
    {P : (I × K → ℝ) → Prop}
    (hP : ∀ᶠ z in 𝓝 (updateWord M w (product a b)), P z) :
    ∀ᶠ ab : (I → ℝ) × (K → ℝ) in 𝓝 (a, b),
      StrictWord M w (product ab.1 ab.2) ∧ P (updateWord M w (product ab.1 ab.2)) := by
  have heventual : ∀ᶠ q in 𝓝 (product a b), P (updateWord M w q) :=
    (continuousAt_updateWord hM hw).eventually hP
  have hprod : ContinuousAt (fun ab : (I → ℝ) × (K → ℝ) => product ab.1 ab.2) (a, b) :=
    continuous_product.continuousAt
  exact hprod.eventually ((eventually_strictWord hM hw).and heventual)

end AdaBoost
