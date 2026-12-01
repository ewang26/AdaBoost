import AdaBoost.PrefixOriginal
import AdaBoost.Entry
import AdaBoost.Stability

/-! The certified strict entry word persists under perturbations in product starts. -/

open scoped BigOperators Topology
open Filter

namespace AdaBoost.Entry

open ConcretePrefix

private theorem mass_complement (s : Fin 20 → Bool) (a : Fin 20 → ℝ)
    (ha : Distribution a) :
    Prefix.mass (fun i => !s i) a = 1 - Prefix.mass s a := by
  unfold Prefix.mass
  rw [← ha.2, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  cases h : s i <;> simp [h]

private theorem strictWord_of_certificate
    {a out : Fin 20 → ℝ} {word : List (Fin 16)}
    (hc : Prefix.StrictRun gap signs a word out) {v : CompactRow → ℝ}
    (hv : Distribution v) (he : v ∘ rows = a) :
    StrictWord (augment M0) (word.map columns) v := by
  induction hc generalizing v with
  | nil => trivial
  | @cons a out word j hpos hstrict _ ih =>
    have hflat : Distribution (v ∘ rows) :=
      ⟨fun i => hv.1 (rows i), (rows.sum_comp v).trans hv.2⟩
    have had : Distribution a := he ▸ hflat
    have hedge (u : Fin 16) : edge (augment M0) v (columns u) =
        2 * Prefix.mass (fun i => signs i u) a - 1 := by
      rw [← edge_flatten, show flatMatrix = (fun i j => if signs i j then 1 else -1) from rfl,
        edge_mass signs _ hflat, he]
    have hreg : Regular (augment M0) v (columns j) := by
      apply abs_lt.mpr
      rw [hedge]
      have hp : 0 < Prefix.mass (fun i => signs i j) a := by simpa using hpos true
      have hn := hpos false
      have heq : (fun i => signs i j == false) = (fun i => !signs i j) := by
        funext i
        cases hi : signs i j <;> rfl
      rw [heq, mass_complement _ a had] at hn
      constructor <;> linarith
    have hup : update (augment M0) v (columns j) ∘ rows = Prefix.next signs a j := by
      rw [← he, next_eq_update signs hflat j]
      funext i
      change update (augment M0) v (columns j) (rows i) = update flatMatrix (v ∘ rows) j i
      unfold update
      rw [edge_flatten]
      simp only [flatMatrix, flatten_matrix, Function.comp_apply]
    refine ⟨hreg, ?_, ih (update_distribution (signMatrix_augment signMatrix_M0) hreg hv) hup⟩
    intro k hk
    let u : Fin 16 := columns.symm k
    have hu : columns u = k := columns.apply_symm_apply k
    have une : u ≠ j := by
      intro h
      apply hk
      rw [← hu, h]
    rw [← hu, hedge, hedge]
    have hgap : 0 ≤ (gap : ℝ) := by norm_num [gap]
    linarith [hstrict u une]

theorem strict_word_augmented :
    StrictWord (augment M0) (choices.map columns) start := by
  obtain ⟨_, hcert⟩ := strict_prefix
  exact strictWord_of_certificate hcert distribution_start rfl

/-- Recover an original column from the prefix's finite table. The certified
word contains original columns only, so the negative branch is irrelevant. -/
def originalColumn (j : Fin 16) : CompactColumn := (columns j).elim id id

private theorem strictWord_original_transfer {v : CompactRow → ℝ} {word : List (Fin 16)}
    (honly : ∀ j ∈ word, ∃ k : CompactColumn, columns j = .inl k)
    (hs : StrictWord (augment M0) (word.map columns) v) :
    StrictWord M0 (word.map originalColumn) v ∧
      updateWord M0 (word.map originalColumn) v =
        updateWord (augment M0) (word.map columns) v := by
  induction word generalizing v with
  | nil => exact ⟨trivial, rfl⟩
  | cons j w ih =>
    obtain ⟨k, hk⟩ := honly j (List.mem_cons_self (a := j) (l := w))
    have ho : originalColumn j = k := by simp [originalColumn, hk]
    change StrictWord (augment M0) (columns j :: w.map columns) v at hs
    rw [hk] at hs
    obtain ⟨hr, hp, htail⟩ := hs
    simp only [update_augment_inl] at htail
    have honly' (u : Fin 16) (hu : u ∈ w) := honly u (List.mem_cons_of_mem j hu)
    obtain ⟨hstrict, heq⟩ := ih honly' htail
    simp only [List.map_cons, ho, updateWord, List.foldl_cons, hk, update_augment_inl]
    refine ⟨⟨?_, ?_, hstrict⟩, heq⟩
    · simpa only [Regular, edge_augment_inl] using hr
    · intro q hq
      simpa only [edge_augment_inl] using hp (.inl q) (fun e => hq (Sum.inl.inj e))

theorem strict_original_transfer {v : CompactRow → ℝ}
    (hs : StrictWord (augment M0) (choices.map columns) v) :
    StrictWord M0 (choices.map originalColumn) v ∧
      updateWord M0 (choices.map originalColumn) v =
        updateWord (augment M0) (choices.map columns) v :=
  strictWord_original_transfer choices_are_original hs

theorem strict_original_trajectory_entry {v : CompactRow → ℝ}
    {w : ℕ → CompactRow → ℝ} {j : ℕ → CompactColumn}
    (h : StrictWord (augment M0) (choices.map columns) v)
    (tr : Trajectory M0 w j) (hstart : w 0 = v) :
    w 140 = updateWord (augment M0) (choices.map columns) v := by
  obtain ⟨hs, heq⟩ := strict_original_transfer h
  have hs' : StrictWord M0 (choices.map originalColumn) (w 0) := hstart.symm ▸ hs
  simpa only [List.length_map, choices_length, zero_add, hstart, heq]
    using strictWord_endpoint tr (t := 0) hs'

theorem strict_augmented_trajectory_entry {v : CompactRow → ℝ}
    {w : ℕ → CompactRow → ℝ} {j : ℕ → Column}
    (h : StrictWord (augment M0) (choices.map columns) v)
    (tr : Trajectory (augment M0) w j) (hstart : w 0 = v) :
    w 140 = updateWord (augment M0) (choices.map columns) v := by
  have hs : StrictWord (augment M0) (choices.map columns) (w 0) := hstart.symm ▸ h
  simpa only [List.length_map, choices_length, zero_add, hstart]
    using strictWord_endpoint tr (t := 0) hs

theorem strict_augmented_trajectory_choices {v : CompactRow → ℝ}
    {w : ℕ → CompactRow → ℝ} {j : ℕ → Column}
    (h : StrictWord (augment M0) (choices.map columns) v)
    (tr : Trajectory (augment M0) w j) (hstart : w 0 = v) :
    ∀ k : Fin choices.length, j k.val = columns choices[k.val] := by
  intro k
  have hs : StrictWord (augment M0) (choices.map columns) (w 0) := hstart.symm ▸ h
  have hk : k.val < (choices.map columns).length := by simpa using k.isLt
  simpa only [zero_add, List.getElem_map]
    using strictWord_choices tr (t := 0) hs ⟨k.val, hk⟩

/-- The perturbed product start has exactly the same forced word. Any ambient
open condition at the nominal endpoint persists at the perturbed endpoint. -/
theorem nearby_product_entry {P : (CompactRow → ℝ) → Prop}
    (hP : ∀ᶠ z in 𝓝 (updateWord (augment M0) (choices.map columns) start), P z) :
    ∀ᶠ ab : (Fin 4 → ℝ) × (Fin 5 → ℝ) in 𝓝 (a0, b0),
      StrictWord (augment M0) (choices.map columns) (product ab.1 ab.2) ∧
      P (updateWord (augment M0) (choices.map columns) (product ab.1 ab.2)) :=
  eventually_product_prefix_endpoint (signMatrix_augment signMatrix_M0) strict_word_augmented hP

end AdaBoost.Entry
