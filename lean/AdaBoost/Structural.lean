import AdaBoost.Product

open scoped BigOperators

namespace AdaBoost

/-- The composition of the updates prescribed by a column word. -/
noncomputable def updateWord {I J : Type*} [Fintype I] (M : I → J → ℝ)
    (w : List J) (a : I → ℝ) : I → ℝ :=
  w.foldl (update M) a

/-- The prescribed phase-zero and phase-one words, using zero-based columns. -/
def word0 : List (Fin 4) := [0, 2, 3, 0, 1]
def word1 : List (Fin 4) := [0, 3, 2, 0, 1]

noncomputable def simplexA (p d : ℝ) : Fin 4 → ℝ :=
  ![p - 1 / 2, 1 - p, 1 / 2 - d, d]

noncomputable def simplexB (p d e : ℝ) : Fin 5 → ℝ :=
  ![p - 1 / 2, 1 - p, 1 / 2 - d - e, d, e]

theorem distribution_positive_simplexA {p d : ℝ} (hp : 1 / 2 < p) (hp' : p < 1)
    (hd : 0 < d) (hd' : d < 1 / 2) :
    Distribution (simplexA p d) ∧ Positive (simplexA p d) := by
  have hv : Positive (simplexA p d) := by
    intro i
    fin_cases i <;> simp [simplexA] <;> linarith
  exact ⟨⟨fun i => (hv i).le, by simp [simplexA, Fin.sum_univ_succ]⟩, hv⟩

theorem distribution_positive_simplexB {p d e : ℝ} (hp : 1 / 2 < p) (hp' : p < 1)
    (hd : 0 < d) (he : 0 < e) (hde : d + e < 1 / 2) :
    Distribution (simplexB p d e) ∧ Positive (simplexB p d e) := by
  have hv : Positive (simplexB p d e) := by
    intro i
    fin_cases i <;> simp [simplexB] <;> linarith
  exact ⟨⟨fun i => (hv i).le, by simp [simplexB, Fin.sum_univ_succ]⟩, hv⟩

/-- Appending a zero weight identifies the first four rows with a face of B. -/
def extendFace (a : Fin 4 → ℝ) : Fin 5 → ℝ := Fin.snoc a 0

@[simp] theorem LB_castSucc (i : Fin 4) (j : Fin 4) : LB i.castSucc j = LA i j := by
  fin_cases i <;> fin_cases j <;> rfl

@[simp] theorem edge_LB_face (a : Fin 4 → ℝ) (j : Fin 4) :
    edge LB (extendFace a) j = edge LA a j := by
  unfold edge
  rw [Fin.sum_univ_castSucc]
  simp only [extendFace, Fin.snoc_castSucc, Fin.snoc_last, LB_castSucc, zero_mul, add_zero]

theorem regular_LB_face (a : Fin 4 → ℝ) (j : Fin 4) (h : Regular LA a j) :
    Regular LB (extendFace a) j := by
  simpa only [Regular, edge_LB_face] using h

theorem update_LB_face (a : Fin 4 → ℝ) (j : Fin 4) :
    update LB (extendFace a) j = extendFace (update LA a j) := by
  funext i
  simp only [update, edge_LB_face]
  refine Fin.lastCases ?_ (fun r => ?_) i
  · simp only [extendFace, Fin.snoc_last, zero_div]
  · simp only [extendFace, Fin.snoc_castSucc, LB_castSucc, update]

theorem updateWord_LB_face (a : Fin 4 → ℝ) (w : List (Fin 4)) :
    updateWord LB w (extendFace a) = extendFace (updateWord LA w a) := by
  induction w generalizing a with
  | nil => rfl
  | cons j w ih =>
    simp only [updateWord, List.foldl_cons, update_LB_face]
    exact ih (update LA a j)

theorem simplexB_zero_eq_face (p d : ℝ) : simplexB p d 0 = extendFace (simplexA p d) := by
  funext i
  refine Fin.lastCases ?_ (fun r => ?_) i
  · have hz : extendFace (simplexA p d) (Fin.last 4) = 0 := by
      unfold extendFace
      exact Fin.snoc_last ..
    rw [hz]
    rfl
  · fin_cases r <;> simp [simplexB, simplexA, extendFace]

theorem updateWord_distribution_positive {I J : Type*} [Fintype I]
    {M : I → J → ℝ} (hM : SignMatrix M) (hm : MixedColumns M)
    (w : List J) (a : I → ℝ) (hd : Distribution a) (hp : Positive a) :
    Distribution (updateWord M w a) ∧ Positive (updateWord M w a) := by
  induction w generalizing a with
  | nil => exact ⟨hd, hp⟩
  | cons j w ih =>
    have hr : Regular M a j := regular_of_positive hM hm hd hp
    exact ih (update M a j) (update_distribution hM hr hd) (update_positive hM hr hp)

section Symmetry

variable {I J : Type*} [Fintype I]

theorem edge_comp_row_perm (M : I → J → ℝ) (r : I ≃ I) (c : J ≃ J)
    (h : ∀ i j, M (r i) (c j) = M i j) (a : I → ℝ) (j : J) :
    edge M (a ∘ r) j = edge M a (c j) := by
  unfold edge
  calc
    (∑ i, (a ∘ r) i * M i j) =
        ∑ i, a (r i) * M (r i) (c j) :=
      Finset.sum_congr rfl fun i _ => by rw [h]; rfl
    _ = ∑ i, a i * M i (c j) := r.sum_comp (fun i => a i * M i (c j))

theorem update_comp_row_perm (M : I → J → ℝ) (r : I ≃ I) (c : J ≃ J)
    (h : ∀ i j, M (r i) (c j) = M i j) (a : I → ℝ) (j : J) :
    update M (a ∘ r) j = update M a (c j) ∘ r := by
  funext i
  simp only [update, edge_comp_row_perm M r c h, Function.comp_apply, h]

theorem updateWord_comp_row_perm (M : I → J → ℝ) (r : I ≃ I) (c : J ≃ J)
    (h : ∀ i j, M (r i) (c j) = M i j) (a : I → ℝ) (w : List J) :
    updateWord M w (a ∘ r) = updateWord M (w.map c) a ∘ r := by
  induction w generalizing a with
  | nil => rfl
  | cons j w ih =>
    simp only [updateWord, List.foldl_cons, List.map_cons, update_comp_row_perm M r c h]
    exact ih (update M a (c j))

end Symmetry

/-- The third and fourth entries are swapped in each gadget. -/
def reflectA : Fin 4 ≃ Fin 4 := Equiv.swap 2 3
def reflectB : Fin 5 ≃ Fin 5 := Equiv.swap 2 3

theorem LA_reflection (i j : Fin 4) : LA (reflectA i) (reflectA j) = LA i j := by
  fin_cases i <;> fin_cases j <;> rfl

theorem LB_reflection (i : Fin 5) (j : Fin 4) : LB (reflectB i) (reflectA j) = LB i j := by
  fin_cases i <;> fin_cases j <;> rfl

theorem word0_map_reflect : word0.map reflectA = word1 := by decide

theorem reflect_word_A (a : Fin 4 → ℝ) :
    updateWord LA word0 (a ∘ reflectA) = updateWord LA word1 a ∘ reflectA := by
  simpa only [word0_map_reflect] using
    updateWord_comp_row_perm LA reflectA reflectA LA_reflection a word0

theorem reflect_word_B (b : Fin 5 → ℝ) :
    updateWord LB word0 (b ∘ reflectB) = updateWord LB word1 b ∘ reflectB := by
  simpa only [word0_map_reflect] using
    updateWord_comp_row_perm LB reflectB reflectA LB_reflection b word0

theorem simplexA_reflect (p d : ℝ) :
    simplexA p d ∘ reflectA = simplexA p (1 / 2 - d) := by
  funext i
  fin_cases i <;> simp [simplexA, reflectA, Equiv.swap_apply_def]

theorem simplexB_reflect (p d e : ℝ) :
    simplexB p d e ∘ reflectB = simplexB p (1 / 2 - d - e) e := by
  funext i
  fin_cases i <;> simp [simplexB, reflectB, Equiv.swap_apply_def]; ring

/-- A balanced second column puts the A distribution in its two-dimensional chart. -/
theorem simplexA_of_balanced {a : Fin 4 → ℝ} (ha : Distribution a) (he : edge LA a 1 = 0) :
    a = simplexA (1 - a 1) (a 3) := by
  have hm := ha.2
  norm_num [Fin.sum_univ_succ] at hm
  norm_num [edge, LA, Fin.sum_univ_succ] at he
  funext i
  fin_cases i <;> norm_num [simplexA] <;> linarith

/-- A balanced second column puts the B distribution in its three-dimensional chart. -/
theorem simplexB_of_balanced {b : Fin 5 → ℝ} (hb : Distribution b) (he : edge LB b 1 = 0) :
    b = simplexB (1 - b 1) (b 3) (b 4) := by
  have hm := hb.2
  norm_num [Fin.sum_univ_succ] at hm
  norm_num [edge, LB, Fin.sum_univ_succ] at he
  funext i
  fin_cases i <;> norm_num [simplexB] <;> linarith

end AdaBoost
