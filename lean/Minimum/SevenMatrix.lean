import AdaBoost.Basic

/-! Seven examples. Columns D, H, E, C, G, A, J, X have error masks
101, 88, 67, 14, 21, 40, 18, 52, counting rows from zero. -/
namespace AdaBoost.Seven
set_option maxHeartbeats 800000
abbrev State := Fin 7 → ℝ
abbrev Choice := Fin 8 ⊕ Fin 8

def matrix : Fin 7 → Fin 8 → ℝ :=
  !![-1,  1, -1,  1, -1,  1,  1,  1;
      1,  1, -1, -1,  1,  1, -1,  1;
     -1,  1,  1, -1, -1,  1,  1, -1;
      1, -1,  1, -1,  1, -1,  1,  1;
      1, -1,  1,  1, -1,  1, -1, -1;
     -1,  1,  1,  1,  1, -1,  1, -1;
     -1, -1, -1,  1,  1,  1,  1,  1]

theorem signs : SignMatrix matrix := by
  intro i j
  fin_cases i <;> fin_cases j <;> first | exact Or.inl rfl | exact Or.inr rfl

theorem mixed : MixedColumns matrix := by
  intro j
  fin_cases j
  · exact ⟨⟨1, rfl⟩, ⟨0, rfl⟩⟩
  · exact ⟨⟨0, rfl⟩, ⟨3, rfl⟩⟩
  · exact ⟨⟨2, rfl⟩, ⟨0, rfl⟩⟩
  · exact ⟨⟨0, rfl⟩, ⟨1, rfl⟩⟩
  · exact ⟨⟨1, rfl⟩, ⟨0, rfl⟩⟩
  · exact ⟨⟨0, rfl⟩, ⟨3, rfl⟩⟩
  · exact ⟨⟨0, rfl⟩, ⟨1, rfl⟩⟩
  · exact ⟨⟨0, rfl⟩, ⟨2, rfl⟩⟩

theorem signsAugment : SignMatrix (augment matrix) := signMatrix_augment signs

theorem mixedAugment : MixedColumns (augment matrix) := mixedColumns_augment mixed

/-- Average the two words DHEAJ and DCGAJ. Every row receives
four mistakes across the ten column occurrences. -/
theorem score (w : State) :
    2 * edge matrix w 0 + edge matrix w 1 + edge matrix w 2 + edge matrix w 3 +
    edge matrix w 4 + 2 * edge matrix w 5 + 2 * edge matrix w 6 = 2 * ∑ i, w i := by
  norm_num [edge, matrix, Fin.sum_univ_succ]
  ring

theorem marginLower (w : State) (hw : Distribution w) :
    ∃ j, 1 / 5 ≤ edge matrix w j := by
  by_contra! h
  linarith only [score w, hw.2, h 0, h 1, h 2, h 3, h 4, h 5, h 6]

/-- Every column misses exactly two of the five equally weighted rows. -/
noncomputable def witness : State := ![1/5, 1/5, 0, 1/5, 1/5, 1/5, 0]

theorem witnessDistribution : Distribution witness := by
  refine ⟨fun i => ?_, ?_⟩
  · fin_cases i <;> norm_num [witness]
  · norm_num [witness, Fin.sum_univ_succ]

theorem witnessEdge (j : Fin 8) : edge matrix witness j = 1 / 5 := by
  fin_cases j <;> norm_num [edge, matrix, witness, Fin.sum_univ_succ]

theorem margin : HasMargin matrix (1 / 5) :=
  ⟨marginLower, witness, witnessDistribution, fun j => (witnessEdge j).le⟩

theorem marginAugment : HasMargin (augment matrix) (1 / 5) :=
  hasMargin_augment (by norm_num) marginLower ⟨witness, witnessDistribution, witnessEdge⟩

theorem margin_eq : weakLearningMargin matrix = 1 / 5 := margin.weakLearningMargin_eq

theorem marginAugment_eq : weakLearningMargin (augment matrix) = 1 / 5 :=
  marginAugment.weakLearningMargin_eq

end AdaBoost.Seven
