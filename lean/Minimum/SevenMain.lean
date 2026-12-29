import Minimum.SevenLocal
import Minimum.SevenTests

/-! The seven examples work both with and without negated columns. -/
namespace AdaBoost.Seven

theorem seven_noncycling {w : ℕ → State} {j : ℕ → Fin 8}
    (tr : Trajectory matrix w j) (start : w 0 = uniform (Fin 7)) : ¬ FiniteCycle w :=
  no_cycle_checked local_ok switch_ok (Run.original tr start)

theorem seven_augmented_noncycling {w : ℕ → State} {j : ℕ → Choice}
    (tr : Trajectory (augment matrix) w j) (start : w 0 = uniform (Fin 7)) : ¬ FiniteCycle w :=
  no_cycle_checked local_ok switch_ok (Run.augmented tr start)

def Counterexample {J : Type} [Fintype J] [Nonempty J] (M : Fin 7 → J → ℝ) : Prop :=
  SignMatrix M ∧ MixedColumns M ∧ weakLearningMargin M = 1/5 ∧
  (∃ w j, w 0 = uniform (Fin 7) ∧ Trajectory M w j) ∧
  ∀ w j, Trajectory M w j → w 0 = uniform (Fin 7) → ¬ FiniteCycle w

theorem seven : Counterexample matrix :=
  ⟨signs,mixed,margin_eq,exists_trajectory signs mixed uniform_distribution uniform_positive,
    fun _ _ => seven_noncycling⟩

theorem seven_augmented : Counterexample (augment matrix) ∧
    (∀ j : Choice, ∃ k : Choice, ∀ i, augment matrix i k = -augment matrix i j) :=
  ⟨⟨signsAugment,mixedAugment,marginAugment_eq,
    exists_trajectory signsAugment mixedAugment uniform_distribution uniform_positive,
    fun _ _ => seven_augmented_noncycling⟩,augment_negationClosed matrix⟩

end AdaBoost.Seven
