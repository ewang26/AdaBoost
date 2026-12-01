import AdaBoost.Basic

open scoped BigOperators
open Filter

namespace AdaBoost

section Product

variable {I K J L : Type*} [Fintype I] [Fintype K]

/-- Product distribution on the row pairs. -/
def product (a : I → ℝ) (b : K → ℝ) : I × K → ℝ :=
  fun p => a p.1 * b p.2

def marginalA (w : I × K → ℝ) : I → ℝ :=
  fun i => ∑ k, w (i, k)

def marginalB (w : I × K → ℝ) : K → ℝ :=
  fun k => ∑ i, w (i, k)

/-- The first block uses the first row index and the second block uses the second. -/
def blockProduct (A : I → J → ℝ) (B : K → L → ℝ) :
    I × K → J ⊕ L → ℝ :=
  fun i j => j.elim (A i.1) (B i.2)

theorem distribution_product {a : I → ℝ} {b : K → ℝ}
    (ha : Distribution a) (hb : Distribution b) : Distribution (product a b) := by
  refine ⟨fun p => mul_nonneg (ha.1 p.1) (hb.1 p.2), ?_⟩
  simp [product, Fintype.sum_prod_type, ← Finset.mul_sum, hb.2, ha.2]

theorem positive_product {a : I → ℝ} {b : K → ℝ}
    (ha : Positive a) (hb : Positive b) : Positive (product a b) :=
  fun p => mul_pos (ha p.1) (hb p.2)

theorem distribution_marginalA {w : I × K → ℝ} (hw : Distribution w) :
    Distribution (marginalA w) := by
  refine ⟨fun i => Finset.sum_nonneg fun k _ => hw.1 (i, k), ?_⟩
  exact (Fintype.sum_prod_type w).symm.trans hw.2

theorem distribution_marginalB {w : I × K → ℝ} (hw : Distribution w) :
    Distribution (marginalB w) := by
  refine ⟨fun k => Finset.sum_nonneg fun i _ => hw.1 (i, k), ?_⟩
  exact (Fintype.sum_prod_type_right w).symm.trans hw.2

theorem marginalA_product (a : I → ℝ) {b : K → ℝ} (hb : Distribution b) :
    marginalA (product a b) = a := by
  funext i
  simp [marginalA, product, ← Finset.mul_sum, hb.2]

theorem marginalB_product {a : I → ℝ} (b : K → ℝ) (ha : Distribution a) :
    marginalB (product a b) = b := by
  funext k
  simp [marginalB, product, ← Finset.sum_mul, ha.2]

@[simp] theorem edge_block_inl (A : I → J → ℝ) (B : K → L → ℝ)
    (w : I × K → ℝ) (j : J) :
    edge (blockProduct A B) w (.inl j) = edge A (marginalA w) j := by
  simp [edge, Fintype.sum_prod_type, blockProduct, marginalA, Finset.sum_mul]

@[simp] theorem edge_block_inr (A : I → J → ℝ) (B : K → L → ℝ)
    (w : I × K → ℝ) (j : L) :
    edge (blockProduct A B) w (.inr j) = edge B (marginalB w) j := by
  unfold edge
  rw [Fintype.sum_prod_type_right]
  simp [blockProduct, marginalB, Finset.sum_mul]

theorem update_block_inl (A : I → J → ℝ) (B : K → L → ℝ)
    (a : I → ℝ) {b : K → ℝ} (hb : Distribution b) (j : J) :
    update (blockProduct A B) (product a b) (.inl j) = product (update A a j) b := by
  funext p
  simp only [update, edge_block_inl, marginalA_product _ hb, blockProduct, Sum.elim_inl, product]
  exact (div_mul_eq_mul_div _ _ _).symm

theorem update_block_inr (A : I → J → ℝ) (B : K → L → ℝ)
    {a : I → ℝ} (b : K → ℝ) (ha : Distribution a) (j : L) :
    update (blockProduct A B) (product a b) (.inr j) = product a (update B b j) := by
  funext p
  simp only [update, edge_block_inr, marginalB_product _ ha, blockProduct, Sum.elim_inr, product]
  exact (mul_div_assoc _ _ _)

theorem signMatrix_blockProduct {A : I → J → ℝ} {B : K → L → ℝ}
    (ha : SignMatrix A) (hb : SignMatrix B) : SignMatrix (blockProduct A B) := by
  intro i j
  cases j with
  | inl j => exact ha i.1 j
  | inr j => exact hb i.2 j

theorem mixedColumns_blockProduct [Nonempty I] [Nonempty K]
    {A : I → J → ℝ} {B : K → L → ℝ}
    (ha : MixedColumns A) (hb : MixedColumns B) : MixedColumns (blockProduct A B) := by
  intro j
  cases j with
  | inl j =>
    obtain ⟨⟨p, hp⟩, ⟨n, hn⟩⟩ := ha j
    exact ⟨⟨(p, Classical.arbitrary K), hp⟩, ⟨(n, Classical.arbitrary K), hn⟩⟩
  | inr j =>
    obtain ⟨⟨p, hp⟩, ⟨n, hn⟩⟩ := hb j
    exact ⟨⟨(Classical.arbitrary I, p), hp⟩, ⟨(Classical.arbitrary I, n), hn⟩⟩

theorem hasMargin_blockProduct {A : I → J → ℝ} {B : K → L → ℝ} {α β : ℝ}
    (ha : HasMargin A α) (hb : HasMargin B β) : HasMargin (blockProduct A B) (max α β) := by
  refine ⟨?_, ?_⟩
  · intro w hw
    by_cases h : α ≤ β
    · obtain ⟨k, hk⟩ := hb.1 _ (distribution_marginalB hw)
      exact ⟨.inr k, by simpa only [edge_block_inr, max_eq_right h] using hk⟩
    · obtain ⟨j, hj⟩ := ha.1 _ (distribution_marginalA hw)
      exact ⟨.inl j, by simpa only [edge_block_inl, max_eq_left (le_of_not_ge h)] using hj⟩
  · obtain ⟨a, hda, hea⟩ := ha.2
    obtain ⟨b, hdb, heb⟩ := hb.2
    refine ⟨product a b, distribution_product hda hdb, fun j => ?_⟩
    cases j with
    | inl j =>
      rw [edge_block_inl, marginalA_product _ hdb]
      exact (hea j).trans (le_max_left _ _)
    | inr j =>
      rw [edge_block_inr, marginalB_product _ hda]
      exact (heb j).trans (le_max_right _ _)

/-- The product form remains invariant along any sequence of regular updates. -/
theorem product_form_of_steps {A : I → J → ℝ} {B : K → L → ℝ}
    {w : ℕ → I × K → ℝ} {select : ℕ → J ⊕ L} {a : I → ℝ} {b : K → ℝ}
    (hA : SignMatrix A) (hB : SignMatrix B) (ha : Distribution a) (hb : Distribution b)
    (hdis : ∀ t, Distribution (w t))
    (hreg : ∀ t, Regular (blockProduct A B) (w t) (select t))
    (hstep : ∀ t, w (t + 1) = update (blockProduct A B) (w t) (select t))
    (h0 : w 0 = product a b) (t : ℕ) :
    w t = product (marginalA (w t)) (marginalB (w t)) := by
  induction t with
  | zero => rw [h0, marginalA_product _ hb, marginalB_product _ ha]
  | succ t ih =>
    have hda := distribution_marginalA (hdis t)
    have hdb := distribution_marginalB (hdis t)
    have hr := hreg t
    cases hk : select t with
    | inl j =>
      have hrA : Regular A (marginalA (w t)) j := by
        simpa only [hk, Regular, edge_block_inl] using hr
      have hnext : w (t + 1) =
          product (update A (marginalA (w t)) j) (marginalB (w t)) :=
        calc
          w (t + 1) = update (blockProduct A B) (w t) (.inl j) := by rw [hstep t, hk]
          _ = update (blockProduct A B)
                  (product (marginalA (w t)) (marginalB (w t))) (.inl j) := congrArg
                    (fun q => update (blockProduct A B) q (.inl j)) ih
          _ = _ := update_block_inl A B _ hdb j
      rw [hnext, marginalA_product _ hdb,
        marginalB_product _ (update_distribution hA hrA hda)]
    | inr j =>
      have hrB : Regular B (marginalB (w t)) j := by
        simpa only [hk, Regular, edge_block_inr] using hr
      have hnext : w (t + 1) =
          product (marginalA (w t)) (update B (marginalB (w t)) j) :=
        calc
          w (t + 1) = update (blockProduct A B) (w t) (.inr j) := by rw [hstep t, hk]
          _ = update (blockProduct A B)
                  (product (marginalA (w t)) (marginalB (w t))) (.inr j) := congrArg
                    (fun q => update (blockProduct A B) q (.inr j)) ih
          _ = _ := update_block_inr A B _ hda j
      rw [hnext, marginalA_product _ (update_distribution hB hrB hdb),
        marginalB_product _ hda]

/-- The product form remains invariant along every maximizing trajectory. -/
theorem trajectory_product_form {A : I → J → ℝ} {B : K → L → ℝ}
    {w : ℕ → I × K → ℝ} {select : ℕ → J ⊕ L} {a : I → ℝ} {b : K → ℝ}
    (hA : SignMatrix A) (hB : SignMatrix B) (ha : Distribution a) (hb : Distribution b)
    (hw : Trajectory (blockProduct A B) w select) (h0 : w 0 = product a b) (t : ℕ) :
    w t = product (marginalA (w t)) (marginalB (w t)) :=
  product_form_of_steps hA hB ha hb hw.distribution hw.regular hw.step h0 t

/-- Augmenting the columns preserves product form: opposite columns give the
same row update. -/
theorem trajectory_augmented_product_form {A : I → J → ℝ} {B : K → L → ℝ}
    {w : ℕ → I × K → ℝ} {select : ℕ → (J ⊕ L) ⊕ (J ⊕ L)} {a : I → ℝ} {b : K → ℝ}
    (hA : SignMatrix A) (hB : SignMatrix B) (ha : Distribution a) (hb : Distribution b)
    (tr : Trajectory (augment (blockProduct A B)) w select) (h0 : w 0 = product a b) (t : ℕ) :
    w t = product (marginalA (w t)) (marginalB (w t)) := by
  let j := fun t => (select t).elim id id
  refine product_form_of_steps (select := j) hA hB ha hb tr.distribution ?_ ?_ h0 t
  · intro s
    have h := tr.regular s
    cases hs : select s <;> simpa only [Regular, hs, j, Sum.elim_inl, Sum.elim_inr,
      id_eq, edge_augment_inl, edge_augment_inr, abs_neg] using h
  · intro s
    have h := tr.step s
    cases hs : select s <;> simpa only [hs, j, Sum.elim_inl, Sum.elim_inr, id_eq,
      update_augment_inl, update_augment_inr] using h

theorem augmented_marginals_stepA {A : I → J → ℝ} {B : K → L → ℝ}
    {w : ℕ → I × K → ℝ} {select : ℕ → (J ⊕ L) ⊕ (J ⊕ L)} {t : ℕ} {j : J}
    (hA : SignMatrix A) (tr : Trajectory (augment (blockProduct A B)) w select)
    (hprod : w t = product (marginalA (w t)) (marginalB (w t)))
    (hj : select t = .inl (.inl j)) :
    marginalA (w (t + 1)) = update A (marginalA (w t)) j ∧
      marginalB (w (t + 1)) = marginalB (w t) := by
  have hda := distribution_marginalA (tr.distribution t)
  have hdb := distribution_marginalB (tr.distribution t)
  have hr : Regular A (marginalA (w t)) j := by
    simpa only [Regular, hj, edge_augment_inl, edge_block_inl] using tr.regular t
  have hup : w (t + 1) = product (update A (marginalA (w t)) j) (marginalB (w t)) :=
    calc
      w (t + 1) = update (blockProduct A B) (w t) (.inl j) := by
        rw [tr.step t, hj, update_augment_inl]
      _ = update (blockProduct A B)
             (product (marginalA (w t)) (marginalB (w t))) (.inl j) := congrArg
               (fun q => update (blockProduct A B) q (.inl j)) hprod
      _ = _ := update_block_inl A B _ hdb j
  exact ⟨by rw [hup, marginalA_product _ hdb],
    by rw [hup, marginalB_product _ (update_distribution hA hr hda)]⟩

theorem augmented_marginals_stepB {A : I → J → ℝ} {B : K → L → ℝ}
    {w : ℕ → I × K → ℝ} {select : ℕ → (J ⊕ L) ⊕ (J ⊕ L)} {t : ℕ} {j : L}
    (hB : SignMatrix B) (tr : Trajectory (augment (blockProduct A B)) w select)
    (hprod : w t = product (marginalA (w t)) (marginalB (w t)))
    (hj : select t = .inl (.inr j)) :
    marginalA (w (t + 1)) = marginalA (w t) ∧
      marginalB (w (t + 1)) = update B (marginalB (w t)) j := by
  have hda := distribution_marginalA (tr.distribution t)
  have hdb := distribution_marginalB (tr.distribution t)
  have hr : Regular B (marginalB (w t)) j := by
    simpa only [Regular, hj, edge_augment_inl, edge_block_inr] using tr.regular t
  have hup : w (t + 1) = product (marginalA (w t)) (update B (marginalB (w t)) j) :=
    calc
      w (t + 1) = update (blockProduct A B) (w t) (.inr j) := by
        rw [tr.step t, hj, update_augment_inl]
      _ = update (blockProduct A B)
             (product (marginalA (w t)) (marginalB (w t))) (.inr j) := congrArg
               (fun q => update (blockProduct A B) q (.inr j)) hprod
      _ = _ := update_block_inr A B _ hda j
  exact ⟨by rw [hup, marginalA_product _ (update_distribution hB hr hdb)],
    by rw [hup, marginalB_product _ hda]⟩

end Product

/-- The A gadget, with the paper's rows and columns in zero-based order. -/
def LA : Fin 4 → Fin 4 → ℝ :=
  !![1, 1, -1, -1; -1, 1, 1, 1; 1, -1, -1, 1; 1, -1, 1, -1]

/-- The B gadget differs by one additional, easier row. -/
def LB : Fin 5 → Fin 4 → ℝ :=
  !![1, 1, -1, -1; -1, 1, 1, 1; 1, -1, -1, 1; 1, -1, 1, -1; 1, -1, 1, 1]

abbrev CompactRow := Fin 4 × Fin 5
abbrev CompactColumn := Fin 4 ⊕ Fin 4

def M0 : CompactRow → CompactColumn → ℝ := blockProduct LA LB

theorem signMatrix_LA : SignMatrix LA := by
  intro i j
  fin_cases i <;> fin_cases j <;> norm_num [LA]

theorem signMatrix_LB : SignMatrix LB := by
  intro i j
  fin_cases i <;> fin_cases j <;> norm_num [LB]

theorem mixedColumns_LA : MixedColumns LA := by
  intro j
  fin_cases j
  · exact ⟨⟨0, rfl⟩, ⟨1, rfl⟩⟩
  · exact ⟨⟨0, rfl⟩, ⟨2, rfl⟩⟩
  · exact ⟨⟨1, rfl⟩, ⟨0, rfl⟩⟩
  · exact ⟨⟨1, rfl⟩, ⟨0, rfl⟩⟩

theorem mixedColumns_LB : MixedColumns LB := by
  intro j
  fin_cases j
  · exact ⟨⟨0, rfl⟩, ⟨1, rfl⟩⟩
  · exact ⟨⟨0, rfl⟩, ⟨2, rfl⟩⟩
  · exact ⟨⟨1, rfl⟩, ⟨0, rfl⟩⟩
  · exact ⟨⟨1, rfl⟩, ⟨0, rfl⟩⟩

theorem signMatrix_M0 : SignMatrix M0 := signMatrix_blockProduct signMatrix_LA signMatrix_LB

theorem mixedColumns_M0 : MixedColumns M0 := mixedColumns_blockProduct mixedColumns_LA mixedColumns_LB

def aNumerator : Fin 4 → ℕ := ![7, 18, 12, 13]
def bNumerator : Fin 5 → ℕ := ![8, 17, 11, 13, 1]

noncomputable def a0 (i : Fin 4) : ℝ := (aNumerator i : ℝ) / 50
noncomputable def b0 (i : Fin 5) : ℝ := (bNumerator i : ℝ) / 50

noncomputable def start : CompactRow → ℝ := product a0 b0

theorem distribution_a0 : Distribution a0 := by
  refine ⟨fun i => by unfold a0; positivity, ?_⟩
  norm_num [a0, aNumerator, Fin.sum_univ_succ]

theorem distribution_b0 : Distribution b0 := by
  refine ⟨fun i => by unfold b0; positivity, ?_⟩
  norm_num [b0, bNumerator, Fin.sum_univ_succ]

theorem positive_a0 : Positive a0 := by
  intro i
  fin_cases i <;> norm_num [a0, aNumerator]

theorem positive_b0 : Positive b0 := by
  intro i
  fin_cases i <;> norm_num [b0, bNumerator]

theorem distribution_start : Distribution start := distribution_product distribution_a0 distribution_b0

theorem positive_start : Positive start := positive_product positive_a0 positive_b0

/-- A dual witness proves a lower bound without needing the minimax theorem. -/
theorem margin_lower_of_witness {I J : Type*} [Fintype I] [Fintype J]
    {M : I → J → ℝ} {q : J → ℝ} (hq : Distribution q) {γ : ℝ}
    (hM : ∀ i, γ ≤ ∑ j, q j * M i j) (w : I → ℝ) (hw : Distribution w) :
    ∃ j, γ ≤ edge M w j := by
  classical
  by_contra! h
  have hqpos : ∃ j, 0 < q j := by
    by_contra! hh
    have hqzero : ∀ j, q j = 0 := fun j => le_antisymm (hh j) (hq.1 j)
    have hmass := hq.2
    simp [hqzero] at hmass
  obtain ⟨k, hk⟩ := hqpos
  have hlt : ∑ j, q j * edge M w j < ∑ j, q j * γ := by
    exact Finset.sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (h j).le (hq.1 j))
      ⟨k, Finset.mem_univ k, mul_lt_mul_of_pos_left (h k) hk⟩
  have hswap : ∑ j, q j * edge M w j = ∑ i, w i * (∑ j, q j * M i j) := by
    simp only [edge, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have hle : ∑ i, w i * γ ≤ ∑ i, w i * (∑ j, q j * M i j) :=
    Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hM i) (hw.1 i)
  rw [← hswap, ← Finset.sum_mul, hw.2, one_mul] at hle
  rw [← Finset.sum_mul, hq.2, one_mul] at hlt
  exact (not_lt_of_ge hle) hlt

private noncomputable def columnWitness : Fin 4 → ℝ := ![(2 : ℝ) / 5, 1 / 5, 1 / 5, 1 / 5]
noncomputable def marginWitnessA : Fin 4 → ℝ := ![(1 : ℝ) / 5, 2 / 5, 1 / 5, 1 / 5]
noncomputable def marginWitnessB : Fin 5 → ℝ := ![(1 : ℝ) / 5, 2 / 5, 1 / 5, 1 / 5, 0]

private theorem distribution_columnWitness : Distribution columnWitness := by
  refine ⟨fun i => ?_, ?_⟩
  · fin_cases i <;> norm_num [columnWitness]
  · norm_num [columnWitness, Fin.sum_univ_succ]

theorem distribution_marginWitnessA : Distribution marginWitnessA := by
  refine ⟨fun i => ?_, ?_⟩
  · fin_cases i <;> norm_num [marginWitnessA]
  · norm_num [marginWitnessA, Fin.sum_univ_succ]

theorem distribution_marginWitnessB : Distribution marginWitnessB := by
  refine ⟨fun i => ?_, ?_⟩
  · fin_cases i <;> norm_num [marginWitnessB]
  · norm_num [marginWitnessB, Fin.sum_univ_succ]

theorem edge_marginWitnessA (j : Fin 4) : edge LA marginWitnessA j = 1 / 5 := by
  fin_cases j <;> norm_num [edge, marginWitnessA, LA, Fin.sum_univ_succ]

theorem edge_marginWitnessB (j : Fin 4) : edge LB marginWitnessB j = 1 / 5 := by
  fin_cases j <;> norm_num [edge, marginWitnessB, LB, Fin.sum_univ_succ]

theorem margin_LA : HasMargin LA (1 / 5) := by
  refine ⟨margin_lower_of_witness distribution_columnWitness (fun i => ?_),
    marginWitnessA, distribution_marginWitnessA, fun j => (edge_marginWitnessA j).le⟩
  fin_cases i <;> norm_num [columnWitness, LA, Fin.sum_univ_succ]

theorem margin_LB : HasMargin LB (1 / 5) := by
  refine ⟨margin_lower_of_witness distribution_columnWitness (fun i => ?_),
    marginWitnessB, distribution_marginWitnessB, fun j => (edge_marginWitnessB j).le⟩
  fin_cases i <;> norm_num [columnWitness, LB, Fin.sum_univ_succ]

theorem margin_M0 : HasMargin M0 (1 / 5) := by
  simpa only [M0, max_self] using hasMargin_blockProduct margin_LA margin_LB

theorem equalEdgeWitness_M0 : ∃ w, Distribution w ∧ ∀ j, edge M0 w j = 1 / 5 := by
  refine ⟨product marginWitnessA marginWitnessB,
    distribution_product distribution_marginWitnessA distribution_marginWitnessB, fun j => ?_⟩
  cases j with
  | inl j =>
    simpa only [M0, edge_block_inl, marginalA_product _ distribution_marginWitnessB]
      using edge_marginWitnessA j
  | inr j =>
    simpa only [M0, edge_block_inr, marginalB_product _ distribution_marginWitnessA]
      using edge_marginWitnessB j

theorem margin_augment_M0 : HasMargin (augment M0) (1 / 5) :=
  hasMargin_augment (by norm_num) margin_M0.1 equalEdgeWitness_M0

end AdaBoost
