import AdaBoost.Locking

/-! Transfer the checked local words to all phase pairs and to the product trajectory. -/

namespace AdaBoost.Locking

theorem Boundary.reflected {n : ℕ} {M : Fin n → Fin 4 → ℝ} {a : Fin n → ℝ}
    (hB : Boundary M a) (r : Fin n ≃ Fin n) (c : Fin 4 ≃ Fin 4)
    (hM : ∀ i j, M (r i) (c j) = M i j) : Boundary M (a ∘ r) := by
  intro j
  rw [edge_comp_row_perm M r c hM]
  exact hB (c j)

theorem CertifiedWord.reflected {n : ℕ} {M : Fin n → Fin 4 → ℝ} {a : Fin n → ℝ}
    {first : Bool} {w : List (Fin 4)} (h : CertifiedWord M first a w)
    (r : Fin n ≃ Fin n) (c : Fin 4 ≃ Fin 4) (hM : ∀ i j, M (r i) (c j) = M i j) :
    CertifiedWord M first (a ∘ r) (w.map c.symm) := by
  induction h with
  | nil first a => exact .nil first (a ∘ r)
  | @cons first a w j hreg hlocal hlate haneg hfneg hrest ih =>
    simp only [List.map_cons]
    have he (k : Fin 4) : edge M (a ∘ r) k = edge M a (c k) :=
      edge_comp_row_perm M r c hM a k
    refine .cons (c.symm j) ?_ ?_ ?_ ?_ ?_ ?_
    · simpa only [Regular, he, Equiv.apply_symm_apply] using hreg
    · intro k hk
      simp only [he, Equiv.apply_symm_apply]
      exact hlocal (c k) (by intro h; apply hk; exact (Equiv.eq_symm_apply c).mpr h)
    · simpa only [he, Equiv.apply_symm_apply] using hlate
    · intro k
      simpa only [he, Equiv.apply_symm_apply] using haneg (c k)
    · simpa only [he, Equiv.apply_symm_apply] using hfneg
    · simpa only [update_comp_row_perm M r c hM, Equiv.apply_symm_apply] using ih

abbrev phaseWord (phase : Bool) : List (Fin 4) := if phase then word1 else word0

noncomputable def physicalA (phase : Bool) (a : Fin 4 → ℝ) : Fin 4 → ℝ :=
  if phase then a ∘ reflectA else a

noncomputable def physicalB (phase : Bool) (b : Fin 5 → ℝ) : Fin 5 → ℝ :=
  if phase then b ∘ reflectB else b

/-- After normalizing the output phase, a gadget advances by the same map
in either physical phase. -/
noncomputable def advanceA (a : Fin 4 → ℝ) : Fin 4 → ℝ :=
  updateWord LA word0 a ∘ reflectA

noncomputable def advanceB (b : Fin 5 → ℝ) : Fin 5 → ℝ :=
  updateWord LB word0 b ∘ reflectB

theorem word1_map_reflect : word1.map reflectA = word0 := by decide

theorem normalizedStepA (phase : Bool) (a : Fin 4 → ℝ) :
    updateWord LA (phaseWord phase) (physicalA phase a) = physicalA (!phase) (advanceA a) := by
  cases phase
  · funext i
    change updateWord LA word0 a i = updateWord LA word0 a (reflectA (reflectA i))
    have hr : reflectA (reflectA i) = i := by fin_cases i <;> decide
    rw [hr]
  · change updateWord LA word1 (a ∘ reflectA) = updateWord LA word0 a ∘ reflectA
    rw [updateWord_comp_row_perm LA reflectA reflectA LA_reflection, word1_map_reflect]

theorem normalizedStepB (phase : Bool) (b : Fin 5 → ℝ) :
    updateWord LB (phaseWord phase) (physicalB phase b) = physicalB (!phase) (advanceB b) := by
  cases phase
  · funext i
    change updateWord LB word0 b i = updateWord LB word0 b (reflectB (reflectB i))
    have hr : reflectB (reflectB i) = i := by fin_cases i <;> decide
    rw [hr]
  · change updateWord LB word1 (b ∘ reflectB) = updateWord LB word0 b ∘ reflectB
    rw [updateWord_comp_row_perm LB reflectB reflectA LB_reflection, word1_map_reflect]

theorem phaseWord_first (p : Bool) : ∃ w, phaseWord p = 0 :: w := by
  cases p <;> exact ⟨_, rfl⟩

theorem phaseWord_length (p : Bool) : (phaseWord p).length = 5 := by cases p <;> rfl

theorem word0_map_reflect_symm : word0.map reflectA.symm = word1 := by decide

theorem localA_physical {p d : ℝ} (hp : pBox.Contains p) (hd : dBoxA.Contains d)
    (ha : Distribution (simplexA p d)) (phase : Bool) :
    Boundary LA (physicalA phase (simplexA p d)) ∧
      CertifiedWord LA true (physicalA phase (simplexA p d)) (phaseWord phase) := by
  obtain ⟨hB, hC⟩ := localA hp hd ha
  cases phase
  · exact ⟨hB, hC⟩
  · refine ⟨hB.reflected reflectA reflectA LA_reflection, ?_⟩
    change CertifiedWord LA true (simplexA p d ∘ reflectA) word1
    simpa only [word0_map_reflect_symm]
      using hC.reflected reflectA reflectA LA_reflection

theorem localB_physical {p d e : ℝ} (hp : pBox.Contains p) (hd : dBoxB.Contains d)
    (he : eBox.Contains e) (hb : Distribution (simplexB p d e)) (phase : Bool) :
    Boundary LB (physicalB phase (simplexB p d e)) ∧
      CertifiedWord LB true (physicalB phase (simplexB p d e)) (phaseWord phase) := by
  obtain ⟨hB, hC⟩ := localB hp hd he hb
  cases phase
  · exact ⟨hB, hC⟩
  · refine ⟨hB.reflected reflectB reflectA LB_reflection, ?_⟩
    change CertifiedWord LB true (simplexB p d e ∘ reflectB) word1
    simpa only [word0_map_reflect_symm]
      using hC.reflected reflectB reflectA LB_reflection

theorem edge_LA_first (p d : ℝ) (phase : Bool) :
    edge LA (physicalA phase (simplexA p d)) 0 = 2 * p - 1 := by
  have h0 : edge LA (simplexA p d) 0 = 2 * p - 1 := by
    norm_num [edge, LA, simplexA, Fin.sum_univ_succ] <;> ring
  cases phase
  · exact h0
  · rw [show physicalA true (simplexA p d) = simplexA p d ∘ reflectA from rfl,
      edge_comp_row_perm LA reflectA reflectA LA_reflection]
    exact h0

theorem edge_LB_first (p d e : ℝ) (phase : Bool) :
    edge LB (physicalB phase (simplexB p d e)) 0 = 2 * p - 1 := by
  have h0 : edge LB (simplexB p d e) 0 = 2 * p - 1 := by
    norm_num [edge, LB, simplexB, Fin.sum_univ_succ] <;> ring
  cases phase
  · exact h0
  · rw [show physicalB true (simplexB p d e) = simplexB p d e ∘ reflectB from rfl,
      edge_comp_row_perm LB reflectB reflectA LB_reflection]
    exact h0

section ProductInterface

variable {n m : ℕ} {I J : Type*} [Fintype I]

/-- View a packed active gadget and its frozen partner inside a sign matrix.
The column equivalence puts the active block first for either choice of active gadget. -/
structure Packed (M : I → J → ℝ) (A : Fin n → Fin 4 → ℝ) (B : Fin m → Fin 4 → ℝ)
    (b : Fin m → ℝ) (pack : (Fin n → ℝ) → I → ℝ) (cols : (Fin 4 ⊕ Fin 4) ≃ J) : Prop where
  activeEdge : ∀ a, Distribution a → ∀ j, edge M (pack a) (cols (.inl j)) = edge A a j
  frozenEdge : ∀ a, Distribution a → ∀ j, edge M (pack a) (cols (.inr j)) = edge B b j
  activeUpdate : ∀ a, Distribution a → ∀ j, update M (pack a) (cols (.inl j)) = pack (update A a j)

variable {M : I → J → ℝ} {A : Fin n → Fin 4 → ℝ} {B : Fin m → Fin 4 → ℝ}
variable {b : Fin m → ℝ} {pack : (Fin n → ℝ) → I → ℝ} {cols : (Fin 4 ⊕ Fin 4) ≃ J}

theorem Packed.strictly_maximizing_late (H : Packed M A B b pack cols)
    {a : Fin n → ℝ} (ha : Distribution a) (hB : Boundary B b) {j : Fin 4}
    (hlocal : ∀ k, k ≠ j → edge A a k + 1 / 40 < edge A a j)
    (hlate : (boundaryCeiling : ℝ) + 3 / 40 < edge A a j)
    (haneg : ∀ k, -edge A a k + 1 / 4 < edge A a j)
    (hfneg : (negativeCeiling : ℝ) + 1 / 4 < edge A a j) :
    ∀ k, k ≠ Sum.inl (cols (.inl j)) →
      edge (augment M) (pack a) k < edge (augment M) (pack a) (.inl (cols (.inl j))) := by
  intro k hk
  rw [edge_augment_inl, H.activeEdge a ha j]
  cases k with
  | inl k =>
    have he : cols (cols.symm k) = k := cols.apply_symm_apply k
    cases hcol : cols.symm k with
    | inl l =>
      have heq : cols (.inl l) = k := by rwa [hcol] at he
      rw [← heq, edge_augment_inl, H.activeEdge a ha l]
      have hne : l ≠ j := by intro h; subst l; exact hk (by rw [heq])
      linarith [hlocal l hne]
    | inr l =>
      have heq : cols (.inr l) = k := by rwa [hcol] at he
      rw [← heq, edge_augment_inl, H.frozenEdge a ha l]
      linarith [(hB l).1]
  | inr k =>
    have he : cols (cols.symm k) = k := cols.apply_symm_apply k
    cases hcol : cols.symm k with
    | inl l =>
      have heq : cols (.inl l) = k := by rwa [hcol] at he
      rw [← heq, edge_augment_inr, H.activeEdge a ha l]
      linarith [haneg l]
    | inr l =>
      have heq : cols (.inr l) = k := by rwa [hcol] at he
      rw [← heq, edge_augment_inr, H.frozenEdge a ha l]
      linarith [(hB l).2]

/-- Once an active gadget has been chosen at a boundary, its entire word is forced.
The first choice is allowed to tie with the frozen gadget's first column. -/
theorem Packed.follow_word (H : Packed M A B b pack cols) (hA : SignMatrix A)
    (hB : Boundary B b) {states : ℕ → I → ℝ} {select : ℕ → J ⊕ J}
    (tr : Trajectory (augment M) states select) {a : Fin n → ℝ} {word : List (Fin 4)}
    {first : Bool} (hc : CertifiedWord A first a word) (ha : Distribution a) {t : ℕ}
    (ht : states t = pack a)
    (hfirst : ∀ j, word.head? = some j → first = true →
      select t = .inl (cols (.inl j))) :
    states (t + word.length) = pack (updateWord A word a) := by
  induction hc generalizing t with
  | nil first a => simpa [updateWord] using ht
  | @cons first a w j hreg hlocal hlate haneg hfneg hrest ih =>
    have hsel : select t = .inl (cols (.inl j)) := by
      cases first
      · apply maximizing_eq_of_strict (tr.maximizing t)
        rw [ht]
        exact H.strictly_maximizing_late ha hB hlocal (hlate rfl) haneg hfneg
      · exact hfirst j rfl rfl
    have hs : states (t + 1) = pack (update A a j) := by
      rw [tr.step t, hsel, ht, update_augment_inl, H.activeUpdate a ha j]
    have hend : states ((t + 1) + w.length) = pack (updateWord A w (update A a j)) :=
      ih (update_distribution hA hreg ha) hs (by simp)
    simpa only [List.length_cons, updateWord, List.foldl_cons, Nat.add_assoc,
      Nat.add_comm 1 w.length] using hend

theorem Packed.follow_word_original (H : Packed M A B b pack cols) (hA : SignMatrix A)
    (hB : Boundary B b) {states : ℕ → I → ℝ} {select : ℕ → J}
    (tr : Trajectory M states select) {a : Fin n → ℝ} {word : List (Fin 4)}
    {first : Bool} (hc : CertifiedWord A first a word) (ha : Distribution a) {t : ℕ}
    (ht : states t = pack a)
    (hfirst : ∀ j, word.head? = some j → first = true → select t = cols (.inl j)) :
    states (t + word.length) = pack (updateWord A word a) := by
  induction hc generalizing t with
  | nil first a => simpa [updateWord] using ht
  | @cons first a w j hreg hlocal hlate haneg hfneg hrest ih =>
    have hsel : select t = cols (.inl j) := by
      cases first
      · apply maximizing_eq_of_strict (tr.maximizing t)
        intro k hk
        rw [ht]
        simpa only [edge_augment_inl] using H.strictly_maximizing_late ha hB hlocal
          (hlate rfl) haneg hfneg (.inl k) (fun e => hk (Sum.inl.inj e))
      · exact hfirst j rfl rfl
    have hs : states (t + 1) = pack (update A a j) := by
      rw [tr.step t, hsel, ht, H.activeUpdate a ha j]
    have hend : states ((t + 1) + w.length) = pack (updateWord A w (update A a j)) :=
      ih (update_distribution hA hreg ha) hs (by simp)
    simpa only [List.length_cons, updateWord, List.foldl_cons, Nat.add_assoc,
      Nat.add_comm 1 w.length] using hend

end ProductInterface

/-- The two local certificates apply to the original and negative columns at either
phase. At the burst boundary, only the first column of each gadget can maximize. -/
theorem first_choice {a : Fin 4 → ℝ} {b : Fin 5 → ℝ} (ha : Distribution a) (hb : Distribution b)
    (hBa : Boundary LA a) (hBb : Boundary LB b)
    {p q : Bool} (hCa : CertifiedWord LA true a (phaseWord p))
    (hCb : CertifiedWord LB true b (phaseWord q)) {j : CompactColumn ⊕ CompactColumn}
    (hj : Maximizing (augment M0) (product a b) j) :
    (j = .inl (.inl 0) ∧ edge LB b 0 ≤ edge LA a 0) ∨
      (j = .inl (.inr 0) ∧ edge LA a 0 ≤ edge LB b 0) := by
  obtain ⟨wa, hwa⟩ := phaseWord_first p
  obtain ⟨wb, hwb⟩ := phaseWord_first q
  rw [hwa] at hCa
  rw [hwb] at hCb
  cases hCa with
  | cons ja hra la _ na nfa _ =>
    cases hCb with
    | cons jb hrb lb _ nb nfb _ =>
      have ea (l : Fin 4) : edge M0 (product a b) (.inl l) = edge LA a l := by
        rw [M0, edge_block_inl, marginalA_product _ hb]
      have eb (l : Fin 4) : edge M0 (product a b) (.inr l) = edge LB b l := by
        rw [M0, edge_block_inr, marginalB_product _ ha]
      cases j with
      | inl j =>
        cases j with
        | inl j =>
          have hja : j = 0 := by
            by_contra h
            have hh := hj (.inl (.inl 0))
            rw [edge_augment_inl, edge_augment_inl, ea, ea] at hh
            linarith [la j h]
          subst j
          left
          have hh := hj (.inl (.inr 0))
          rw [edge_augment_inl, edge_augment_inl, ea, eb] at hh
          exact ⟨rfl, hh⟩
        | inr j =>
          have hjb : j = 0 := by
            by_contra h
            have hh := hj (.inl (.inr 0))
            rw [edge_augment_inl, edge_augment_inl, eb, eb] at hh
            linarith [lb j h]
          subst j
          right
          have hh := hj (.inl (.inl 0))
          rw [edge_augment_inl, edge_augment_inl, ea, eb] at hh
          exact ⟨rfl, hh⟩
      | inr j =>
        exfalso
        cases j with
        | inl j =>
          have hh := hj (.inl (.inl 0))
          rw [edge_augment_inl, edge_augment_inr, ea, ea] at hh
          linarith [na j]
        | inr j =>
          have hh := hj (.inl (.inr 0))
          rw [edge_augment_inl, edge_augment_inr, eb, eb] at hh
          linarith [nb j]

theorem packedA (b : Fin 5 → ℝ) (hb : Distribution b) :
    Packed M0 LA LB b (fun a => product a b) (Equiv.refl CompactColumn) := by
  constructor
  · intro a _ j
    simp only [M0, Equiv.refl_apply, edge_block_inl, marginalA_product _ hb]
  · intro a ha j
    simp only [M0, Equiv.refl_apply, edge_block_inr, marginalB_product _ ha]
  · intro a _ j
    exact update_block_inl LA LB a hb j

private theorem swapColumn_inl (j : Fin 4) :
    Equiv.sumComm (Fin 4) (Fin 4) (.inl j) = .inr j := rfl

private theorem swapColumn_inr (j : Fin 4) :
    Equiv.sumComm (Fin 4) (Fin 4) (.inr j) = .inl j := rfl

theorem packedB (a : Fin 4 → ℝ) (ha : Distribution a) :
    Packed M0 LB LA a (product a) (Equiv.sumComm (Fin 4) (Fin 4)) := by
  constructor
  · intro b _ j
    simp only [M0, swapColumn_inl, edge_block_inr, marginalB_product _ ha]
  · intro b hb j
    simp only [M0, swapColumn_inr, edge_block_inl, marginalA_product _ hb]
  · intro b _ j
    exact update_block_inr LA LB b ha j

private theorem first_negated_strict {n : ℕ} {A : Fin n → Fin 4 → ℝ} {a : Fin n → ℝ}
    {p : Bool} (hC : CertifiedWord A true a (phaseWord p)) (k : Fin 4) :
    -edge A a k < edge A a 0 := by
  obtain ⟨w, hw⟩ := phaseWord_first p
  rw [hw] at hC
  cases hC with
  | cons j _ _ _ hneg _ _ => linarith [hneg k]

theorem first_choice_original {a : Fin 4 → ℝ} {b : Fin 5 → ℝ}
    (ha : Distribution a) (hb : Distribution b) (hBa : Boundary LA a) (hBb : Boundary LB b)
    {p q : Bool} (hCa : CertifiedWord LA true a (phaseWord p))
    (hCb : CertifiedWord LB true b (phaseWord q)) {j : CompactColumn}
    (hj : Maximizing M0 (product a b) j) :
    (j = .inl 0 ∧ edge LB b 0 ≤ edge LA a 0) ∨
      (j = .inr 0 ∧ edge LA a 0 ≤ edge LB b 0) := by
  have hmax : Maximizing (augment M0) (product a b) (.inl j) := by
    intro k
    cases k with
    | inl k => exact hj k
    | inr k =>
      rw [edge_augment_inl, edge_augment_inr]
      cases k with
      | inl k =>
        have h := hj (.inl 0)
        rw [M0, edge_block_inl, marginalA_product _ hb] at h ⊢
        exact (first_negated_strict hCa k).le.trans h
      | inr k =>
        have h := hj (.inr 0)
        rw [M0, edge_block_inr, marginalB_product _ ha] at h ⊢
        exact (first_negated_strict hCb k).le.trans h
  rcases first_choice ha hb hBa hBb hCa hCb hmax with ⟨e, d⟩ | ⟨e, d⟩
  · exact .inl ⟨Sum.inl.inj e, d⟩
  · exact .inr ⟨Sum.inl.inj e, d⟩

private theorem distribution_perm {n : ℕ} {a : Fin n → ℝ} (ha : Distribution a) (r : Fin n ≃ Fin n) :
    Distribution (a ∘ r) :=
  ⟨fun i => ha.1 (r i), (r.sum_comp a).trans ha.2⟩

theorem distribution_physicalA {a : Fin 4 → ℝ} (ha : Distribution a) (phase : Bool) :
    Distribution (physicalA phase a) := by
  cases phase
  · exact ha
  · exact distribution_perm ha reflectA

theorem distribution_physicalB {b : Fin 5 → ℝ} (hb : Distribution b) (phase : Bool) :
    Distribution (physicalB phase b) := by
  cases phase
  · exact hb
  · exact distribution_perm hb reflectB

theorem phaseWord_head_eq {phase : Bool} {k : Fin 4}
    (h : (phaseWord phase).head? = some k) : k = 0 := by
  obtain ⟨w, hw⟩ := phaseWord_first phase
  rw [hw] at h
  exact (Option.some.inj h).symm

/-- At each certified boundary, one of the two physical gadgets takes its
five prescribed updates while the other stays frozen. Either initial tie is allowed. -/
theorem burst_augmented {pa da pb db eb : ℝ} {phaseA phaseB : Bool}
    (hpa : pBox.Contains pa) (hda : dBoxA.Contains da)
    (hpb : pBox.Contains pb) (hdb : dBoxB.Contains db) (heb : eBox.Contains eb)
    (ha : Distribution (simplexA pa da)) (hb : Distribution (simplexB pb db eb))
    {states : ℕ → CompactRow → ℝ} {select : ℕ → CompactColumn ⊕ CompactColumn}
    (tr : Trajectory (augment M0) states select) {t : ℕ}
    (ht : states t = product (physicalA phaseA (simplexA pa da)) (physicalB phaseB (simplexB pb db eb))) :
    let a := physicalA phaseA (simplexA pa da)
    let b := physicalB phaseB (simplexB pb db eb)
    (select t = .inl (.inl 0) ∧ pb ≤ pa ∧
      states (t + 5) = product (updateWord LA (phaseWord phaseA) a) b) ∨
    (select t = .inl (.inr 0) ∧ pa ≤ pb ∧
      states (t + 5) = product a (updateWord LB (phaseWord phaseB) b)) := by
  let a := physicalA phaseA (simplexA pa da)
  let b := physicalB phaseB (simplexB pb db eb)
  have ha' : Distribution a := distribution_physicalA ha phaseA
  have hb' : Distribution b := distribution_physicalB hb phaseB
  have hA : Boundary LA a ∧ CertifiedWord LA true a (phaseWord phaseA) :=
    localA_physical hpa hda ha phaseA
  have hB : Boundary LB b ∧ CertifiedWord LB true b (phaseWord phaseB) :=
    localB_physical hpb hdb heb hb phaseB
  have hmax : Maximizing (augment M0) (product a b) (select t) := ht ▸ tr.maximizing t
  rcases first_choice ha' hb' hA.1 hB.1 hA.2 hB.2 hmax with ⟨hsel, hle⟩ | ⟨hsel, hle⟩
  · have hcmp : pb ≤ pa := by
      change edge LB (physicalB phaseB (simplexB pb db eb)) 0 ≤
        edge LA (physicalA phaseA (simplexA pa da)) 0 at hle
      rw [edge_LA_first, edge_LB_first] at hle
      linarith
    have hend := (packedA b hb').follow_word signMatrix_LA hB.1 tr hA.2 ha' ht
      (fun k hk _ => by simpa only [phaseWord_head_eq hk, Equiv.refl_apply] using hsel)
    exact .inl ⟨hsel, hcmp, by simpa only [phaseWord_length] using hend⟩
  · have hcmp : pa ≤ pb := by
      change edge LA (physicalA phaseA (simplexA pa da)) 0 ≤
        edge LB (physicalB phaseB (simplexB pb db eb)) 0 at hle
      rw [edge_LA_first, edge_LB_first] at hle
      linarith
    have hend := (packedB a ha').follow_word signMatrix_LB hA.1 tr hB.2 hb' ht
      (fun k hk _ => by simpa only [phaseWord_head_eq hk, swapColumn_inl] using hsel)
    exact .inr ⟨hsel, hcmp, by simpa only [phaseWord_length] using hend⟩

theorem burst_original {pa da pb db eb : ℝ} {phaseA phaseB : Bool}
    (hpa : pBox.Contains pa) (hda : dBoxA.Contains da)
    (hpb : pBox.Contains pb) (hdb : dBoxB.Contains db) (heb : eBox.Contains eb)
    (ha : Distribution (simplexA pa da)) (hb : Distribution (simplexB pb db eb))
    {states : ℕ → CompactRow → ℝ} {select : ℕ → CompactColumn}
    (tr : Trajectory M0 states select) {t : ℕ}
    (ht : states t = product (physicalA phaseA (simplexA pa da)) (physicalB phaseB (simplexB pb db eb))) :
    let a := physicalA phaseA (simplexA pa da)
    let b := physicalB phaseB (simplexB pb db eb)
    (select t = .inl 0 ∧ pb ≤ pa ∧
      states (t + 5) = product (updateWord LA (phaseWord phaseA) a) b) ∨
    (select t = .inr 0 ∧ pa ≤ pb ∧
      states (t + 5) = product a (updateWord LB (phaseWord phaseB) b)) := by
  let a := physicalA phaseA (simplexA pa da)
  let b := physicalB phaseB (simplexB pb db eb)
  have ha' : Distribution a := distribution_physicalA ha phaseA
  have hb' : Distribution b := distribution_physicalB hb phaseB
  have hA : Boundary LA a ∧ CertifiedWord LA true a (phaseWord phaseA) :=
    localA_physical hpa hda ha phaseA
  have hB : Boundary LB b ∧ CertifiedWord LB true b (phaseWord phaseB) :=
    localB_physical hpb hdb heb hb phaseB
  have hmax : Maximizing M0 (product a b) (select t) := ht ▸ tr.maximizing t
  rcases first_choice_original ha' hb' hA.1 hB.1 hA.2 hB.2 hmax with ⟨hsel, hle⟩ | ⟨hsel, hle⟩
  · have hcmp : pb ≤ pa := by
      change edge LB (physicalB phaseB (simplexB pb db eb)) 0 ≤
        edge LA (physicalA phaseA (simplexA pa da)) 0 at hle
      rw [edge_LA_first, edge_LB_first] at hle
      linarith
    have hend := (packedA b hb').follow_word_original signMatrix_LA hB.1 tr hA.2 ha' ht
      (fun k hk _ => by simpa only [phaseWord_head_eq hk, Equiv.refl_apply] using hsel)
    exact .inl ⟨hsel, hcmp, by simpa only [phaseWord_length] using hend⟩
  · have hcmp : pa ≤ pb := by
      change edge LA (physicalA phaseA (simplexA pa da)) 0 ≤
        edge LB (physicalB phaseB (simplexB pb db eb)) 0 at hle
      rw [edge_LA_first, edge_LB_first] at hle
      linarith
    have hend := (packedB a ha').follow_word_original signMatrix_LB hA.1 tr hB.2 hb' ht
      (fun k hk _ => by simpa only [phaseWord_head_eq hk, swapColumn_inl] using hsel)
    exact .inr ⟨hsel, hcmp, by simpa only [phaseWord_length] using hend⟩

end AdaBoost.Locking
