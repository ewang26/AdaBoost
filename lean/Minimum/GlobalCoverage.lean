import Minimum.GlobalCoverageVerify

namespace AdaBoost.GlobalCoverage
open GlobalReduction
variable {n : ℕ} [NeZero n] {L : Array (Node n)} {F : Family n}

def Listed (L : Array (Node n)) (F : Family n) : Prop :=
  ∃ a ∈ L.toList, ∃ e : Equiv.Perm (Fin n), rename e a.family = F

theorem verifyChild_sound {s : Mask n} {k : ℕ}
    (ok : verifyChild L F s k = true) : Listed L (insert s F) := by
  unfold verifyChild at ok
  split at ok
  · rename_i h
    exact ⟨_,Array.mem_def.mp (Array.getElem_mem h), _, of_decide_eq_true ok⟩
  · contradiction

theorem verifyAll_sound {ss : List (Mask n)} {ks : List ℕ}
    (ok : verifyAll L F ss ks = true) : ∀ s ∈ ss, Listed L (insert s F) := by
  induction ss generalizing ks with
  | nil => simp
  | cons s ss ih =>
    cases ks with
    | nil => simp [verifyAll] at ok
    | cons k ks =>
      obtain ⟨ha,hb⟩ := Bool.and_eq_true _ _ |>.mp (show
        verifyChild L F s k && verifyAll L F ss ks = true from ok)
      intro t ht
      rcases List.mem_cons.mp ht with rfl | h
      · exact verifyChild_sound ha
      · exact ih hb t h

omit [NeZero n] in
theorem legal_congr (e : Equiv.Perm (Fin n)) {s : Mask n} (hs : Legal (rename e F) s) :
    Legal F (e.symm.finsetCongr s) := by
  refine ⟨?_,?_,?_⟩
  · exact fun h => hs.1 (Finset.map_eq_empty.mp h)
  · intro h
    apply hs.2.1
    exact e.symm.finsetCongr.injective (h.trans (Finset.map_univ_equiv e.symm).symm)
  · intro t ht
    have he := hs.2.2 (e.finsetCongr t) (Finset.mem_map_of_mem e.finsetCongr.toEmbedding ht)
    constructor
    · intro h
      apply he.1
      have h' := (Finset.map_subset_map (f := e.toEmbedding)).mpr h
      change e.finsetCongr t ⊆ e.finsetCongr (e.symm.finsetCongr s) at h'
      rwa [← Equiv.finsetCongr_symm, Equiv.apply_symm_apply] at h'
    · intro h
      apply he.2
      have h' := (Finset.map_subset_map (f := e.toEmbedding)).mpr h
      change e.finsetCongr (e.symm.finsetCongr s) ⊆ e.finsetCongr t at h'
      rwa [← Equiv.finsetCongr_symm, Equiv.apply_symm_apply] at h'

theorem complete {replay : Array (Family n)}
    (hm : ∀ s : Mask n, s ∈ allMasks n) (ok : verify L replay = true)
    (ha : IsAntichain (· ⊆ ·) (F : Set (Mask n)))
    (hp : ∀ s ∈ F, s.Nonempty ∧ s ≠ Finset.univ) : Listed L F := by
  unfold verify at ok
  obtain ⟨h₀,hall⟩ := Bool.and_eq_true _ _ |>.mp ok
  induction F using Finset.induction_on with
  | empty =>
    obtain ⟨a,ha,he⟩ := List.any_eq_true.mp h₀
    refine ⟨a,ha,Equiv.refl _,?_⟩
    simp [rename, of_decide_eq_true he]
  | @insert s F hs ih =>
    have sub : (F : Set (Mask n)) ⊆ (insert s F : Family n) :=
      fun _ h => Finset.mem_insert_of_mem h
    have hleg : Legal F s := by
      have hmem : s ∈ insert s F := Finset.mem_insert_self _ _
      have hps := hp s hmem
      refine ⟨hps.1.ne_empty,hps.2,?_⟩
      intro t ht
      have hne : s ≠ t := fun h => hs (h.symm ▸ ht)
      exact ⟨ha (sub ht) hmem hne.symm,ha hmem (sub ht) hne⟩
    obtain ⟨a,haL,e,he⟩ := ih (fun _ hx _ hy => ha (sub hx) (sub hy)) (fun t ht => hp t (sub ht))
    have hleg' := legal_congr e (he.symm ▸ hleg : Legal (rename e a.family) s)
    have hmem : e.symm.finsetCongr s ∈ additions a.family :=
      List.mem_filter.mpr ⟨hm _, decide_eq_true hleg'⟩
    obtain ⟨hcheck,_⟩ := Bool.and_eq_true _ _ |>.mp (List.all_eq_true.mp hall a haL)
    obtain ⟨b,hb,d,hd⟩ := verifyAll_sound hcheck _ hmem
    refine ⟨b,hb,d.trans e,?_⟩
    rw [← rename_trans,hd,← he]
    simp only [rename, Finset.map_insert, Equiv.coe_toEmbedding, ← Equiv.finsetCongr_symm,
      Equiv.apply_symm_apply]

omit [NeZero n] in
theorem classify_sound {a : Node n} {replay : Array (Family n)}
    (ok : classify replay a = true) (hp : Passes a.family) : a.family ∈ replay.toList := by
  unfold classify at ok
  split at ok
  · rename_i h
    rw [of_decide_eq_true ok]
    exact Array.mem_def.mp (Array.getElem_mem h)
  · obtain ⟨hpos,hle,hall⟩ := of_decide_eq_true ok
    obtain ⟨s,hs,hlt⟩ := hp _ hpos hle
    exact (not_lt_of_ge (hall s hs) hlt).elim

theorem cover {data : String} (hm : ∀ s : Mask n, s ∈ allMasks n)
    (ok : verified n data = true) :
    OnCandidates (fun F : Family n => ∃ G ∈ W n, Represents F G) := by
  intro F _ ha hs _ _ hp
  unfold verified at ok
  obtain ⟨a,haL,e,he⟩ := complete hm ok ha hs
  rw [← he] at hp ⊢
  obtain ⟨_,hall⟩ := Bool.and_eq_true _ _ |>.mp ok
  obtain ⟨_,hcheck⟩ := Bool.and_eq_true _ _ |>.mp (List.all_eq_true.mp hall a haL)
  refine ⟨a.family, ?_, represents_rename e a.family⟩
  have hm := classify_sound hcheck (passes_rename e hp)
  simpa only [W, List.mem_toFinset, List.toList_toArray] using hm

set_option maxRecDepth 500000 in
theorem verifiedFive : verified 5 five = true := by native_decide

set_option maxRecDepth 500000 in
theorem verifiedSix : verified 6 six = true := by native_decide

theorem coverFive : OnCandidates (fun F : Family 5 => ∃ G ∈ W 5, Represents F G) :=
  cover (by native_decide) verifiedFive

theorem coverSix : OnCandidates (fun F : Family 6 => ∃ G ∈ W 6, Represents F G) :=
  cover (by native_decide) verifiedSix


end AdaBoost.GlobalCoverage
