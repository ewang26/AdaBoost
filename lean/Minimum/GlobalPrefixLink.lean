import Minimum.GlobalCoverage
import Minimum.GlobalGadget

/-!
# Local obligations left by the checked prefixes

The per-record obligation covers one finite return, uniformly on its region,
and any extended prefix following the checked endpoint. Coverage of the
required antichains is proved independently in GlobalCoverage.
-/
namespace AdaBoost.GlobalPrefix

open GlobalConvergence GlobalConvergence.Priority
open Metric

noncomputable section

variable {e : Entry}

abbrev game (e : Entry) := matrix e.rows e.columns
abbrev state (e : Entry) := Rows e.rows → ℝ

/-- The remaining conditions for a decoded record. An extended prefix is
allowed before the return chart applies. The endpoint has a fixed claimed
enclosure that is independently verified in GlobalPrefix. -/
structure Tail (e : Entry) [Nonempty (Cols e.columns)] where
  extraPrefix : ℕ
  period : ℕ
  positive : 0 < period
  word : ℕ → Cols e.columns
  core : Set (Rows e.rows)
  region : Set (state e)
  entry : ∀ w, Contains e.target w → Distribution w → Positive w →
      (advance (game e) Fin.val)^[extraPrefix] w ∈ region
  dim : ℕ
  retained : state e → (Fin dim → ℝ)
  extra : state e → ℝ
  readout : (Fin dim → ℝ) → state e
  ideal : (Fin dim → ℝ) → Fin dim → ℝ
  center : Fin dim → ℝ
  radius : ℝ
  slope : ℝ
  drift : ℝ
  forcing : ℝ
  bound : ℝ
  rate : ℝ
  cost : ℝ
  estimates : ReturnBounds ideal center radius slope drift forcing bound rate
  continuity : ContinuousOn readout (closedBall center radius)
  support : ∀ p ∈ closedBall center radius, ideal p = p → ∀ i ∉ core, readout p i = 0
  regular : ∀ p ∈ closedBall center radius, ideal p = p →
    ∀ n < period, Regular (game e) (wordState (game e) word (readout p) n) (word n)
  domain : ∀ v ∈ region,
    retained v ∈ closedBall center radius ∧ 0 ≤ extra v ∧ extra v ≤ bound ∧
    dist (readout (retained v)) v ≤ cost * extra v
  columns : ∀ v ∈ region, ∀ n < period, ∀ i ∈ core,
    game e i (pick (game e) Fin.val ((advance (game e) Fin.val)^[n] v)) = game e i (word n)
  oneReturn : ∀ v ∈ region, let u := (advance (game e) Fin.val)^[period] v
    u ∈ region ∧ dist (retained u) (ideal (retained v)) ≤ forcing * extra v ∧
    extra u ≤ rate * extra v

theorem cycles_of_tail (he : Landed e) (ht : ∀ [Nonempty (Cols e.columns)], Nonempty (Tail e)) :
    GlobalReduction.Cycles (game e) := by
  obtain ⟨hX,hn,hm,hb⟩ := he
  let _ : Nonempty (Cols e.columns) := ⟨⟨0,hX⟩⟩
  let _ : Nonempty (Rows e.rows) := ⟨⟨0,hn⟩⟩
  have hs := signs e.rows e.columns
  have tr := trajectory hs hm Fin.val
  have pos (k : ℕ) : Positive (orbit (game e) Fin.val k) := by
    induction k with
    | zero => exact uniform_positive
    | succ n ih => rw [tr.step]; exact update_positive hs (tr.regular n) ih
  obtain ⟨H⟩ := ht
  have entry : orbit (game e) Fin.val (e.word.length + H.extraPrefix) ∈ H.region := by
    rw [shift]
    exact H.entry _ hb (tr.distribution _) (pos _)
  let L : LocalReturn (game e) :=
    ⟨hs,hm,Fin.val,Fin.val_injective,_,_,H.positive,H.word,H.core,H.region,entry,
      _,H.retained,H.extra,H.readout,H.ideal,H.center,_,_,_,_,_,_,_,H.estimates,
      H.continuity,H.support,H.regular,H.domain,H.columns,H.oneReturn⟩
  exact L.cycles


open GlobalCoverage

variable {n : ℕ}

/-- Merging duplicate columns keeps the first priority in each fiber. -/
theorem merge {I J K : Type*} [Fintype I] [Fintype J] {M : I → J → ℝ} {N : I → K → ℝ}
    (f : J → K) (hf : Function.Surjective f) (he : ∀ i j, N i (f j) = M i j)
    (hc : GlobalReduction.Cycles M) : GlobalReduction.Cycles N := by
  classical
  obtain ⟨w,j,p,hp,hw,tr,hfirst,hcy⟩ := hc
  have hx (k : K) : ∃ l, f l = k ∧ ∀ q, f q = k → p l ≤ p q := by
    let S := Finset.univ.filter (fun q => f q = k)
    obtain ⟨l,hl⟩ := hf k
    have hu : S.Nonempty := ⟨l,by simp [S,hl]⟩
    obtain ⟨q,hq,hq'⟩ := Finset.exists_min_image S p hu
    exact ⟨q,(Finset.mem_filter.mp hq).2,fun r hr => hq' r (by simp [S,hr])⟩
  choose g hg using hx
  have hin : Function.Injective g := by
    intro a b hab
    simpa only [(hg a).1,(hg b).1] using congrArg f hab
  have hedge (v) (k) : edge N v (f k) = edge M v k := by simp only [edge, he]
  refine ⟨w,f ∘ j,p ∘ g,hp.comp hin,hw,⟨tr.distribution,?_,?_,?_⟩,?_,hcy⟩
  · intro t k
    obtain ⟨q,rfl⟩ := hf k
    simpa only [Function.comp_apply,hedge] using tr.maximizing t q
  · intro t
    simpa only [Regular,Function.comp_apply,hedge] using tr.regular t
  · intro t
    rw [tr.step t]
    funext i
    simp only [update,Function.comp_apply,hedge,he]
  · intro t k hk
    refine le_trans ((hg (f (j t))).2 (j t) rfl) (hfirst t (g k) ?_)
    intro l
    rw [← hedge, ← hedge, (hg k).1]
    exact hk _

theorem family_cycles (e : Entry) (hc : GlobalReduction.Cycles (game e)) :
    GlobalReduction.Cycles (GlobalReduction.matrix (familyOf e.rows e)) := by
  have key (i : Cols e.columns) : e.columns[i.val] ∈ e.columns.toList := by
    rw [List.mem_iff_getElem]
    exact ⟨i.val,by simp [i.isLt],by simp⟩
  let f : Cols e.columns → ↥(familyOf e.rows e) := fun j =>
    ⟨mask e.rows e.columns[j.val], by
      simp only [familyOf,List.mem_toFinset,List.mem_map]
      exact ⟨_,key j,rfl⟩⟩
  refine merge f ?_ ?_ hc
  · intro k
    have hk := k.property
    simp only [familyOf,List.mem_toFinset,List.mem_map] at hk
    obtain ⟨c,hc',r⟩ := hk
    obtain ⟨l,hl,hv⟩ := List.mem_iff_getElem.mp hc'
    have hL : l < e.columns.size := by simpa using hl
    refine ⟨⟨l,hL⟩,Subtype.ext ?_⟩
    change mask e.rows e.columns[l] = k.val
    have hv' : e.columns[l] = c := by simpa using hv
    rw [hv',r]
  · intro i j
    simp [GlobalReduction.matrix,f,mask,game,matrix]

def Cover (n : ℕ) : Prop :=
  GlobalReduction.OnCandidates (fun F : Family n =>
    ∃ G ∈ W n, GlobalReduction.Represents F G)

def Tails (n : ℕ) : Prop :=
  ∀ e ∈ entries n, ∀ [Nonempty (Cols e.columns)], Nonempty (Tail e)

theorem row_reduction (cover : Cover n) (tails : Tails n) :
    GlobalReduction.ReducedCases (Fin n) := by
  refine GlobalReduction.ofRepresentatives (W n) cover ?_
  intro G hG
  obtain ⟨e,he,rfl⟩ := mem_W.mp hG
  obtain ⟨hn,hland⟩ := entries_land he
  subst n
  exact family_cycles e (cycles_of_tail hland (tails e he))

theorem through_six {I J : Type*} [Fintype I] [Nonempty I] [Fintype J] [Nonempty J]
    (t5 : Tails 5) (t6 : Tails 6)
    (hI : Fintype.card I ≤ 6) {M : I → J → ℝ} (hs : SignMatrix M)
    (hn : ∀ j, ∃ i, M i j = -1) (hm : 0 < weakLearningMargin M) :
    GlobalReduction.Cycles M :=
  GlobalReduction.throughSix_of_five_and_six
    (row_reduction coverFive t5) (row_reduction coverSix t6) hI hs hn hm

/-- Pairwise contraction can instead establish cycling for each decoded
record directly, without constructing an ideal map. -/
theorem row_cycles (cover : Cover n)
    (cycles : ∀ e ∈ entries n, GlobalReduction.Cycles (game e)) :
    GlobalReduction.ReducedCases (Fin n) := by
  refine GlobalReduction.ofRepresentatives (W n) cover ?_
  intro G hG
  obtain ⟨e,he,rfl⟩ := mem_W.mp hG
  obtain ⟨hn,_⟩ := entries_land he
  subst n
  exact family_cycles e (cycles e he)

theorem through_six_of_cycles {I J : Type*} [Fintype I] [Nonempty I] [Fintype J] [Nonempty J]
    (t5 : ∀ e ∈ entries 5, GlobalReduction.Cycles (game e))
    (t6 : ∀ e ∈ entries 6, GlobalReduction.Cycles (game e))
    (hI : Fintype.card I ≤ 6) {M : I → J → ℝ} (hs : SignMatrix M)
    (hn : ∀ j, ∃ i, M i j = -1) (hm : 0 < weakLearningMargin M) :
    GlobalReduction.Cycles M :=
  GlobalReduction.throughSix_of_five_and_six
    (row_cycles coverFive t5) (row_cycles coverSix t6) hI hs hn hm

end

end AdaBoost.GlobalPrefix
