import Minimum.GlobalCoverageBase

/-!
# Coverage of all five- and six-row antichains

The certificate lists families of error sets, including the empty family.
Whenever a new set is incomparable with all sets in a family, adding it gives
another family on the list up to a row permutation. Induction on the number
of columns therefore proves coverage. No orbit counts or canonical forms are
assumed. A second check matches each family to a replay record or exhibits
an integer distribution ruling out positive margin.
-/

namespace AdaBoost.GlobalCoverage
open GlobalReduction

variable {n : ℕ}
def rename (e : Equiv.Perm (Fin n)) (F : Family n) : Family n :=
  F.map e.finsetCongr.toEmbedding

theorem rename_trans (e d : Equiv.Perm (Fin n)) (F : Family n) :
    rename d (rename e F) = rename (e.trans d) F := by
  ext s
  simp only [rename, Finset.mem_map, Equiv.coe_toEmbedding, Equiv.finsetCongr_apply]
  simp [Finset.map_map]

theorem represents_rename (e : Equiv.Perm (Fin n)) (G : Family n) :
    Represents (rename e G) G := by
  have h (s : Mask n) : s ∈ G ↔ e.finsetCongr s ∈ rename e G := by
    simp only [rename, Finset.mem_map_equiv, Equiv.symm_apply_apply]
  refine ⟨e.symm, Equiv.subtypeEquiv e.finsetCongr h, ?_⟩
  intro i s
  change i ∈ s.val.map e.toEmbedding ↔ e.symm i ∈ s.val
  rw [Finset.mem_map_equiv]

theorem passes_rename (e : Equiv.Perm (Fin n)) {G : Family n}
    (hp : Passes (rename e G)) : Passes G := by
  intro v hpos hle
  have hv := Equiv.sum_comp e.symm v
  obtain ⟨s,hs,hlt⟩ := hp (fun i => v (e.symm i)) (by rwa [hv]) (by rwa [hv])
  obtain ⟨t,ht,rfl⟩ := Finset.mem_map.mp hs
  refine ⟨t,ht,?_⟩
  simpa only [Equiv.coe_toEmbedding, Equiv.finsetCongr_apply, Finset.sum_map,
    Equiv.symm_apply_apply, hv] using hlt

/-- A certificate line for one family. -/
structure Node (n : ℕ) where
  family : Family n
  evidence : ℕ
  children : List ℕ

def readNode (n : ℕ) (line : String) : Node n :=
  match line.splitOn " " with
  | sets :: key :: targets =>
    let masks := (sets.splitOn ",").filterMap String.toNat?
    ⟨(masks.map (mask n)).toFinset, key.toNat?.getD 0, targets.filterMap String.toNat?⟩
  | _ => ⟨∅,0,[]⟩

def allMasks (n : ℕ) : List (Mask n) :=
  (List.range (2^n)).map (mask n)

def Legal (F : Family n) (s : Mask n) : Prop :=
  s ≠ ∅ ∧ s ≠ Finset.univ ∧ ∀ t ∈ F, ¬ t ⊆ s ∧ ¬ s ⊆ t

instance (F : Family n) (s : Mask n) : Decidable (Legal F s) := by
  unfold Legal
  infer_instance

def additions (F : Family n) : List (Mask n) :=
  (allMasks n).filter (fun s => decide (Legal F s))

/-- Each three-bit field encodes a swap distance. The code always decodes
to a permutation, even for a malformed certificate. -/
def perm (n : ℕ) [NeZero n] (code : ℕ) : Equiv.Perm (Fin n) :=
  (List.finRange n).foldl (fun e i =>
    let j := Fin.ofNat n (i.val + code / 8 ^ i.val % 8)
    e.trans (Equiv.swap i j)) (Equiv.refl _)

variable [NeZero n]

def verifyChild (L : Array (Node n)) (F : Family n) (s : Mask n) (k : ℕ) : Bool :=
  if h : k % 16384 < L.size then
    decide (rename (perm n (k / 16384)) L[k % 16384].family = insert s F)
  else false

def verifyAll (L : Array (Node n)) (F : Family n) : List (Mask n) → List ℕ → Bool
  | [], [] => true
  | s :: ss, k :: ks => verifyChild L F s k && verifyAll L F ss ks
  | _, _ => false

def weights (n code : ℕ) (i : Fin n) : ℕ := code / 16 ^ i.val % 16

def Excludes (F : Family n) (v : Fin n → ℕ) : Prop :=
  0 < ∑ i, v i ∧ ∑ i, v i ≤ 12 ∧ ∀ s ∈ F, ∑ i, v i ≤ 2 * ∑ i ∈ s, v i

instance (F : Family n) (v : Fin n → ℕ) : Decidable (Excludes F v) := by
  unfold Excludes
  infer_instance

def classify (replay : Array (Family n)) (a : Node n) : Bool :=
  if ha : a.evidence < replay.size then decide (a.family = replay[a.evidence])
  else decide (Excludes a.family (weights n (a.evidence - 16384)))

def verify (L : Array (Node n)) (replay : Array (Family n)) : Bool :=
  (L.toList.any (fun a => decide (a.family = ∅))) &&
    L.toList.all (fun a =>
      verifyAll L a.family (additions a.family) a.children && classify replay a)

def table (n : ℕ) (data : String) : Array (Node n) :=
  ((data.splitOn "\n").map (readNode n)).toArray

def verified (n : ℕ) [NeZero n] (data : String) : Bool :=
  verify (table n data) ((entries n).map (familyOf n)).toArray

def five := include_str "data/coverage-5.txt"
def six := include_str "data/coverage-6.txt"

end AdaBoost.GlobalCoverage
