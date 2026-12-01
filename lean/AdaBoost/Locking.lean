import AdaBoost.Structural
import AdaBoost.Prefix

/-! The real whole-burst edge inequalities, certified over outward rational boxes. -/

open scoped BigOperators

namespace AdaBoost.Locking

def boundaryCeiling : ℚ := 2743 / 10000
def negativeCeiling : ℚ := 1 / 200

def matrix {n : ℕ} (s : Signs n 4) : Fin n → Fin 4 → ℝ :=
  fun i j => if s i j then 1 else -1

theorem matrix_sign {n : ℕ} (s : Signs n 4) : SignMatrix (matrix s) := by
  intro i j
  cases h : s i j <;> simp [matrix, h]

theorem edge_eq_mass {n : ℕ} (s : Signs n 4) (a : Fin n → ℝ) (ha : Distribution a) (j : Fin 4) :
    edge (matrix s) a j = 2 * Prefix.mass (fun i => s i j) a - 1 := by
  unfold Prefix.mass edge
  rw [← ha.2, Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  cases h : s i j <;> simp [matrix, h] <;> ring

private theorem complement_mass {n : ℕ} (s : Signs n 4) (a : Fin n → ℝ)
    (ha : Distribution a) (j : Fin 4) :
    Prefix.mass (fun i => !s i j) a = 1 - Prefix.mass (fun i => s i j) a := by
  unfold Prefix.mass
  rw [← ha.2, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  cases h : s i j <;> simp [h]

private theorem next_eq_update {n : ℕ} (s : Signs n 4) {a : Fin n → ℝ}
    (ha : Distribution a) (j : Fin 4) :
    Prefix.next s a j = update (matrix s) a j := by
  funext i
  unfold Prefix.next update
  rw [edge_eq_mass s a ha]
  cases h : s i j
  · have hg : Prefix.signGroup s j i = fun k => !s k j := by
      funext k
      cases hk : s k j <;> simp [Prefix.signGroup, h, hk]
    rw [hg, complement_mass s a ha]
    simp [matrix, h]
    ring_nf
  · have hg : Prefix.signGroup s j i = fun k => s k j := by
      funext k
      cases hk : s k j <;> simp [Prefix.signGroup, h, hk]
    rw [hg]
    simp [matrix, h]

def edgeBounds {n : ℕ} (s : Signs n 4) (b : Fin n → Interval) (j : Fin 4) : Interval :=
  (Prefix.massBounds (fun i => s i j) b).twice.sub (Interval.point 1)

theorem edgeBounds_contains {n : ℕ} (s : Signs n 4) {b : Fin n → Interval} {a : Fin n → ℝ}
    (ha : Distribution a) (h : ∀ i, (b i).Contains (a i)) (j : Fin 4) :
    (edgeBounds s b j).Contains (edge (matrix s) a j) := by
  rw [edge_eq_mass s a ha]
  exact Interval.sub_contains (Interval.twice_contains (Prefix.massBounds_contains _ h))
    (by simpa using Interval.contains_point 1)

def boundaryOK {n : ℕ} (s : Signs n 4) (b : Fin n → Interval) : Prop :=
  ∀ j, (edgeBounds s b j).hi ≤ boundaryCeiling ∧ -(edgeBounds s b j).lo ≤ negativeCeiling

instance {n : ℕ} (s : Signs n 4) (b : Fin n → Interval) : Decidable (boundaryOK s b) := by
  unfold boundaryOK
  infer_instance

def Boundary {n : ℕ} (M : Fin n → Fin 4 → ℝ) (a : Fin n → ℝ) : Prop :=
  ∀ j, edge M a j ≤ (boundaryCeiling : ℝ) ∧ -edge M a j ≤ (negativeCeiling : ℝ)

theorem boundary_sound {n : ℕ} (s : Signs n 4) {b : Fin n → Interval} {a : Fin n → ℝ}
    (ha : Distribution a) (h : ∀ i, (b i).Contains (a i)) (ok : boundaryOK s b) :
    Boundary (matrix s) a := by
  intro j
  obtain ⟨hl, hu⟩ := edgeBounds_contains s ha h j
  obtain ⟨hp, hn⟩ := ok j
  exact ⟨hu.trans (by exact_mod_cast hp), (neg_le_neg hl).trans (by exact_mod_cast hn)⟩

def stepOK {n : ℕ} (first : Bool) (s : Signs n 4) (b : Fin n → Interval) (j : Fin 4) : Prop :=
  Prefix.StepOK (1 / 80) s b j ∧
  (first = false → boundaryCeiling + 3 / 40 < (edgeBounds s b j).lo) ∧
  (∀ k, -(edgeBounds s b k).lo + 1 / 4 < (edgeBounds s b j).lo) ∧
  negativeCeiling + 1 / 4 < (edgeBounds s b j).lo

instance {n : ℕ} (first : Bool) (s : Signs n 4) (b : Fin n → Interval) (j : Fin 4) :
    Decidable (stepOK first s b j) := by
  unfold stepOK
  infer_instance

/-- An interval branch calculation checks local competitors, late frozen competitors,
and active or frozen negated competitors at every step. -/
def replay {n : ℕ} (s : Signs n 4) : Bool → (Fin n → Interval) → List (Fin 4) → Bool
  | _, _, [] => true
  | first, b, j :: w =>
    if stepOK first s b j then replay s false (Prefix.nextBounds s b j) w else false

/-- The real inequalities retained from one checked branch and its successive updates. -/
inductive CertifiedWord {n : ℕ} (M : Fin n → Fin 4 → ℝ) :
    Bool → (Fin n → ℝ) → List (Fin 4) → Prop
  | nil (first : Bool) (a : Fin n → ℝ) : CertifiedWord M first a []
  | cons {first a w} (j : Fin 4) (regular : Regular M a j)
      (localGap : ∀ k, k ≠ j → edge M a k + 1 / 40 < edge M a j)
      (lateGap : first = false → (boundaryCeiling : ℝ) + 3 / 40 < edge M a j)
      (activeNegGap : ∀ k, -edge M a k + 1 / 4 < edge M a j)
      (frozenNegGap : (negativeCeiling : ℝ) + 1 / 4 < edge M a j)
      (rest : CertifiedWord M false (update M a j) w) :
    CertifiedWord M first a (j :: w)

theorem replay_sound {n : ℕ} (s : Signs n 4) {first : Bool}
    {a : Fin n → ℝ} {b : Fin n → Interval} {w : List (Fin 4)}
    (ha : Distribution a) (h : ∀ i, (b i).Contains (a i))
    (ok : replay s first b w = true) : CertifiedWord (matrix s) first a w := by
  induction w generalizing first a b with
  | nil => exact .nil first a
  | cons j w ih =>
    rw [replay] at ok
    split at ok
    next tests =>
      obtain ⟨⟨hnn, hpos, hstrict⟩, hlate, hactive, hfrozen⟩ := tests
      have hpos' (g : Bool) : 0 < Prefix.mass (fun i => s i j == g) a :=
        (by exact_mod_cast hpos g : (0 : ℝ) < _).trans_le (Prefix.massBounds_contains _ h).1
      have hreg : Regular (matrix s) a j := by
        apply abs_lt.mpr
        rw [edge_eq_mass s a ha]
        have hp := hpos' true
        have hn := hpos' false
        have heq : (fun i => s i j == false) = (fun i => !s i j) := by
          funext i
          cases hi : s i j <;> rfl
        rw [heq, complement_mass s a ha] at hn
        simp only [beq_true] at hp
        constructor <;> linarith
      have hnext (i : Fin n) :
          (Prefix.nextBounds s b j i).Contains (update (matrix s) a j i) := by
        rw [← next_eq_update s ha j]
        apply Interval.round_contains
        apply Interval.divPos_contains (h i)
          (Interval.twice_contains (Prefix.massBounds_contains _ h))
        · exact hnn _
        · exact mul_pos (by norm_num) (hpos _)
      refine .cons j hreg ?_ ?_ ?_ ?_
        (ih (update_distribution (matrix_sign s) hreg ha) hnext ok)
      · intro k hk
        have hreal : ((Prefix.massBounds (fun i => s i k) b).hi : ℝ) + 1 / 80 <
            ((Prefix.massBounds (fun i => s i j) b).lo : ℝ) := by
          have ht : (((Prefix.massBounds (fun i => s i k) b).hi + 1 / 80 : ℚ) : ℝ) <
              ((Prefix.massBounds (fun i => s i j) b).lo : ℝ) := Rat.cast_lt.mpr (hstrict k hk)
          simpa only [Rat.cast_add, Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] using ht
        have hk' := (Prefix.massBounds_contains (fun i => s i k) h).2
        have hj' := (Prefix.massBounds_contains (fun i => s i j) h).1
        rw [edge_eq_mass s a ha, edge_eq_mass s a ha]
        linarith
      · intro hf
        have hreal : (boundaryCeiling : ℝ) + 3 / 40 < ((edgeBounds s b j).lo : ℝ) := by
          have ht : ((boundaryCeiling + 3 / 40 : ℚ) : ℝ) <
              ((edgeBounds s b j).lo : ℝ) := Rat.cast_lt.mpr (hlate hf)
          simpa only [Rat.cast_add, Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] using ht
        exact hreal.trans_le (edgeBounds_contains s ha h j).1
      · intro k
        have hreal : -((edgeBounds s b k).lo : ℝ) + 1 / 4 <
            ((edgeBounds s b j).lo : ℝ) := by
          have ht : ((-(edgeBounds s b k).lo + 1 / 4 : ℚ) : ℝ) <
              ((edgeBounds s b j).lo : ℝ) := Rat.cast_lt.mpr (hactive k)
          simpa only [Rat.cast_neg, Rat.cast_add, Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] using ht
        have hk' := (edgeBounds_contains s ha h k).1
        have hj' := (edgeBounds_contains s ha h j).1
        linarith
      · have hreal : (negativeCeiling : ℝ) + 1 / 4 < ((edgeBounds s b j).lo : ℝ) := by
          have ht : ((negativeCeiling + 1 / 4 : ℚ) : ℝ) <
              ((edgeBounds s b j).lo : ℝ) := Rat.cast_lt.mpr hfrozen
          simpa only [Rat.cast_add, Rat.cast_div, Rat.cast_one, Rat.cast_ofNat] using ht
        exact hreal.trans_le (edgeBounds_contains s ha h j).1
    next => contradiction

def signsA : Signs 4 4 :=
  ![![true, true, false, false], ![false, true, true, true],
    ![true, false, false, true], ![true, false, true, false]]

def signsB : Signs 5 4 :=
  ![![true, true, false, false], ![false, true, true, true],
    ![true, false, false, true], ![true, false, true, false], ![true, false, true, true]]

theorem matrix_signsA : matrix signsA = LA := by
  funext i j
  fin_cases i <;> fin_cases j <;> norm_num [matrix, signsA, LA]

theorem matrix_signsB : matrix signsB = LB := by
  funext i j
  fin_cases i <;> fin_cases j <;> norm_num [matrix, signsB, LB]

/-- These outward boxes contain the physical chart boxes of the two sectors. -/
def pBox : Interval := ⟨637116837818846 / 10^15, 637126837818848 / 10^15⟩
def dBoxA : Interval := ⟨25799538295 / 10^11, 25800119702 / 10^11⟩
def dBoxB : Interval := ⟨25799538295 / 10^11, 25799738115 / 10^11⟩
def eBox : Interval := ⟨0, 10144989 / 10^12⟩

def boxA : Fin 4 → Interval :=
  ![pBox.sub (Interval.point (1 / 2)), (Interval.point 1).sub pBox,
    (Interval.point (1 / 2)).sub dBoxA, dBoxA]

def boxB : Fin 5 → Interval :=
  ![pBox.sub (Interval.point (1 / 2)), (Interval.point 1).sub pBox,
    ((Interval.point (1 / 2)).sub dBoxB).sub eBox, dBoxB, eBox]

theorem boxA_encloses {p d : ℝ} (hp : pBox.Contains p) (hd : dBoxA.Contains d)
    (i : Fin 4) : (boxA i).Contains (simplexA p d i) := by
  fin_cases i
  · simpa [boxA, simplexA] using
      Interval.sub_contains hp (by simpa using Interval.contains_point (1 / 2))
  · simpa [boxA, simplexA] using
      Interval.sub_contains (by simpa using Interval.contains_point 1) hp
  · simpa [boxA, simplexA] using
      Interval.sub_contains (by simpa using Interval.contains_point (1 / 2)) hd
  · simpa [boxA, simplexA] using hd

theorem boxB_encloses {p d e : ℝ} (hp : pBox.Contains p) (hd : dBoxB.Contains d)
    (he : eBox.Contains e) (i : Fin 5) : (boxB i).Contains (simplexB p d e i) := by
  fin_cases i
  · simpa [boxB, simplexB] using
      Interval.sub_contains hp (by simpa using Interval.contains_point (1 / 2))
  · simpa [boxB, simplexB] using
      Interval.sub_contains (by simpa using Interval.contains_point 1) hp
  · simpa [boxB, simplexB] using Interval.sub_contains
      (Interval.sub_contains (by simpa using Interval.contains_point (1 / 2)) hd) he
  · simpa [boxB, simplexB] using hd
  · simpa [boxB, simplexB] using he

set_option maxRecDepth 10000 in
set_option maxHeartbeats 0 in
theorem certified_boxA : boundaryOK signsA boxA ∧ replay signsA true boxA word0 = true := by
  decide +kernel

set_option maxRecDepth 10000 in
set_option maxHeartbeats 0 in
theorem certified_boxB : boundaryOK signsB boxB ∧ replay signsB true boxB word0 = true := by
  decide +kernel

theorem localA {p d : ℝ} (hp : pBox.Contains p) (hd : dBoxA.Contains d)
    (ha : Distribution (simplexA p d)) :
    Boundary LA (simplexA p d) ∧ CertifiedWord LA true (simplexA p d) word0 := by
  rw [← matrix_signsA]
  exact ⟨boundary_sound signsA ha (boxA_encloses hp hd) certified_boxA.1,
    replay_sound signsA ha (boxA_encloses hp hd) certified_boxA.2⟩

theorem localB {p d e : ℝ} (hp : pBox.Contains p) (hd : dBoxB.Contains d) (he : eBox.Contains e)
    (hb : Distribution (simplexB p d e)) :
    Boundary LB (simplexB p d e) ∧ CertifiedWord LB true (simplexB p d e) word0 := by
  rw [← matrix_signsB]
  exact ⟨boundary_sound signsB hb (boxB_encloses hp hd he) certified_boxB.1,
    replay_sound signsB hb (boxB_encloses hp hd he) certified_boxB.2⟩

end AdaBoost.Locking
