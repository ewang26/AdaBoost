import AdaBoost.ConeMaps
import AdaBoost.Entry

/-!
# Exact interval checks on the five branch coordinates

The intervals enclose the quadratic coefficient of the exact expansion
rather than a floating-point approximation to a derivative. The
radial expansion is checked for every direction in the normalized cones.
-/

namespace AdaBoost.ConcreteCone

open _root_.AdaBoost.Algebra _root_.AdaBoost.Interval ConeExpr

noncomputable def centerA : Fin 2 → ℝ := ![cycleP, cycleD]
noncomputable def centerB : Fin 3 → ℝ := ![cycleP, cycleD, 0]

def boxA : Fin 2 → Interval := ![Entry.cyclePBounds, Entry.cycleDBounds]
def boxB : Fin 3 → Interval := ![Entry.cyclePBounds, Entry.cycleDBounds, Interval.point 0]

theorem boxA_contains (i : Fin 2) : (boxA i).Contains (centerA i) := by
  fin_cases i
  · exact Entry.cycleP_enclosed
  · exact Entry.cycleD_enclosed

theorem boxB_contains (i : Fin 3) : (boxB i).Contains (centerB i) := by
  fin_cases i
  · exact Entry.cycleP_enclosed
  · exact Entry.cycleD_enclosed
  · simpa [boxB, centerB] using Interval.contains_point (0 : ℚ)

def radius : ℚ := 1 / 100000
def aperture : ℚ := 1 / 1000
def stepBox : Interval := ⟨0, radius⟩

def directionA : Fin 2 → Interval := ![Interval.point 1, ⟨0.5794, 0.5815⟩]
def directionB : Fin 3 → Interval :=
  ![Interval.point 1, ⟨0.1968, 0.1999⟩, ⟨1.0124, 1.0146⟩]

set_option maxHeartbeats 0 in
set_option maxRecDepth 30000 in
theorem acceptedRemainders :
    quadraticBound exprAP stepBox boxA directionA 2 = true ∧
    quadraticBound exprAD stepBox boxA directionA 1.8 = true ∧
    quadraticBound exprBP stepBox boxB directionB 3.6 = true ∧
    quadraticBound exprBD stepBox boxB directionB 1.9 = true ∧
    quadraticBound exprBE stepBox boxB directionB 1.2 = true := by
  decide +kernel

def toBox {n : ℕ} (v : Fin n → ℚ) (i : Fin n) : Interval := Interval.point (v i)

theorem toBox_contains {n : ℕ} (v : Fin n → ℚ) (i : Fin n) :
    (toBox v i).Contains (v i : ℝ) := Interval.contains_point (v i)

def dirAT : Fin 2 → ℚ := ![0, 1]
def dirBT : Fin 3 → ℚ := ![0, 1, 0]
def dirBZ : Fin 3 → ℚ := ![0, -1/2, 1]
noncomputable def axisAT : Fin 2 → ℝ := fun i => dirAT i
noncomputable def axisBT : Fin 3 → ℝ := fun i => dirBT i
noncomputable def axisBZ : Fin 3 → ℝ := fun i => dirBZ i

noncomputable def aPT : ℝ := linearPart centerA exprAP axisAT
noncomputable def aDT : ℝ := linearPart centerA exprAD axisAT
noncomputable def bPT : ℝ := linearPart centerB exprBP axisBT
noncomputable def bDT : ℝ := linearPart centerB exprBD axisBT
noncomputable def bET : ℝ := linearPart centerB exprBE axisBT
noncomputable def bPZ : ℝ := linearPart centerB exprBP axisBZ
noncomputable def bDZ : ℝ := linearPart centerB exprBD axisBZ
noncomputable def bEZ : ℝ := linearPart centerB exprBE axisBZ

private def capAPT : Interval := ⟨0.001, 0.00101⟩
private def capADT : Interval := ⟨0.033, 0.034⟩
private def capBPT : Interval := ⟨0.001, 0.00101⟩
private def capBDT : Interval := ⟨0.033, 0.034⟩
private def capBET : Interval := ⟨-0.000001, 0.000001⟩
private def capBPZ : Interval := ⟨0.142, 0.143⟩
private def capBDZ : Interval := ⟨-0.369, -0.367⟩
private def capBEZ : Interval := ⟨0.451, 0.452⟩

set_option maxHeartbeats 0 in
set_option maxRecDepth 30000 in
private theorem acceptedLinear :
    linearIn exprAP boxA (toBox dirAT) capAPT = true ∧
    linearIn exprAD boxA (toBox dirAT) capADT = true ∧
    linearIn exprBP boxB (toBox dirBT) capBPT = true ∧
    linearIn exprBD boxB (toBox dirBT) capBDT = true ∧
    linearIn exprBE boxB (toBox dirBT) capBET = true ∧
    linearIn exprBP boxB (toBox dirBZ) capBPZ = true ∧
    linearIn exprBD boxB (toBox dirBZ) capBDZ = true ∧
    linearIn exprBE boxB (toBox dirBZ) capBEZ = true := by
  decide +kernel

theorem aPT_mem : 0.001 ≤ aPT ∧ aPT ≤ 0.00101 := by
  simpa only [capAPT, Interval.Contains, aPT, Rat.cast_ofScientific, Rat.cast_neg] using
    (linearIn_sound boxA_contains (toBox_contains dirAT) acceptedLinear.1 :
      capAPT.Contains aPT)
theorem aDT_mem : 0.033 ≤ aDT ∧ aDT ≤ 0.034 := by
  simpa only [capADT, Interval.Contains, aDT, Rat.cast_ofScientific, Rat.cast_neg] using
    (linearIn_sound boxA_contains (toBox_contains dirAT) acceptedLinear.2.1 :
      capADT.Contains aDT)
theorem bPT_mem : 0.001 ≤ bPT ∧ bPT ≤ 0.00101 := by
  simpa only [capBPT, Interval.Contains, bPT, Rat.cast_ofScientific, Rat.cast_neg] using
    (linearIn_sound boxB_contains (toBox_contains dirBT) acceptedLinear.2.2.1 :
      capBPT.Contains bPT)
theorem bDT_mem : 0.033 ≤ bDT ∧ bDT ≤ 0.034 := by
  simpa only [capBDT, Interval.Contains, bDT, Rat.cast_ofScientific, Rat.cast_neg] using
    (linearIn_sound boxB_contains (toBox_contains dirBT) acceptedLinear.2.2.2.1 :
      capBDT.Contains bDT)
theorem bET_mem : -0.000001 ≤ bET ∧ bET ≤ 0.000001 := by
  simpa only [capBET, Interval.Contains, bET, Rat.cast_ofScientific, Rat.cast_neg] using
    (linearIn_sound boxB_contains (toBox_contains dirBT) acceptedLinear.2.2.2.2.1 :
      capBET.Contains bET)
theorem bPZ_mem : 0.142 ≤ bPZ ∧ bPZ ≤ 0.143 := by
  simpa only [capBPZ, Interval.Contains, bPZ, Rat.cast_ofScientific, Rat.cast_neg] using
    (linearIn_sound boxB_contains (toBox_contains dirBZ) acceptedLinear.2.2.2.2.2.1 :
      capBPZ.Contains bPZ)
theorem bDZ_mem : -0.369 ≤ bDZ ∧ bDZ ≤ -0.367 := by
  simpa only [capBDZ, Interval.Contains, bDZ, Rat.cast_ofScientific, Rat.cast_neg] using
    (linearIn_sound boxB_contains (toBox_contains dirBZ) acceptedLinear.2.2.2.2.2.2.1 :
      capBDZ.Contains bDZ)
theorem bEZ_mem : 0.451 ≤ bEZ ∧ bEZ ≤ 0.452 := by
  simpa only [capBEZ, Interval.Contains, bEZ, Rat.cast_ofScientific, Rat.cast_neg] using
    (linearIn_sound boxB_contains (toBox_contains dirBZ) acceptedLinear.2.2.2.2.2.2.2 :
      capBEZ.Contains bEZ)

end AdaBoost.ConcreteCone
