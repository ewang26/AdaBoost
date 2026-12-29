import Minimum.GlobalJac

/-! Integer implementation of the rounded Jacobian and its error bound. -/
namespace AdaBoost.Grid
variable {n : ℕ}

private def floorDiv (x y : ℤ) : ℤ := if y < 0 then (-x)/(-y) else x/y

private def fastErr (d m T : ℤ) : ℤ :=
  d - floorDiv (-(d*(1+d)*T*S*S)) ((m-d*T)^2)

def fastCalc (v : V n) (H c : Fin n → Bool) (T : ℤ) : V n × Block n :=
  let a := group v H c false
  let b := group v H c true
  let w : V n := tab fun i =>
    if H i then floorDiv (v[i.val]*S) (2 * (if c i then b else a)) else 0
  let A : M n := tab fun i =>
    let m := if c i then b else a
    let den := 2*m*m
    let diag := floorDiv ((m-v[i.val])*S*S) den
    let off := floorDiv ((0-v[i.val])*S*S) den
    tab fun j =>
      if H i = true ∧ H j = true ∧ c j = c i then
        if j = i then diag else off
      else 0
  let e := max 0 (max (fastErr (groupSize H c false) a T) (fastErr (groupSize H c true) b T))
  (w,⟨A,e,1⟩)

private theorem floor_pos (x y : ℤ) (h : 0 ≤ y) : ⌊(x:ℚ)/y⌋ = x/y := by
  have ht : (y.toNat:ℚ) = (y:ℚ) := by exact_mod_cast Int.toNat_of_nonneg h
  simpa [ht,Int.toNat_of_nonneg h] using Int.floor_div_natCast (x:ℚ) y.toNat

private theorem floor_eq (x y : ℤ) : ⌊(x:ℚ)/y⌋ = floorDiv x y := by
  unfold floorDiv
  split
  · simpa using floor_pos (-x) (-y) (by omega)
  · exact floor_pos x y (by omega)

private theorem val_fast (x m : ℤ) :
    lo (rat x/(2*rat m)) = floorDiv (x*S) (2*m) := by
  rw [lo,← floor_eq]
  congr 1
  unfold rat
  push_cast
  have hs : (S:ℚ) ≠ 0 := by unfold S; norm_num
  by_cases h : m = 0
  · simp [h]
  field_simp

private theorem diag_fast (x m : ℤ) :
    lo ((1-rat x/rat m)/(2*rat m)) = floorDiv ((m-x)*S*S) (2*m*m) := by
  rw [lo,← floor_eq]
  congr 1
  unfold rat
  push_cast
  have hs : (S:ℚ) ≠ 0 := by unfold S; norm_num
  by_cases h : m = 0
  · simp [h]
  field_simp

private theorem off_fast (x m : ℤ) :
    lo ((0-rat x/rat m)/(2*rat m)) = floorDiv ((0-x)*S*S) (2*m*m) := by
  rw [lo,← floor_eq]
  congr 1
  unfold rat
  push_cast
  have hs : (S:ℚ) ≠ 0 := by unfold S; norm_num
  by_cases h : m = 0
  · simp [h]
  field_simp; simp

private theorem err_fast (d m T : ℤ) : jacErr d m T = fastErr d m T := by
  have eq : (S:ℚ) * (d*(1+(d:ℚ))*rat T/(rat m-d*rat T)^2) =
      -((↑(-(d*(1+d)*T*S*S):ℤ):ℚ) / (↑((m-d*T)^2:ℤ):ℚ)) := by
    unfold rat
    push_cast
    rw [← mul_div_assoc (d:ℚ) (T:ℚ) (S:ℚ),← sub_div]
    have hs : (S:ℚ) ≠ 0 := by unfold S; norm_num
    by_cases h : (m:ℚ)-d*T = 0
    · simp [h]
    field_simp
  unfold jacErr fastErr hi
  rw [eq,Int.ceil_neg,floor_eq]
  simp only [sub_eq_add_neg]

@[csimp] theorem fast_eq : @Grid.calc = @fastCalc := by
  funext n v H c T
  simp only [Grid.calc,fastCalc,val_fast,diag_fast,off_fast,err_fast]

end AdaBoost.Grid
