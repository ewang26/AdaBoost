import Minimum.SevenReturns
import Minimum.SevenMatrix

/-!
# Two conserved quantities for the seven-row example

At a boundary just after D, the next burst is HEAJD or CGAJD.
Within either word the row signs in the numerator of its potential
are a permutation of those in the denominator.
-/
namespace AdaBoost.Seven

def burst (b : Bool) : List (Fin 8) :=
  if b then [1,2,5,6,0] else [3,4,5,6,0]

@[simp] theorem burst_length (b : Bool) : (burst b).length = 5 := by
  cases b <;> rfl

noncomputable def potential (b : Bool) (x : State) : ℝ :=
  x 2 * x 6 * (if b then x 1 else x 4) / (x 0 ^ 2 * (if b then x 4 else x 1))

private theorem balanced (b : Bool) {c : Fin 8} (h : c ∈ burst b) (e : ℝ) :
    let d : Fin 7 → ℝ := fun i => 1 + e * matrix i c
    d 2 * d 6 * (if b then d 1 else d 4) = d 0 ^ 2 * (if b then d 4 else d 1) := by
  cases b <;> simp only [burst,Bool.false_eq_true,↓reduceIte,List.mem_cons,
    List.not_mem_nil,or_false] at h <;>
    rcases h with rfl|rfl|rfl|rfl|rfl <;> norm_num [matrix] <;> ring_nf <;> simp

theorem potential_step (b : Bool) {x : State} {c : Fin 8} (h : c ∈ burst b)
    (reg : Regular (augment matrix) x (.inl c)) :
    potential b (update (augment matrix) x (.inl c)) = potential b x := by
  let e := edge (augment matrix) x (.inl c)
  let d : Fin 7 → ℝ := fun i => 1 + e * matrix i c
  have hd (i : Fin 7) : d i ≠ 0 := (denominator_pos signsAugment reg i).ne'
  have eq := balanced b h e
  change potential b (fun i => x i / d i) = _
  cases b <;> simp only [potential,Bool.false_eq_true,↓reduceIte,div_pow,
    div_mul_div_comm] at eq ⊢
  · rw [eq,div_div_div_cancel_right₀ (mul_ne_zero (pow_ne_zero 2 (hd 0)) (hd 1))]
  · rw [eq,div_div_div_cancel_right₀ (mul_ne_zero (pow_ne_zero 2 (hd 0)) (hd 4))]

theorem potential_burst {w : ℕ → State} {j : ℕ → Choice}
    (step : ∀ i, w (i+1) = update (augment matrix) (w i) (j i))
    (reg : ∀ i, Regular (augment matrix) (w i) (j i))
    (t : ℕ) (b : Bool)
    (chosen : ∀ k (hk : k < (burst b).length), j (t+k) = .inl (burst b)[k]) :
    potential b (w (t+5)) = potential b (w t) := by
  suffices ∀ k ≤ (burst b).length, potential b (w (t+k)) = potential b (w t) from
    this 5 (by simp)
  intro k hk
  induction k with
  | zero => rfl
  | succ k ih =>
    have lt : k < (burst b).length := hk
    have r := reg (t+k)
    rw [chosen k lt] at r
    rw [Nat.add_succ,step,chosen k lt,potential_step b (List.getElem_mem _) r]
    exact ih lt.le

theorem potential_lower {w : State} {b : Bool} {c : ℝ}
    (hw : Distribution w) (p : Positive w) (h : c ≤ if b then w 1 else w 4) :
    c * w 2 * w 6 ≤ potential b w := by
  have le (i : Fin 7) : w i ≤ 1 :=
    (Finset.single_le_sum (f := w) (fun j _ => hw.1 j) (Finset.mem_univ i)).trans_eq hw.2
  let m := if b then w 1 else w 4
  let d := if b then w 4 else w 1
  have hm : 0 < m := by unfold m; split <;> exact p _
  have hd : 0 < d := by unfold d; split <;> exact p _
  have hu : d ≤ 1 := by unfold d; split <;> exact le _
  calc
    c * w 2 * w 6 = w 2 * w 6 * c := by ring
    _ ≤ w 2 * w 6 * m := mul_le_mul_of_nonneg_left h (mul_nonneg (hw.1 _) (hw.1 _))
    _ ≤ w 2 * w 6 * m / (w 0 ^ 2 * d) := by
      refine (le_div_iff₀ (mul_pos (pow_pos (p _) _) hd)).mpr ?_
      refine mul_le_of_le_one_right (mul_nonneg (mul_nonneg (hw.1 _) (hw.1 _)) hm.le)
        (mul_le_of_le_one_right (sq_nonneg _) hu |>.trans ?_)
      exact pow_le_one₀ (hw.1 _) (le _)

/-- The cost of changing the active word is a squared weight ratio. -/
theorem potential_switch {w : State} {b : Bool} {q : ℝ} (p : Positive w)
    (h : (if b then w 4 else w 1)^2 ≤ q * (if b then w 1 else w 4)^2) :
    potential (!b) w ≤ q * potential b w := by
  let m := if b then w 1 else w 4
  let d := if b then w 4 else w 1
  have hm : 0 < m := by unfold m; split <;> exact p _
  have hd : 0 < d := by unfold d; split <;> exact p _
  have swap : potential (!b) w = w 2 * w 6 * d / (w 0 ^ 2 * m) := by cases b <;> rfl
  rw [swap]
  change _ ≤ q * (w 2 * w 6 * m / (w 0 ^ 2 * d))
  rw [← mul_div_assoc,div_le_div_iff₀ (mul_pos (pow_pos (p _) _) hm)
    (mul_pos (pow_pos (p _) _) hd)]
  calc
    _ = w 2 * w 6 * w 0 ^ 2 * d^2 := by ring
    _ ≤ w 2 * w 6 * w 0 ^ 2 * (q*m^2) := mul_le_mul_of_nonneg_left h
      (mul_nonneg (mul_nonneg (p _).le (p _).le) (sq_nonneg _))
    _ = _ := by ring

end AdaBoost.Seven
