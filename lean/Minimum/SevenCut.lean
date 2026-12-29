import Minimum.SevenChecks

namespace AdaBoost.Seven
open Dyad
set_option maxHeartbeats 500000

theorem band {n : ℕ} (hn : 0 < n) {v : ℝ} (hl : 0 ≤ v) (hr : v ≤ n) :
    ∃ i : Fin n, (i.val:ℝ) ≤ v ∧ v ≤ (i.val:ℝ) + 1 := by
  rcases hr.eq_or_lt with h|h
  · subst v
    refine ⟨⟨n-1,by omega⟩,?_⟩
    simp only [Nat.cast_sub hn,Nat.cast_one]
    constructor <;> linarith
  · exact ⟨⟨⌊v⌋₊,Nat.floor_lt hl |>.mpr h⟩,Nat.floor_le hl,(Nat.lt_floor_add_one v).le⟩

theorem swap_covers {p : Forms} {x : State} {b : Bool} (h : Covers p (orient b x)) :
    Covers (swap p) (orient (!b) x) := by
  obtain ⟨u,hu,hp⟩ := h
  refine ⟨u,hu,fun i => ?_⟩
  have eq : orient (!b) x i = orient b x (perm false i) := by
    cases b <;> fin_cases i <;> rfl
  rw [eq]
  exact hp _

noncomputable def gap (x : State) : ℝ := x 1 + x 2 - x 4 - x 6

theorem gap_has {p : Forms} {x : State} (h : Covers p x) : Has (delta p).range (gap x) := by
  obtain ⟨u,hu,hp⟩ := h
  exact ((((hp 1).add (hp 2)).sub (hp 4)).sub (hp 6)).range hu

theorem gap_eq (x : State) (b : Bool) :
    edge matrix x (if b then 1 else 3) - edge matrix x (if b then 3 else 1) =
      2 * gap (orient b x) := by
  cases b <;> norm_num [edge, gap, matrix, orient, perm, Fin.sum_univ_succ] <;> ring

theorem bounds_sound {p : Forms} {x : State} (h : Covers p x) (ok : bounds p = true) :
    1/100 ≤ x 1 ∧ 11 * x 4 ≤ 10 * x 1 := by
  obtain ⟨u,hu,hp⟩ := h
  simp only [bounds,Bool.and_eq_true] at ok
  have t := gt_has ((hp 1).range hu) ok.1 (by decide)
  have a : Fits u (Form.const (q 10 1)) 10 := fits_const (raw_has (by norm_num))
  have b : Fits u (Form.const (q 11 1)) 11 := fits_const (raw_has (by norm_num))
  have k := gt_has (((a.mul (hp 1) hu).sub (b.mul (hp 4) hu)).range hu) ok.2 (by decide)
  norm_num at t k
  constructor <;> linarith

theorem cut {i : ℕ} {x : State} (h : Covers (ordinary i) x) (test : localTest i = true) :
    first (ordinary i) = true ∧ 1/100 ≤ x 1 ∧ 11*x 4 ≤ 10*x 1 ∧
    (0 ≤ gap x → (five true (ordinary i)).1 = true ∧ inside (five true (ordinary i)).2 = true) ∧
    (gap x ≤ 0 → 246 ≤ i) := by
  simp only [localTest,Bool.and_eq_true,Bool.or_eq_true,decide_eq_true_eq] at test
  obtain ⟨⟨⟨h1,h2⟩,h3⟩,h4⟩ := test
  obtain ⟨h5,h6⟩ := bounds_sound h h2
  refine ⟨h1,h5,h6,?_,?_⟩
  · intro hg
    apply h4.resolve_left
    intro hh
    have l := lt_has (gap_has h) hh (by decide)
    norm_num at l
    exact hg.not_gt l
  · intro hg
    apply h3.resolve_right
    intro hh
    have l := gt_has (gap_has h) hh (by decide)
    norm_num at l
    exact hg.not_gt l

theorem orient_pot (b : Bool) (x : State) :
    potential true (orient b x) = potential b x := by
  cases b <;> norm_num [potential,orient,perm]; ring

theorem small_e {x : State} (hd : Distribution x) (hp : Positive x)
    (hi : potential true x ≤ 1 / 10^14) (hy : 11*x 4 ≤ 10*x 1)
    (hf : 246 ≤ x 6 * 10000) : x 2 * 10^13 ≤ 5 := by
  have hu : x 0 ≤ 1 := (Finset.single_le_sum (f := x) (fun j _ => hd.1 j)
      (Finset.mem_univ (0 : Fin 7))).trans_eq hd.2
  have ha : x 0 ^ 2 * x 4 ≤ x 1 :=
    (mul_le_of_le_one_left (hp 4).le (pow_le_one₀ (hp 0).le hu)).trans (by linarith [hp 4])
  have hb : x 2 * x 6 ≤ 1 / 10^14 := by
    apply le_of_mul_le_mul_right _ (hp 1)
    calc
      x 2 * x 6 * x 1 ≤ 1 / 10^14 * (x 0 ^ 2 * x 4) :=
        (div_le_iff₀ (mul_pos (pow_pos (hp 0) _) (hp 4))).mp hi
      _ ≤ _ := mul_le_mul_of_nonneg_left ha (by norm_num)
  linarith only [hb,mul_le_mul_of_nonneg_left hf (hp 2).le]

theorem shrink {x : State} {b : Bool} (hp : Positive x)
    (h : 11 * orient b x 4 ≤ 10 * orient b x 1) :
    (if b then x 4 else x 1)^2 ≤ (9/10:ℝ)*(if b then x 1 else x 4)^2 := by
  have h1 := pow_le_pow_left₀ (mul_nonneg (by norm_num) (orient_pos b hp 4).le) h 2
  have le : (orient b x 4)^2 ≤ (9/10:ℝ)*(orient b x 1)^2 := by
    nlinarith only [h1,sq_nonneg (orient b x 1)]
  cases b <;> exact le
end AdaBoost.Seven
