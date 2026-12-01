module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.NumberTheory.Real.Irrational
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Asynchronous competition between two contracting coordinates

At each event one coordinate changes. Selection above or below two thresholds
traps their ratio, even for choices that depend on the entire history.
-/

@[expose] public section

namespace AdaBoost

open Filter Topology

/-- The number of A wins before event `n`. An A win is represented by `true`. -/
def winCount (winner : ℕ → Bool) : ℕ → ℕ
  | 0 => 0
  | n + 1 => winCount winner n + if winner n then 1 else 0

/-- The complementary count gives the number of B wins. -/
theorem winCount_complement (winner : ℕ → Bool) (n : ℕ) :
    winCount winner n + winCount (fun k => !winner k) n = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    cases h : winner n <;> simp [winCount, h] at * <;> omega

theorem winCount_add (winner : ℕ → Bool) (n k : ℕ) :
    winCount winner (n + k) = winCount winner n + winCount (fun j => winner (n + j)) k := by
  induction k with
  | zero => simp [winCount]
  | succ k ih =>
    rw [show n + (k + 1) = (n + k) + 1 by omega, winCount, winCount, ih]
    exact Nat.add_assoc ..

/-- A sequence eventually repeats with period `d` beginning at `start`. -/
def EventuallyPeriodicFrom {α : Type*} (s : ℕ → α) (start d : ℕ) : Prop :=
  ∀ n, start ≤ n → s (n + d) = s n

/-- Eventual periodicity requires a strictly positive period. -/
def EventuallyPeriodic {α : Type*} (s : ℕ → α) : Prop :=
  ∃ start d, 0 < d ∧ EventuallyPeriodicFrom s start d

theorem winCount_periodic {winner : ℕ → Bool} {start d : ℕ}
    (hp : EventuallyPeriodicFrom winner start d) (k : ℕ) :
    winCount winner (start + k * d) =
      winCount winner start + k * winCount (fun i => winner (start + i)) d := by
  have hshift (k i : ℕ) : winner (start + k * d + i) = winner (start + i) := by
    induction k with
    | zero => simp
    | succ k ih =>
      have heq : start + (k + 1) * d + i = (start + k * d + i) + d := by
        rw [Nat.succ_mul]
        omega
      rw [heq, hp _ (by omega), ih]
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Nat.succ_mul, ← Nat.add_assoc, winCount_add, ih]
    have heq : (fun i => winner (start + k * d + i)) = (fun i => winner (start + i)) :=
      funext (hshift k)
    rw [heq, Nat.succ_mul]
    omega

private theorem affine_bounded_slope_zero {a b C : ℝ}
    (h : ∀ k : ℕ, |(k : ℝ) * a + b| ≤ C) : a = 0 := by
  by_contra ha
  have hle (k : ℕ) : (k : ℝ) * |a| ≤ C + |b| := by
    calc
      (k : ℝ) * |a| = |(k : ℝ) * a| := by rw [abs_mul, Nat.abs_cast]
      _ = |((k : ℝ) * a + b) + -b| := by ring_nf
      _ ≤ |(k : ℝ) * a + b| + |-b| := abs_add_le _ _
      _ ≤ C + |b| := by rw [abs_neg]; exact add_le_add_left (h k) _
  obtain ⟨k, hk⟩ := exists_nat_gt ((C + |b|) / |a|)
  exact (not_lt_of_ge (hle k)) ((div_lt_iff₀ (abs_pos.mpr ha)).mp hk)

/-- A bounded deviation from a slope and eventual periodicity force a rational slope. -/
theorem rational_of_periodic_winner {winner : ℕ → Bool} {ω C : ℝ}
    (hdev : ∀ n : ℕ, |(winCount winner n : ℝ) - ω * n| ≤ C)
    (hp : EventuallyPeriodic winner) : ¬ Irrational ω := by
  obtain ⟨start, d, hd, hp⟩ := hp
  let wins := winCount (fun i => winner (start + i)) d
  have h (k : ℕ) :
      |(k : ℝ) * ((wins : ℝ) - ω * d) + ((winCount winner start : ℝ) - ω * start)| ≤ C := by
    have h' := hdev (start + k * d)
    rw [winCount_periodic hp k] at h'
    push_cast at h'
    convert h' using 1
    congr 1
    unfold wins
    ring
  have hz := affine_bounded_slope_zero h
  intro hω
  apply hω
  refine ⟨(wins : ℚ) / d, ?_⟩
  push_cast
  apply (div_eq_iff (show (d : ℝ) ≠ 0 by exact_mod_cast hd.ne')).2
  linarith

noncomputable def burstRatio (winner : ℕ → Bool) (a b : ℕ → ℝ) (n : ℕ) : ℝ :=
  a (winCount winner n) / b (winCount (fun k => !winner k) n)

noncomputable def competitionFrequency (ℓA ℓB : ℝ) : ℝ :=
  -ℓB / (-ℓA - ℓB)

private theorem burstRatio_true {w : ℕ → Bool} {a b : ℕ → ℝ}
    (ha : ∀ k, 0 < a k) (hb : ∀ k, 0 < b k) {n : ℕ} (hw : w n = true) :
    burstRatio w a b (n + 1) =
      burstRatio w a b n * (a (winCount w n + 1) / a (winCount w n)) := by
  simp [burstRatio, winCount, hw]
  field_simp [(ha _).ne', (hb _).ne']

private theorem burstRatio_false {w : ℕ → Bool} {a b : ℕ → ℝ}
    (hb : ∀ k, 0 < b k) {n : ℕ} (hw : w n = false) :
    burstRatio w a b (n + 1) =
      burstRatio w a b n *
        (b (winCount (fun k => !w k) n) / b (winCount (fun k => !w k) n + 1)) := by
  simp [burstRatio, winCount, hw]
  field_simp [(hb _).ne']

/-- The ratio stays in a positive compact interval for every allowed history. -/
theorem competition_ratio_bounded {w : ℕ → Bool} {a b : ℕ → ℝ} {mA MA mB MB L U : ℝ}
    (ha : ∀ k, 0 < a k) (hb : ∀ k, 0 < b k)
    (hmA : 0 < mA) (hmB : 0 < mB) (hMA : MA < 1) (hMB : MB < 1)
    (hL : 0 < L) (_hLU : L ≤ U)
    (haRat : ∀ k, mA ≤ a (k+1) / a k ∧ a (k+1) / a k ≤ MA)
    (hbRat : ∀ k, mB ≤ b (k+1) / b k ∧ b (k+1) / b k ≤ MB)
    (hselectA : ∀ n, w n = true → L ≤ burstRatio w a b n)
    (hselectB : ∀ n, w n = false → burstRatio w a b n ≤ U) :
    ∃ lo hi : ℝ, 0 < lo ∧ ∀ n, lo ≤ burstRatio w a b n ∧ burstRatio w a b n ≤ hi := by
  let r := burstRatio w a b
  let lo := min (r 0) (mA * L)
  let hi := max (r 0) (U / mB)
  have hr (n : ℕ) : 0 < r n := div_pos (ha _) (hb _)
  refine ⟨lo, hi, lt_min (hr 0) (mul_pos hmA hL), ?_⟩
  intro n
  induction n with
  | zero => exact ⟨min_le_left .., le_max_left ..⟩
  | succ n ih =>
    cases hw : w n
    · let k := winCount (fun j => !w j) n
      have hfactor₁ : b k / b (k + 1) ≤ 1 / mB := by
        have hh := (le_div_iff₀ (hb k)).mp (hbRat k).1
        apply (div_le_div_iff₀ (hb (k + 1)) hmB).mpr
        linarith
      have hfactor₂ : 1 ≤ b k / b (k + 1) := by
        apply (le_div_iff₀ (hb (k + 1))).2
        have hh := (div_le_iff₀ (hb k)).1 ((hbRat k).2.trans hMB.le)
        linarith
      change lo ≤ r (n + 1) ∧ r (n + 1) ≤ hi
      rw [show r (n + 1) = r n * (b k / b (k + 1)) from burstRatio_false hb hw]
      constructor
      · exact ih.1.trans (le_mul_of_one_le_right (hr n).le hfactor₂)
      · calc
          r n * (b k / b (k + 1)) ≤ r n * (1 / mB) :=
            mul_le_mul_of_nonneg_left hfactor₁ (hr n).le
          _ ≤ U / mB := by
            rw [mul_one_div]
            exact div_le_div_of_nonneg_right (hselectB n hw) hmB.le
          _ ≤ hi := le_max_right ..
    · let k := winCount w n
      have hfactor₁ : mA ≤ a (k+1) / a k := (haRat k).1
      have hfactor₂ : a (k+1) / a k ≤ 1 := (haRat k).2.trans hMA.le
      change lo ≤ r (n + 1) ∧ r (n + 1) ≤ hi
      rw [show r (n + 1) = r n * (a (k+1) / a k) from burstRatio_true ha hb hw]
      constructor
      · calc
          lo ≤ mA * L := min_le_right ..
          _ = L * mA := mul_comm ..
          _ ≤ r n * (a (k+1) / a k) :=
            mul_le_mul (hselectA n hw) hfactor₁ hmA.le (hr n).le
      · exact (mul_le_of_le_one_right (hr n).le hfactor₂).trans ih.2

/-- The bounded-logarithm form of the competition frequency theorem. -/
theorem competition_frequency {w : ℕ → Bool} {a b : ℕ → ℝ} {ℓA ℓB : ℝ}
    (ha : ∀ k, 0 < a k) (hb : ∀ k, 0 < b k)
    (hℓA : ℓA < 0) (hℓB : ℓB < 0)
    (hBand : ∃ lo hi : ℝ, 0 < lo ∧ ∀ n, lo ≤ burstRatio w a b n ∧ burstRatio w a b n ≤ hi)
    (haLog : ∃ C : ℝ, ∀ k : ℕ, |Real.log (a k) - k * ℓA| ≤ C)
    (hbLog : ∃ C : ℝ, ∀ k : ℕ, |Real.log (b k) - k * ℓB| ≤ C) :
    ∃ C : ℝ, ∀ n : ℕ, |(winCount w n : ℝ) - competitionFrequency ℓA ℓB * n| ≤ C := by
  obtain ⟨lo, hi, hlo, hband⟩ := hBand
  obtain ⟨Ca, haLog⟩ := haLog
  obtain ⟨Cb, hbLog⟩ := hbLog
  have hd : 0 < -ℓA - ℓB := by linarith
  refine ⟨(max |Real.log lo| |Real.log hi| + Ca + Cb) / (-ℓA - ℓB), ?_⟩
  intro n
  let A := winCount w n
  let B := winCount (fun k => !w k) n
  have hAB : (A : ℝ) + (B : ℝ) = n := by exact_mod_cast winCount_complement w n
  have hr : 0 < burstRatio w a b n := div_pos (ha _) (hb _)
  have hhi : 0 < hi := hr.trans_le (hband n).2
  have hL := (Real.log_le_log_iff hlo hr).2 (hband n).1
  have hU := (Real.log_le_log_iff hr hhi).2 (hband n).2
  have hlog : |Real.log (burstRatio w a b n)| ≤ max |Real.log lo| |Real.log hi| := by
    rw [abs_le]
    constructor
    · linarith [le_max_left |Real.log lo| |Real.log hi|, neg_abs_le (Real.log lo)]
    · linarith [le_max_right |Real.log lo| |Real.log hi|, le_abs_self (Real.log hi)]
  have hlogid : Real.log (burstRatio w a b n) = Real.log (a A) - Real.log (b B) :=
    Real.log_div (ha A).ne' (hb B).ne'
  have hdiff : (A : ℝ) * ℓA - (B : ℝ) * ℓB =
      Real.log (burstRatio w a b n) - (Real.log (a A) - A * ℓA) + (Real.log (b B) - B * ℓB) := by
    rw [hlogid]
    ring
  have hdev : |(A : ℝ) * ℓA - (B : ℝ) * ℓB| ≤ max |Real.log lo| |Real.log hi| + Ca + Cb := by
    rw [hdiff]
    calc
      _ ≤ |Real.log (burstRatio w a b n) - (Real.log (a A) - A * ℓA)| +
            |Real.log (b B) - B * ℓB| := abs_add_le _ _
      _ ≤ _ := by
        linarith [abs_sub (Real.log (burstRatio w a b n)) (Real.log (a A) - A * ℓA),
          haLog A, hbLog B]
  change |(A : ℝ) - competitionFrequency ℓA ℓB * n| ≤ _
  have hkey : (A : ℝ) - competitionFrequency ℓA ℓB * n =
      -((A : ℝ) * ℓA - (B : ℝ) * ℓB) / (-ℓA - ℓB) := by
    rw [← hAB]
    unfold competitionFrequency
    field_simp [hd.ne']
    ring
  rw [hkey, abs_div, abs_neg, abs_of_pos hd]
  exact div_le_div_of_nonneg_right hdev hd.le

theorem competitionFrequency_pos {ℓA ℓB : ℝ} (hℓA : ℓA < 0) (hℓB : ℓB < 0) :
    0 < competitionFrequency ℓA ℓB :=
  div_pos (neg_pos.mpr hℓB) (by linarith)

theorem competitionFrequency_lt_one {ℓA ℓB : ℝ} (hℓA : ℓA < 0) (hℓB : ℓB < 0) :
    competitionFrequency ℓA ℓB < 1 :=
  (div_lt_one (show 0 < -ℓA - ℓB by linarith)).2 (by linarith)

private theorem count_tendsto_atTop_of_linear {f : ℕ → ℕ} {ω C : ℝ}
    (hω : 0 < ω) (hdev : ∀ n : ℕ, |(f n : ℝ) - ω * n| ≤ C) :
    Tendsto f atTop atTop := by
  apply tendsto_atTop.mpr
  intro b
  obtain ⟨k, hk⟩ := exists_nat_gt (((b : ℝ) + C) / ω)
  have hlt := (div_lt_iff₀ hω).1 hk
  filter_upwards [eventually_ge_atTop k] with n hn
  have hle : ω * (k : ℝ) ≤ ω * n :=
    mul_le_mul_of_nonneg_left (by exact_mod_cast hn) hω.le
  have hr : (b : ℝ) ≤ f n := by
    have hlow := (abs_le.mp (hdev n)).1
    linarith
  exact_mod_cast hr

/-- Both gadgets advance infinitely many times once their shared linear frequency is known. -/
theorem competition_counts_diverge {w : ℕ → Bool} {ℓA ℓB C : ℝ}
    (hℓA : ℓA < 0) (hℓB : ℓB < 0)
    (hdev : ∀ n : ℕ, |(winCount w n : ℝ) - competitionFrequency ℓA ℓB * n| ≤ C) :
    Tendsto (winCount w) atTop atTop ∧ Tendsto (winCount (fun k => !w k)) atTop atTop := by
  refine ⟨count_tendsto_atTop_of_linear (competitionFrequency_pos hℓA hℓB) hdev, ?_⟩
  apply count_tendsto_atTop_of_linear (sub_pos.mpr (competitionFrequency_lt_one hℓA hℓB))
  intro n
  have hAB : (winCount w n : ℝ) + (winCount (fun k => !w k) n : ℝ) = n := by
    exact_mod_cast winCount_complement w n
  have heq : (winCount (fun k => !w k) n : ℝ) - (1 - competitionFrequency ℓA ℓB) * n =
      -((winCount w n : ℝ) - competitionFrequency ℓA ℓB * n) := by
    rw [← hAB]
    ring
  rw [heq, abs_neg]
  exact hdev n

theorem competitionFrequency_irrational {ℓA ℓB : ℝ}
    (hℓA : ℓA < 0) (hℓB : ℓB < 0) (hirr : Irrational (ℓA / ℓB)) :
    Irrational (competitionFrequency ℓA ℓB) := by
  rintro ⟨q, hq⟩
  apply hirr
  refine ⟨(1-q)/q, ?_⟩
  push_cast
  rw [hq]
  unfold competitionFrequency
  have hd : 0 < -ℓA - ℓB := by linarith
  field_simp [hℓB.ne, hd.ne']
  ring

theorem competition_no_eventual_period {w : ℕ → Bool} {a b : ℕ → ℝ}
    {mA MA mB MB L U ℓA ℓB : ℝ}
    (ha : ∀ k, 0 < a k) (hb : ∀ k, 0 < b k)
    (hmA : 0 < mA) (hmB : 0 < mB) (hMA : MA < 1) (hMB : MB < 1)
    (hL : 0 < L) (hLU : L ≤ U)
    (haRat : ∀ k, mA ≤ a (k+1) / a k ∧ a (k+1) / a k ≤ MA)
    (hbRat : ∀ k, mB ≤ b (k+1) / b k ∧ b (k+1) / b k ≤ MB)
    (hselectA : ∀ n, w n = true → L ≤ burstRatio w a b n)
    (hselectB : ∀ n, w n = false → burstRatio w a b n ≤ U)
    (hℓA : ℓA < 0) (hℓB : ℓB < 0)
    (haLog : ∃ C : ℝ, ∀ k : ℕ, |Real.log (a k) - k * ℓA| ≤ C)
    (hbLog : ∃ C : ℝ, ∀ k : ℕ, |Real.log (b k) - k * ℓB| ≤ C)
    (hirr : Irrational (ℓA / ℓB)) : ¬ EventuallyPeriodic w := by
  obtain ⟨C, hC⟩ :=
    competition_frequency ha hb hℓA hℓB
      (competition_ratio_bounded ha hb hmA hmB hMA hMB hL hLU haRat hbRat hselectA hselectB)
      haLog hbLog
  intro h
  exact rational_of_periodic_winner hC h (competitionFrequency_irrational hℓA hℓB hirr)

end AdaBoost
