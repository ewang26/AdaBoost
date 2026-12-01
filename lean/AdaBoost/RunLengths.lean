import AdaBoost.ConcreteCone

/-!
# Limiting frequencies and lengths of consecutive wins

These consequences record the sharper radial bounds of the published
construction. The nonconvergence theorem needs only the positive compact
ratio band and the logarithmic law.
-/

namespace AdaBoost

open Filter
open scoped Topology

/-- The bounded discrepancy in the competition theorem gives the actual
limit of the proportion of A events. -/
theorem winner_frequency_tendsto {winner : ℕ → Bool} {ω C : ℝ}
    (hC : ∀ n : ℕ, |(winCount winner n : ℝ) - ω*n| ≤ C) :
    Tendsto (fun n : ℕ => (winCount winner n : ℝ) / n) atTop (𝓝 ω) := by
  rw [← tendsto_sub_nhds_zero_iff]
  have h : Tendsto (fun n : ℕ => ((winCount winner n : ℝ) - ω*n) / n) atTop (𝓝 0) :=
    tendsto_bdd_div_atTop_nhds_zero
      (Eventually.of_forall fun n => (abs_le.mp (hC n)).1)
      (Eventually.of_forall fun n => (abs_le.mp (hC n)).2)
      (tendsto_natCast_atTop_atTop (R := ℝ))
  refine h.congr' ?_
  filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
  field_simp [hn']

private theorem choose_a_ratio {w : ℕ → Bool} {a b : ℕ → ℝ}
    (ha : ∀ k, 0 < a k) (hb : ∀ k, 0 < b k) {n : ℕ} (hw : w n = true) :
    burstRatio w a b (n+1) =
      burstRatio w a b n * (a (winCount w n + 1) / a (winCount w n)) := by
  simp [burstRatio, winCount, hw]
  field_simp [(ha _).ne', (hb _).ne']

private theorem choose_b_ratio {w : ℕ → Bool} {a b : ℕ → ℝ}
    (hb : ∀ k, 0 < b k) {n : ℕ} (hw : w n = false) :
    burstRatio w a b (n+1) =
      burstRatio w a b n / (b (winCount (fun k => !w k) n + 1) / b (winCount (fun k => !w k) n)) := by
  simp [burstRatio, winCount, hw]
  field_simp [(hb _).ne']

private theorem exists_win_of_tendsto {w : ℕ → Bool} (h : Tendsto (winCount w) atTop atTop) :
    ∃ n, w n = true := by
  by_contra hn
  push Not at hn
  have hz (n : ℕ) : winCount w n = 0 := by
    induction n with
    | zero => rfl
    | succ n ih => simp [winCount, ih, hn n]
  obtain ⟨n, hh⟩ := (tendsto_atTop.1 h 1).exists
  rw [hz n] at hh
  omega

/-- Any allowed history in which both counters diverge eventually enters the
sharper comparison band from the paper. -/
theorem competition_eventually_in_sharp_band {w : ℕ → Bool} {a b : ℕ → ℝ}
    {mA MA mB MB L U : ℝ}
    (ha : ∀ k, 0 < a k) (hb : ∀ k, 0 < b k)
    (hmA : 0 < mA) (hmB : 0 < mB) (hMA : MA < 1) (hMB : MB < 1) (_hL : 0 < L)
    (haRat : ∀ k, mA ≤ a (k+1) / a k ∧ a (k+1) / a k ≤ MA)
    (hbRat : ∀ k, mB ≤ b (k+1) / b k ∧ b (k+1) / b k ≤ MB)
    (hselectA : ∀ n, w n = true → L ≤ burstRatio w a b n)
    (hselectB : ∀ n, w n = false → burstRatio w a b n ≤ U)
    (hcounts : Tendsto (winCount w) atTop atTop ∧
      Tendsto (winCount (fun k => !w k)) atTop atTop) :
    ∀ᶠ n in atTop, mA*L ≤ burstRatio w a b n ∧ burstRatio w a b n ≤ U/mB := by
  let r := burstRatio w a b
  have hr (n : ℕ) : 0 < r n := div_pos (ha _) (hb _)
  have upper_step_A {n : ℕ} (hn : w n = true) : r (n+1) ≤ r n := by
    rw [show r (n+1) = r n * (a (winCount w n+1) / a (winCount w n)) from choose_a_ratio ha hb hn]
    exact mul_le_of_le_one_right (hr n).le ((haRat _).2.trans hMA.le)
  have lower_step_A {n : ℕ} (hn : w n = true) : mA*L ≤ r (n+1) := by
    rw [show r (n+1) = r n * (a (winCount w n+1) / a (winCount w n)) from choose_a_ratio ha hb hn,
      mul_comm mA L]
    exact mul_le_mul (hselectA n hn) (haRat _).1 hmA.le (hr n).le
  have upper_step_B {n : ℕ} (hn : w n = false) : r (n+1) ≤ U/mB := by
    let k := winCount (fun i => !w i) n
    have hdiv : 0 < b (k+1) / b k := div_pos (hb _) (hb _)
    rw [show r (n+1) = r n / (b (k+1) / b k) from choose_b_ratio hb hn]
    exact (div_le_div_of_nonneg_right (hselectB n hn) hdiv.le).trans
      (div_le_div_of_nonneg_left ((hr n).le.trans (hselectB n hn)) hmB (hbRat _).1)
  have lower_step_B {n : ℕ} (hn : w n = false) : r n ≤ r (n+1) := by
    let k := winCount (fun i => !w i) n
    have hdiv : 0 < b (k+1) / b k := div_pos (hb _) (hb _)
    rw [show r (n+1) = r n / (b (k+1) / b k) from choose_b_ratio hb hn]
    exact (le_div_iff₀ hdiv).2 (mul_le_of_le_one_right (hr n).le ((hbRat _).2.trans hMB.le))
  obtain ⟨ka, hka⟩ := exists_win_of_tendsto hcounts.1
  obtain ⟨kb, hkb'⟩ := exists_win_of_tendsto hcounts.2
  have hkb : w kb = false := by
    simpa only [Bool.not_eq_true'] using hkb'
  have lower (n : ℕ) (hn : ka+1 ≤ n) : mA*L ≤ r n := by
    induction n, hn using Nat.le_induction with
    | base => exact lower_step_A hka
    | succ n _ ih =>
      cases hw : w n
      · exact ih.trans (lower_step_B hw)
      · exact lower_step_A hw
  have upper (n : ℕ) (hn : kb+1 ≤ n) : r n ≤ U/mB := by
    induction n, hn using Nat.le_induction with
    | base => exact upper_step_B hkb
    | succ n _ ih =>
      cases hw : w n
      · exact upper_step_B hw
      · exact (upper_step_A hw).trans ih
  filter_upwards [eventually_ge_atTop (max (ka+1) (kb+1))] with n hn
  exact ⟨lower n ((le_max_left ..).trans hn), upper n ((le_max_right ..).trans hn)⟩

/-- Once the ratio belongs to the sharp band, every A run has length one
and each B run has length one or two. -/
theorem competition_run_lengths {w : ℕ → Bool} {a b : ℕ → ℝ}
    {mA MA mB MB : ℝ} (ha : ∀ k, 0 < a k) (hb : ∀ k, 0 < b k)
    (hmB : 0 < mB) (haRat : ∀ k, mA ≤ a (k+1) / a k ∧ a (k+1) / a k ≤ MA)
    (hbRat : ∀ k, mB ≤ b (k+1) / b k ∧ b (k+1) / b k ≤ MB)
    (hselectA : ∀ n, w n = true → 1 ≤ burstRatio w a b n)
    (hselectB : ∀ n, w n = false → burstRatio w a b n ≤ 1)
    (hband : ∀ᶠ n in atTop, mA ≤ burstRatio w a b n ∧ burstRatio w a b n ≤ 1/mB)
    (hA : MA/mB < 1) (hB : 1 < mA/MB^2) :
    ∀ᶠ n in atTop, (w n = true → w (n+1) = false) ∧
      (w n = false → w (n+1) = false → w (n+2) = true) := by
  let r := burstRatio w a b
  have hr (n : ℕ) : 0 < r n := div_pos (ha _) (hb _)
  have hMB : 0 < MB := (div_pos (hb 1) (hb 0)).trans_le (hbRat 0).2
  have b_lower {n : ℕ} (hn : w n = false) : r n/MB ≤ r (n+1) := by
    let k := winCount (fun i => !w i) n
    rw [show r (n+1) = r n / (b (k+1) / b k) from choose_b_ratio hb hn]
    exact div_le_div_of_nonneg_left (hr n).le (div_pos (hb _) (hb _)) (hbRat _).2
  filter_upwards [hband] with n hn
  constructor
  · intro hnA
    have hlt : r (n+1) < 1 := by
      rw [show r (n+1) = r n * (a (winCount w n+1)/a (winCount w n)) from choose_a_ratio ha hb hnA]
      calc
        _ ≤ (1/mB)*MA := mul_le_mul hn.2 (haRat _).2 ((div_pos (ha _) (ha _)).le) (by positivity)
        _ = MA/mB := by ring
        _ < 1 := hA
    cases he : w (n+1)
    · rfl
    · exact ((not_le_of_gt hlt) (hselectA (n+1) he)).elim
  · intro hnB hnB'
    have hgt : 1 < r (n+2) := by
      calc
        _ < mA/MB^2 := hB
        _ = (mA/MB)/MB := by rw [div_div, pow_two]
        _ ≤ (r (n+1))/MB := div_le_div_of_nonneg_right
          ((div_le_div_of_nonneg_right hn.1 hMB.le).trans (b_lower hnB)) hMB.le
        _ ≤ r (n+2) := b_lower hnB'
    cases he : w (n+2)
    · exact ((not_le_of_gt hgt) (hselectB (n+2) he)).elim
    · rfl

open ConcreteCone in
/-- The paper's sharper certified radial intervals imply singleton A runs
and B runs of length at most two for the published construction. -/
theorem published_run_lengths {w : ℕ → Bool} {a b : ℕ → ℝ} {cA cB : ℝ}
    (lawA : RadialLaw a cA boundsA.m boundsA.M)
    (lawB : RadialLaw b cB boundsB.m boundsB.M)
    (hselectA : ∀ n, w n = true → 1 ≤ burstRatio w a b n)
    (hselectB : ∀ n, w n = false → burstRatio w a b n ≤ 1) :
    ∀ᶠ n in atTop, (w n = true → w (n+1) = false) ∧
      (w n = false → w (n+1) = false → w (n+2) = true) := by
  have A := lawA.weaken (m' := 0.307) (M' := 0.308) (by norm_num) (by norm_num)
    (by norm_num [boundsA, ConeBounds.m]) (by norm_num [boundsA, ConeBounds.M])
  have B := lawB.weaken (m' := 0.451) (M' := 0.452) (by norm_num) (by norm_num)
    (by norm_num [boundsB, ConeBounds.m]) (by norm_num [boundsB, ConeBounds.M])
  have hband := competition_ratio_bounded A.positive B.positive A.min_pos B.min_pos
    A.max_lt_one B.max_lt_one (by norm_num) le_rfl A.ratio B.ratio hselectA hselectB
  have hla := Real.log_neg A.rate_pos A.rate_lt_one
  have hlb := Real.log_neg B.rate_pos B.rate_lt_one
  obtain ⟨C, hC⟩ := competition_frequency A.positive B.positive hla hlb hband
    A.log_bound B.log_bound
  have hcounts := competition_counts_diverge hla hlb hC
  have hsharp := competition_eventually_in_sharp_band A.positive B.positive
    A.min_pos B.min_pos A.max_lt_one B.max_lt_one (by norm_num) A.ratio B.ratio hselectA hselectB hcounts
  simp only [mul_one] at hsharp
  exact competition_run_lengths A.positive B.positive B.min_pos A.ratio B.ratio
    hselectA hselectB hsharp (by norm_num) (by norm_num)

end AdaBoost
