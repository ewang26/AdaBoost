import AdaBoost.Basic

/-!
# Alternating growth precludes a finite limiting cycle

A coordinate that is often bounded below stays bounded below eventually
on any finite limiting cycle. Indeed every AdaBoost update retains at
least half its weight. In the seven-row construction both auxiliary
coordinates are often large, but their product becomes arbitrarily small.
-/

namespace AdaBoost.Seven
open Filter
open scoped Topology

/-- Only the update, normalization and regularity matter for
the support argument. -/
structure Updates {E J : Type*} [Fintype E] (M : E → J → ℝ)
    (w : ℕ → E → ℝ) (j : ℕ → J) : Prop where
  distribution : ∀ t, Distribution (w t)
  regular : ∀ t, Regular M (w t) (j t)
  step : ∀ t, w (t+1) = update M (w t) (j t)

section Support
variable {E J : Type*} [Fintype E] {M : E → J → ℝ} {w : ℕ → E → ℝ} {j : ℕ → J}

private theorem retained (hm : SignMatrix M) (tr : Updates M w j) (i : E)
    (t s : ℕ) : w t i ≤ 2^s * w (t+s) i := by
  induction s with
  | zero => simp
  | succ s ih =>
    have h : w (t+s) i ≤ 2 * w (t+s+1) i := by
      have hd := denominator_pos hm (tr.regular (t+s)) i
      have hu : 1 + edge M (w (t+s)) (j (t+s)) * M i (j (t+s)) ≤ 2 := by
        have he := abs_lt.mp (tr.regular (t+s))
        rcases hm i (j (t+s)) with h|h <;> rw [h] <;> linarith
      rw [tr.step,update,← mul_div_assoc, le_div_iff₀ hd]
      exact (mul_le_mul_of_nonneg_left hu ((tr.distribution _).1 i)).trans_eq (mul_comm _ _)
    rw [Nat.add_succ,pow_succ,mul_assoc]
    exact ih.trans (mul_le_mul_of_nonneg_left h (by positivity))

/-- A recurrent coordinate on a finite limiting cycle cannot approach
zero along any subsequence, even when the maximizing labels vary. -/
theorem support (hm : SignMatrix M) (tr : Updates M w j) (cyc : FiniteCycle w)
    {i : E} {ε : ℝ} (he : 0 < ε) (often : ∀ N : ℕ, ∃ t ≥ N, ε ≤ w t i) :
    ∃ δ : ℝ, 0 < δ ∧ ∃ N : ℕ, ∀ t ≥ N, δ ≤ w t i := by
  obtain ⟨h,hh,v,hv⟩ := cyc
  let z : Fin h := ⟨0,hh⟩
  have ht : Tendsto (fun k => w (k*h) i) atTop (𝓝 (v z i)) :=
    tendsto_pi_nhds.mp (hv z) i
  have safe (t s : ℕ) (hs : s ≤ h) : w t i ≤ 2^h * w (t+s) i :=
    (retained hm tr i t s).trans (mul_le_mul_of_nonneg_right
      (pow_le_pow_right₀ (by norm_num) hs) ((tr.distribution _).1 i))
  have pos : 0 < v z i := by
    by_contra! hn
    have upper : v z i < ε / 2^h := hn.trans_lt (by positivity)
    obtain ⟨K,hK⟩ := eventually_atTop.1 (ht.eventually (gt_mem_nhds upper))
    obtain ⟨t,hmn,hl⟩ := often (K*h)
    have hk : K ≤ t / h := (Nat.le_div_iff_mul_le hh).mpr hmn
    have hl' : w ((t / h + 1)*h) i < ε / 2^h := hK _ (by omega : K ≤ t/h + 1)
    have u := safe t (h - t%h) (by omega)
    have ts : t + (h - t % h) = (t / h + 1)*h := by
      rw [Nat.add_mul,one_mul,Nat.mul_comm (t/h)]
      have m := Nat.mod_lt t hh
      have r := Nat.div_add_mod t h
      omega
    rw [ts,mul_comm] at u
    exact (not_lt.mpr (hl.trans u)) ((lt_div_iff₀ (by positivity)).mp hl')
  obtain ⟨K,hK⟩ := eventually_atTop.1 (ht.eventually (lt_mem_nhds (half_lt_self pos)))
  refine ⟨(v z i / 2) / 2^h,by positivity,K*h,?_⟩
  intro t hmn
  have hk : K ≤ t/h := (Nat.le_div_iff_mul_le hh).mpr hmn
  have lower : v z i / 2 < w (t/h*h) i := hK _ hk
  have u := safe (t/h*h) (t%h) (Nat.mod_lt t hh).le
  rw [Nat.mul_comm (t/h),Nat.div_add_mod,mul_comm ((2:ℝ)^h)] at u
  rw [Nat.mul_comm (t/h)] at lower
  exact (div_le_iff₀ (by positivity)).mpr (lower.le.trans u)

end Support

def row (b : Bool) : Fin 7 := if b then 6 else 2

variable {J : Type*} {M : Fin 7 → J → ℝ} {w : ℕ → Fin 7 → ℝ} {j : ℕ → J}

theorem Updates.no_cycle (hm : SignMatrix M) (tr : Updates M w j) (pos : ∀ t, Positive (w t))
    (a : ℕ) (b : ℕ → Bool) (I : ℕ → ℝ) {c g ε q : ℝ}
    (hc : 0 < c) (hg : 1 < g) (he : 0 < ε) (hq : 0 ≤ q) (hq1 : q < 1)
    (lower : ∀ k, c * w (a+k*5) 2 * w (a+k*5) 6 ≤ I k)
    (stay : ∀ k, b (k+1) = b k → I (k+1) ≤ I k ∧
      g * w (a+k*5) (row (b k)) ≤ w (a+(k+1)*5) (row (b k)))
    (flip : ∀ k, b (k+1) ≠ b k → I (k+1) ≤ q * I k ∧ ε ≤ w (a+k*5) (row (b k))) :
    ¬ FiniteCycle w := by
  have changes (N : ℕ) : ∃ k ≥ N, b (k+1) ≠ b k := by
    by_contra! hn
    let i := row (b N)
    have growth (d : ℕ) : b (N+d) = b N ∧
        g^d * w (a+N*5) i ≤ w (a+(N+d)*5) i := by
      induction d with
      | zero => simp
      | succ d ih =>
        have h := hn (N+d) (by omega)
        have u := (stay _ h).2
        rw [ih.1] at u
        rw [Nat.add_succ,pow_succ',mul_assoc]
        exact ⟨h.trans ih.1,
          (mul_le_mul_of_nonneg_left ih.2 (zero_lt_one.trans hg).le).trans u⟩
    obtain ⟨d,hd⟩ := pow_unbounded_of_one_lt (1 / w (a+N*5) i) hg
    have h1 := (div_lt_iff₀ (pos _ i)).mp hd
    have h2 := h1.trans_le (growth d).2
    have dd := tr.distribution (a+(N+d)*5)
    have hu := Finset.single_le_sum (f := w (a+(N+d)*5))
      (fun i _ => dd.1 i) (Finset.mem_univ i)
    exact h2.not_ge (hu.trans_eq dd.2)
  have frequent (r : Bool) (N : ℕ) : ∃ t ≥ N, ε ≤ w t (row r) := by
    have reach (m : ℕ) : ∃ k ≥ m, b k = r := by
      obtain ⟨k,hk,hs⟩ := changes m
      by_cases h : b k = r
      · exact ⟨k,hk,h⟩
      have other : ∀ r x y : Bool, y ≠ x → x ≠ r → y = r := by decide
      exact ⟨k+1,by omega,other r _ _ hs h⟩
    obtain ⟨m,hm,hb⟩ := reach N
    obtain ⟨k,hk,h⟩ := changes m
    by_contra! hn
    have fixed (d : ℕ) : b (m+d) = r := by
      induction d with
      | zero => exact hb
      | succ d ih =>
        rw [Nat.add_succ]
        by_cases h : b (m+d+1) = b (m+d)
        · exact h.trans ih
        have hi := (flip _ h).2
        rw [ih] at hi
        exact ((hn _ (by omega : N ≤ a+(m+d)*5)).not_ge hi).elim
    have f (l : ℕ) (hl : m ≤ l) : b l = r := by
      simpa only [Nat.add_sub_of_le hl] using fixed (l-m)
    exact h ((f _ (by omega)).trans (f k hk).symm)
  have hI (k : ℕ) : 0 < I k :=
    (mul_pos (mul_pos hc (pos _ _)) (pos _ _)).trans_le (lower k)
  have decreasing : Antitone I := by
    apply antitone_nat_of_succ_le
    intro k
    by_cases h : b (k+1) = b k
    · exact (stay k h).1
    exact (flip k h).1.trans (mul_le_of_le_one_left (hI k).le hq1.le)
  have drops (d : ℕ) : ∃ k, I k ≤ q^d * I 0 := by
    induction d with
    | zero => exact ⟨0,by simp⟩
    | succ d ih =>
      obtain ⟨m,hm⟩ := ih
      obtain ⟨k,hk,hb⟩ := changes m
      rw [pow_succ',mul_assoc]
      exact ⟨k+1,(flip k hb).1.trans
        (mul_le_mul_of_nonneg_left ((decreasing hk).trans hm) hq)⟩
  intro cyc
  obtain ⟨u,hu,U,hU⟩ := support hm tr cyc he (frequent false)
  obtain ⟨v,hv,V,hV⟩ := support hm tr cyc he (frequent true)
  have tend : Tendsto (fun d : ℕ => q^d * I 0) atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hq hq1).mul_const (I 0)
  obtain ⟨d,hd⟩ := (tend.eventually (gt_mem_nhds (mul_pos (mul_pos hc hu) hv))).exists
  obtain ⟨k,hk⟩ := drops d
  let m := U + V + k
  have lo : c * u * v ≤ I m := by
    refine le_trans ?_ (lower m)
    exact mul_le_mul (mul_le_mul_of_nonneg_left (hU _ (by unfold m; omega)) hc.le)
      (hV _ (by unfold m; omega)) hv.le (mul_pos hc (pos _ _)).le
  exact (not_lt.mpr (lo.trans ((decreasing (by unfold m; omega : k ≤ m)).trans hk))) hd

theorem no_cycle (hm : SignMatrix M) (tr : Trajectory M w j) (pos : ∀ t, Positive (w t))
    (a : ℕ) (b : ℕ → Bool) (I : ℕ → ℝ) {c g ε q : ℝ}
    (hc : 0 < c) (hg : 1 < g) (he : 0 < ε) (hq : 0 ≤ q) (hq1 : q < 1)
    (lower : ∀ k, c * w (a+k*5) 2 * w (a+k*5) 6 ≤ I k)
    (stay : ∀ k, b (k+1) = b k → I (k+1) ≤ I k ∧
      g * w (a+k*5) (row (b k)) ≤ w (a+(k+1)*5) (row (b k)))
    (flip : ∀ k, b (k+1) ≠ b k → I (k+1) ≤ q * I k ∧ ε ≤ w (a+k*5) (row (b k))) :
    ¬ FiniteCycle w := by
  exact Updates.no_cycle (j := j) hm ⟨tr.distribution,tr.regular,tr.step⟩ pos a b I hc hg he hq hq1
    lower stay flip

end AdaBoost.Seven
