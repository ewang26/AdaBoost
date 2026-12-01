module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Push
import Mathlib.Tactic.Ring

/-!
# Logarithmic asymptotics for a contracting local orbit
-/

@[expose] public section

namespace AdaBoost

open Filter Topology
open scoped BigOperators

private theorem abs_log_one_add_le {t : ℝ} (ht : |t| < 1 / 2) :
    |Real.log (1 + t)| ≤ 2 * |t| := by
  have hpos : 0 < 1 + t := by linarith [neg_abs_le t]
  have hlow : (1 : ℝ) / 2 ≤ 1 + t := by linarith [neg_abs_le t]
  have hdiv : -(2 * |t|) ≤ t / (1 + t) := by
    apply (le_div_iff₀ hpos).2
    nlinarith [neg_abs_le t, mul_nonneg (sub_nonneg.mpr hlow) (abs_nonneg t)]
  have hinv : 1 - (1+t)⁻¹ = t / (1+t) := by
    field_simp [hpos.ne']
    ring
  rw [abs_le]
  constructor
  · exact hdiv.trans (hinv ▸ Real.one_sub_inv_le_log_of_pos hpos)
  · linarith [Real.log_le_sub_one_of_pos hpos, le_abs_self t, abs_nonneg t]

theorem summable_of_contracting {x : ℕ → ℝ} {M : ℝ}
    (hx : ∀ k, 0 < x k) (hM : M < 1)
    (hratio : ∀ k, x (k+1) / x k ≤ M) : Summable x := by
  have hM₀ : 0 ≤ M := (div_pos (hx 1) (hx 0)).le.trans (hratio 0)
  have hbound (k : ℕ) : x k ≤ x 0 * M^k := by
    induction k with
    | zero => simp
    | succ k ih =>
      have hh := (div_le_iff₀ (hx k)).mp (hratio k)
      rw [pow_succ]
      calc
        x (k + 1) ≤ M * x k := hh
        _ ≤ M * (x 0 * M^k) := mul_le_mul_of_nonneg_left ih hM₀
        _ = x 0 * (M^k * M) := by ring
  exact Summable.of_nonneg_of_le (fun k => (hx k).le) hbound
    ((summable_geometric_of_lt_one hM₀ hM).mul_left (x 0))

private theorem summable_transverse {x τ : ℕ → ℝ} {α β : ℝ}
    (hx : ∀ k, 0 ≤ x k) (hsx : Summable x) (hτ : ∀ k, 0 ≤ τ k)
    (hα : α < 1) (hβ : 0 ≤ β)
    (hstep : ∀ k, τ (k+1) ≤ α * τ k + β * x k) :
    Summable τ := by
  apply summable_of_sum_range_le hτ (c := (τ 0 + β * (∑' k, x k)) / (1 - α))
  intro n
  apply (le_div_iff₀ (sub_pos.mpr hα)).2
  have hshift :
      (∑ k ∈ Finset.range n, τ (k+1)) ≤
        α * (∑ k ∈ Finset.range n, τ k) + β * (∑ k ∈ Finset.range n, x k) := by
    simpa [Finset.sum_add_distrib, Finset.mul_sum] using
      (Finset.sum_le_sum (fun k (_ : k ∈ Finset.range n) => hstep k))
  have hsum : (∑ k ∈ Finset.range n, τ k) ≤
      (∑ k ∈ Finset.range n, τ (k+1)) + τ 0 := by
    rw [← Finset.sum_range_succ']
    rw [Finset.sum_range_succ]
    linarith [hτ n]
  have hxsum : β * (∑ k ∈ Finset.range n, x k) ≤ β * (∑' k, x k) :=
    mul_le_mul_of_nonneg_left (hsx.sum_le_tsum _ (fun k _ => hx k)) hβ
  nlinarith

private theorem summable_log_errors {ε : ℕ → ℝ} (hε : Summable (fun k => |ε k|)) :
    Summable (fun k => |Real.log (1 + ε k)|) := by
  obtain ⟨N, hN⟩ := eventually_atTop.1
    ((tendsto_order.1 hε.tendsto_atTop_zero).2 (1 / 2) (by norm_num))
  apply (summable_nat_add_iff (f := fun k => |Real.log (1 + ε k)|) N).1
  refine Summable.of_nonneg_of_le (fun _ => abs_nonneg _) (fun k => ?_)
    (((summable_nat_add_iff (f := fun k => |ε k|) N).2 hε).mul_left 2)
  exact abs_log_one_add_le (hN _ (by omega))

/-- The local radial coordinate has an asymptotically positive geometric normalization,
and its additive logarithmic remainder is uniformly bounded. -/
theorem local_logarithmic_law {x τ ε : ℕ → ℝ} {c M α β Γ Δ : ℝ}
    (hx : ∀ k, 0 < x k) (hτ : ∀ k, 0 ≤ τ k)
    (hc : 0 < c) (hM : M < 1) (hα : α < 1)
    (hβ : 0 ≤ β) (_hΓ : 0 ≤ Γ) (_hΔ : 0 ≤ Δ)
    (hratio : ∀ k, x (k+1) / x k ≤ M)
    (htransverse : ∀ k, τ (k+1) ≤ α * τ k + β * x k)
    (hradial : ∀ k, x (k+1) = c * x k * (1 + ε k))
    (herror : ∀ k, |ε k| ≤ Γ * τ k + Δ * x k) :
    (∃ C : ℝ, 0 < C ∧ Tendsto (fun k => x k / c^k) atTop (𝓝 C)) ∧
      (∃ K : ℝ, ∀ k : ℕ, |Real.log (x k) - k * Real.log c| ≤ K) := by
  have hsx := summable_of_contracting hx hM hratio
  have hsτ := summable_transverse (fun k => (hx k).le) hsx hτ hα hβ htransverse
  have hsε := Summable.of_nonneg_of_le (fun k => abs_nonneg (ε k)) herror
    ((hsτ.mul_left Γ).add (hsx.mul_left Δ))
  have hlogabs := summable_log_errors hsε
  have hlogsum : Summable (fun k => Real.log (1 + ε k)) :=
    Summable.of_norm (by simpa [Real.norm_eq_abs] using hlogabs)
  have hlog (k : ℕ) :
      Real.log (x k) - k * Real.log c =
        Real.log (x 0) + (∑ i ∈ Finset.range k, Real.log (1 + ε i)) := by
    induction k with
    | zero => simp
    | succ k ih =>
      have hεpos : 0 < 1 + ε k := by
        by_contra hn
        push Not at hn
        have hh := mul_nonpos_of_nonneg_of_nonpos (mul_pos hc (hx k)).le hn
        linarith [hx (k+1), hradial k]
      rw [hradial k, Real.log_mul (mul_ne_zero hc.ne' (hx k).ne') hεpos.ne',
          Real.log_mul hc.ne' (hx k).ne', Nat.cast_succ, Finset.sum_range_succ]
      linarith
  constructor
  · let D := Real.log (x 0) + (∑' i, Real.log (1 + ε i))
    refine ⟨Real.exp D, Real.exp_pos _, ?_⟩
    have hterm : Tendsto (fun k => Real.log (x 0) + (∑ i ∈ Finset.range k, Real.log (1 + ε i)))
        atTop (𝓝 D) := tendsto_const_nhds.add hlogsum.hasSum.tendsto_sum_nat
    have hlogratio : Tendsto (fun k => Real.log (x k / c^k)) atTop (𝓝 D) := by
      simpa only [Real.log_div (hx _).ne' (pow_ne_zero _ hc.ne'), Real.log_pow, hlog] using hterm
    refine (Real.continuous_exp.continuousAt.tendsto.comp hlogratio).congr ?_
    intro k
    exact Real.exp_log (div_pos (hx k) (pow_pos hc k))
  · refine ⟨|Real.log (x 0)| + ∑' i, |Real.log (1 + ε i)|, ?_⟩
    intro k
    rw [hlog]
    calc
      _ ≤ |Real.log (x 0)| + |∑ i ∈ Finset.range k, Real.log (1 + ε i)| := abs_add_le _ _
      _ ≤ |Real.log (x 0)| + ∑ i ∈ Finset.range k, |Real.log (1 + ε i)| :=
        add_le_add_right (Finset.abs_sum_le_sum_abs _ _) _
      _ ≤ _ := add_le_add_right (hlogabs.sum_le_tsum _ (fun _ _ => abs_nonneg _)) _

end AdaBoost
