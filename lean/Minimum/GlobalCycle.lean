import Minimum.GlobalTrace
import Minimum.GlobalCases
import Minimum.GlobalClose
import Minimum.GlobalPairEnd
import Minimum.GlobalChartProof

/-!
# A checked return implies a finite cycle

Every visit starts near the same positive trajectory state. The sign
relations hold throughout the word and hence on every subsequent visit.
First compare each return with the initial visit to prove containment.
Then compare arbitrary pairs of visits to prove convergence.
-/
namespace AdaBoost.Grid
open Extras GlobalPrefix

variable {n : ℕ} {X : Array ℕ} {w : ℕ → R n} {j : ℕ → Cols X}
  {d : Hint n} {s : Seed n} {a : ℕ}

theorem Matched.preserve {z : R n}
    (m : Matched d.H w j a d.word) (tr : Trajectory (matrix n X) w j)
    (pos : ∀ t, Positive (w t)) (ok : chartOK d.H d.A s.v d.r s.δ = true)
    (hc : d.word.all (fun k => compatible d.H d.A (bad k)) = true)
    (h : LogInvariant d.H d.A z (restrict d.H (w a))) :
    LogInvariant d.H d.A z (restrict d.H (w (a+d.word.length))) := by
  suffices ∀ t ≤ d.word.length, LogInvariant d.H d.A z (restrict d.H (w (a+t))) from
    this _ le_rfl
  intro t ht
  induction t with
  | zero => exact h
  | succ t ih =>
    have ht' : t < d.word.length := ht
    have cmp := List.all_eq_true.mp hc d.word[t] (List.getElem_mem _)
    rw [Nat.add_succ,tr.step]
    refine (ih ht'.le).step ok cmp ?_ (signs _ _) (tr.regular _) (pos _)
    intro i hi
    simp only [matrix,m.agree t ht' i hi]

private theorem cycle_of_return {f : Frame n} {A : Block n}
    (tr : Trajectory (matrix n X) w j) (pos : ∀ t, Positive (w t))
    (near : NearSeed d.H s (w a))
    (hs : 0 < d.word.length) (hb : 0 ≤ s.b) (ht : d.r + s.δ ≤ d.T)
    (ok : chartOK d.H d.A s.v d.r s.δ = true)
    (hc : d.word.all (fun k => compatible d.H d.A (bad k)) = true)
    (traceOK : trace (params X d s) d.word (init s.v) = some f)
    (done : joined f.stack = some A)
    (hq₀ : 0 ≤ rate d.H f.B) (hq₁ : rate d.H f.B < S)
    (close : closes A (chart d.A s.v d.r s.δ) s.v f.v d.r s.δ) : FiniteCycle w := by
  let q := val (rate d.H f.B)
  let l := chart d.A s.v d.r s.δ
  let t (k : ℕ) := a + k*d.word.length
  let u (k : ℕ) := restrict d.H (w (t k))
  let z := restrict d.H (w a)
  let good (k : ℕ) := ‖u k - z‖ ≤ val d.r ∧ Small d.H (w (t k)) (val s.b * q^k) ∧
    LogInvariant d.H d.A z (u k)
  have hq : 0 ≤ q := val_nonneg.mpr hq₀
  have hq' : q < 1 := by simpa only [val_S] using val_lt.mpr hq₁
  have hqpow (k : ℕ) : q^k ≤ 1 := pow_le_one₀ hq hq'.le
  have hr : 0 ≤ val d.r := by
    unfold chartOK at ok
    exact val_nonneg.mpr (of_decide_eq_true ok).1
  have initial : good 0 := by
    simp only [good,u,t,Nat.zero_mul,Nat.add_zero,pow_zero,mul_one]
    exact ⟨by simpa only [z,sub_self,norm_zero] using hr,near.small,LogInvariant.refl _ _ _⟩
  have width (k : ℕ) (hk : good k) : ‖u k - vec s.v‖ ≤ val (d.r+s.δ) := by
    rw [val_add]
    exact (norm_sub_le_norm_sub_add_norm_sub _ z _).trans (add_le_add hk.1 near.near)
  have plus (k : ℕ) : t (k+1) = t k + d.word.length := by
    simp only [t,Nat.add_mul,one_mul,Nat.add_assoc]
  have positive (k : ℕ) (i : Fin n) (hi : d.H i = true) : 0 < u k i := by
    simpa only [u,restrict,hi,↓reduceIte] using pos (t k) i
  have pair (i k : ℕ) (hi : good i) (hk : good k) :
      Rel A (u i - vec s.v) (u (i+1) - vec f.v) 1 ∧
      Rel (comp A l) (u i - u k) (u (i+1) - u (k+1)) (q^i + q^k) ∧
      Covered d.H f.B (w (t (i+1))) (val s.b * q^i) ∧ Matched d.H w j (t i) d.word := by
    obtain ⟨c,p,b,m⟩ := trace_sound (p := params X d s) (a := t i) (b := t k)
      (α := q^i) (β := q^k) (v₀ := s.v) tr hb ht (width i hi) (width k hk)
      (pow_nonneg hq _) (hqpow i) (pow_nonneg hq _) (hqpow k)
      hi.2.1 hk.2.1 traceOK done
    have rel := chart_rel ok near.near hi.1 hk.1 (positive i) (positive k)
      hi.2.2 hk.2.2 (q^i + q^k)
    simp only [u,plus]
    exact ⟨c,rel.follow p (by positivity),b,m⟩
  have center : Rel A (z - vec s.v) (u (0+1) - vec f.v) 1 := by
    simpa only [z,u,t,Nat.zero_mul,Nat.add_zero] using (pair 0 0 initial initial).1
  have inv (k : ℕ) : good k := by
    induction k with
    | zero => exact initial
    | succ k ih =>
      obtain ⟨_,hxy,hbox,matchWord⟩ := pair k 0 ih initial
      have u0 : u 0 = z := by simp only [u,z,t,Nat.zero_mul,Nat.add_zero]
      rw [u0,pow_zero] at hxy
      refine ⟨close_bound close near.near center hxy ih.1 rfl (hqpow k),?_,?_⟩
      · have small := small_of_covered hbox (mul_nonneg (val_nonneg.mpr hb) (pow_nonneg hq _))
        rw [pow_succ,← mul_assoc,mul_comm (val s.b * q^k)]
        exact small
      · unfold u
        rw [plus]
        exact matchWord.preserve tr pos ok hc ih.2.2
  have ce : (comp A l).add = A.add := by simp [comp,l,chart,inc]
  have hL : val (gain (comp A l)) < 1 := by
    simpa only [val_S] using val_lt.mpr close.2.2.1
  refine finiteCycle_of_matched (r := val d.r) (B := val s.b) tr a d.word d.H hs
    (val_nonneg.mpr close.2.1) hL hq hq' (val_nonneg.mpr close.1) ?_ ?_
    (fun i => (inv i).2.1) (fun i => (pair i i (inv i) (inv i)).2.2.2)
  · intro i k
    rw [two_mul]
    exact (norm_sub_le_norm_sub_add_norm_sub (u i) z (u k)).trans
      (add_le_add (inv i).1 (by rw [norm_sub_rev]; exact (inv k).1))
  · intro i k
    have h := (pair i k (inv i) (inv k)).2.1.norm
    rw [ce] at h
    exact h

theorem cycle_of_checked (tr : Trajectory (matrix n X) w j) (pos : ∀ t, Positive (w t))
    (near : NearSeed d.H s (w a)) (ok : checkReturn X d s = true) : FiniteCycle w := by
  unfold checkReturn at ok
  simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨hs,hb,ht⟩,ho⟩,hc⟩,h⟩ := ok
  split at h
  · contradiction
  · rename_i f hf
    split at h
    · contradiction
    · rename_i A hA
      obtain ⟨hq,hq',hclose⟩ := of_decide_eq_true h
      exact cycle_of_return tr pos near hs hb ht ho hc hf hA hq hq' hclose

end AdaBoost.Grid
