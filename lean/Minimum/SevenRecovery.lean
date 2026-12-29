import Minimum.SevenRecoverBase
import Minimum.SevenChartProof
import Minimum.SevenFive

/-!
# Returning to the tube after the active word changes

The rescaling below chooses five new noise variables. The first three
cover the linear deviations in the rotated coordinates. The last two
cover the deviations of the auxiliary weights. A change of coordinates
followed by its inverse recovers the original deviations exactly.
-/
namespace AdaBoost.Seven
open AdaBoost.Seven.Dyad

namespace Recenter
variable {u : Noise} {x : ℝ}

private theorem normalize {a : D} (h : Has a x) :
    ∃ t r : ℝ, (-1 ≤ t ∧ t ≤ 1) ∧ Has (radial a) r ∧ x = r*t := by
  by_cases ok : a.ok = true
  · let d := max (-a.lo) a.hi
    let r := (d:ℝ) / S
    have he : r*S = (d:ℝ) := div_mul_cancel₀ _ s_pos.ne'
    have hr : Has (radial a) r := fun _ => ⟨he.ge,he.le⟩
    have hb : |x| ≤ r := by
      rw [show r = (d:ℝ)/S by rfl,le_div_iff₀ s_pos,← abs_of_pos s_pos,← abs_mul]
      rw [abs_le]
      have hm : -(a.lo:ℝ) ≤ d := by exact_mod_cast (le_max_left (-a.lo) a.hi)
      have hp : (a.hi:ℝ) ≤ d := by exact_mod_cast (le_max_right (-a.lo) a.hi)
      exact ⟨(neg_le.mp hm).trans (h ok).1,(h ok).2.trans hp⟩
    rcases (abs_nonneg x).trans hb |>.eq_or_lt with hz|hp
    · have hx : x = 0 := abs_nonpos_iff.mp (hz ▸ hb)
      exact ⟨0,r,by norm_num,hr,by simp [hx]⟩
    · refine ⟨x/r,r,?_,hr,(mul_div_cancel₀ x hp.ne').symm⟩
      rw [← abs_le,abs_div,abs_of_pos hp,div_le_iff₀ hp,one_mul]
      exact hb
  · exact ⟨1,x,by norm_num,fun e => (ok e).elim,by simp⟩

private theorem residual {p : Form} (h : Fits u p x) :
    ∃ c, Has p.c c ∧ Fits u (linear p) (x-c) := by
  obtain ⟨c,a,hc,ha,e⟩ := h
  exact ⟨c,hc,0,a,zero_has,ha,by rw [e,add_sub_cancel_left,zero_add]⟩

private theorem axes_fits {p : Fin 5 → Form} {v : Noise}
    (h : ∀ i, Fits u (p i) (v i)) (hu : UnitNoise u) :
    ∃ a : Noise, UnitNoise a ∧ ∀ i, Fits a (axes p i) (v i) := by
  choose t r ht hr eq using fun i => normalize ((h i).range hu)
  refine ⟨t,ht,fun i => ?_⟩
  simp only [axes,Vector.getElem_ofFn,Fin.eta]
  rw [eq i]
  simpa only [zero_add] using (fits_axis (u:=t) zero_has (hr i) i)

private theorem stable_fits {p : Fin 5 → Form} {v : Noise}
    (h : ∀ i, Fits u (p i) (v i)) :
    ∀ i, Fits u (stable p i) (stable v i) := by
  intro i
  fin_cases i
  · exact h 0
  · exact h 1
  · exact h 2

private theorem combine_fits {p : Fin 3 → Form} {v : Fin 3 → ℝ} {q : Fin 5 → Form} {w : Noise}
    (h : ∀ i, Fits u (p i) (v i)) (g : ∀ i, Fits u (q i) (w i)) :
    ∀ i, Fits u (combine p q i) (combine v w i) := by
  intro i
  fin_cases i
  · exact h 0
  · exact h 1
  · exact h 2
  · exact g 3
  · exact g 4

private theorem inverse {v : Noise} :
    let z := combine (changeR (stable v)) v
    combine (unchangeR (stable z)) z = v := by
  have e (a : Fin 3 → ℝ) : stable (combine a v) = a := by
    funext i
    fin_cases i <;> rfl
  dsimp only
  rw [e,unchange_change]
  funext i
  fin_cases i <;> rfl

private theorem shifted_fits {p : Fin 5 → Form} {v : Noise}
    (h : ∀ i, Fits u (p i) (v i)) (hu : UnitNoise u) :
    ∃ a : Noise, UnitNoise a ∧ ∀ i, Fits a (shifted p i) (v i) := by
  choose c hc hr using fun i => residual (h i)
  have hd : ∀ i, Fits u (deviations p i)
      (combine (changeR (stable (v-c))) (v-c) i) :=
    combine_fits (change_fits (stable_fits hr) hu) hr
  obtain ⟨a,ha,hf⟩ := axes_fits hd hu
  have hg := combine_fits (unchange_fits (stable_fits hf) ha) hf
  rw [inverse] at hg
  refine ⟨a,ha,fun i => ?_⟩
  simpa only [Pi.sub_apply,add_sub_cancel,shifted] using
    (fits_const (hc i)).add (hg i)

private theorem select_fits {p : Forms} {v : State} (h : ∀ i, Fits u (p i) (v i)) :
    ∀ i, Fits u (select p i) (select v i) := by
  intro i
  fin_cases i
  · exact h 0
  · exact h 1
  · exact h 3
  · exact h 2
  · exact h 6

end Recenter

open Recenter
variable {p : Forms} {x : State} {n : ℕ}

/-- Replacing the five shared noises at a balanced state by independent
ones in the rotated basis preserves containment of the actual state. -/
theorem compress_sound (hp : Covers p x) (hd : Distribution x) (hz : edge matrix x 0 = 0) :
    Covers (compress p) x := by
  obtain ⟨u,hu,hf⟩ := hp
  obtain ⟨a,ha,h⟩ := shifted_fits (select_fits hf) hu
  exact ⟨a,ha,assemble_fits h hd hz⟩

theorem recovery_lower (hp : Covers p x) (ok : recovery (n+1) p = true) :
    (1:ℝ)/100 < x 1 := by
  rw [recovery] at ok
  simp only [Bool.and_eq_true] at ok
  obtain ⟨u,hu,hf⟩ := hp
  have e := ok.1.1
  simp only [gt,Bool.and_eq_true,decide_eq_true_eq] at e
  have lt : (1:ℝ)*S < 100*(p 1).range.lo := by exact_mod_cast e.2
  have h := ((hf 1).range hu e.1).1
  apply lt_of_mul_lt_mul_right _ s_pos.le
  linarith

/-- The current call checks one ordinary burst, then recurses on the
next center, with no extra rounding at the final endpoint. -/
theorem recovery_next (ok : recovery (n+1) p = true) :
    (five false p).1 = true ∧ ∃ q : Forms, recovery n q = true ∧
      ∀ y, Covers (five false p).2 y → Distribution y → edge matrix y 0 = 0 → Covers q y := by
  rw [recovery] at ok
  simp only [Bool.and_eq_true] at ok
  rw [pack_eq] at ok
  refine ⟨ok.1.2,_,ok.2,?_⟩
  intro y hy hd hz
  split
  · exact hy
  · exact compress_sound hy hd hz

theorem recovery_step {w : ℕ → State} {j : ℕ → Choice} {t : ℕ} {b : Bool}
    (tr : Run w j) (hp : Covers p (orient b (w t))) (ok : recovery (n+1) p = true) :
    ∃ q : Forms, Covers q (orient b (w (t+5))) ∧ recovery n q = true ∧
      (∀ k (hk : k < (burst b).length), j (t+k) = .inl (burst b)[k]) ∧
      (3/2:ℝ)*w t (row b) ≤ w (t+5) (row b) ∧ edge matrix (w (t+5)) 0 = 0 := by
  obtain ⟨win,q,hq,keep⟩ := recovery_next ok
  obtain ⟨hy,hj,hg,hz⟩ := five_sound tr hp win (by simp)
  exact ⟨q,keep _ hy (orient_dist b (tr.dist _)) (orient_edge b hz),hq,hj,hg,hz⟩

end AdaBoost.Seven
