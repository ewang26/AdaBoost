import Minimum.GlobalProgram

/-!
# One step of the return trace

A comparison with the rounded center pays one mesh unit. When comparing
two trajectories the center cancels, and only the two perturbations remain.
-/
namespace AdaBoost.Grid
open Extras GlobalConvergence.Propagation
variable {n : ℕ} {p : Params n} {f : Frame n} {c : Mask n}
  {x x' y y' : R n} {α β : ℝ}

private theorem nat_scale (n : ℕ) (T : ℤ) :
    val ((n:ℤ)*T) = (n:ℝ)*val T := by simp [val,mul_div_assoc]

theorem allowed.mass (ok : allowed p f c) (s : Bool) :
    (n:ℝ) * val p.T < val (group f.v p.H c s) := by
  rw [← nat_scale]
  exact val_lt.mpr (ok.2.2.1 s)

theorem local_floor (ok : allowed p f c) (hx : ‖restrict p.H x - vec f.v‖ ≤ val p.T)
    (s : Bool) : val 1 ≤ ∑ i ∈ G p.H c s, x i := by
  have eq : ∑ i ∈ G p.H c s, restrict p.H x i = ∑ i ∈ G p.H c s, x i :=
    Finset.sum_congr rfl fun i hi => by simp [restrict,(mem_G.mp hi).1]
  have hmass := ok.2.2.1 s
  have hn := val_le.mpr (show (n:ℤ)*p.T + 1 ≤ group f.v p.H c s by omega)
  rw [val_add,nat_scale,group_val] at hn
  have hc : ((G p.H c s).card:ℝ) ≤ n := by
    exact_mod_cast (show (G p.H c s).card ≤ n by simpa using Finset.card_le_univ (G p.H c s))
  have h := (group_mass_bound (G p.H c s) (restrict p.H x) (vec f.v)).trans
    (mul_le_mul hc hx (norm_nonneg _) (Nat.cast_nonneg _))
  rw [eq] at h
  linarith only [(abs_le.mp h).1,hn]

private theorem compare (ok : allowed p f c) {d : ℝ}
    (hx : ‖x - vec f.v‖ ≤ val p.T) (hy : ‖y - vec f.v‖ ≤ val p.T)
    (he : ‖x' - F p.H c x‖ + ‖y' - F p.H c y‖ ≤ val (block p f c).add * d) :
    Rel (block p f c) (x-y) (x'-y') d := by
  refine ⟨calc_err_nonneg _ _ _ _,?_⟩
  let L := op (block p f c).A (x-y)
  have h := calc_error ok.2.1 ok.mass hy hx
  rw [show x'-y'-L = (F p.H c x - F p.H c y - L) +
      ((x' - F p.H c x) - (y' - F p.H c y)) by abel]
  exact (norm_add_le _ _).trans (add_le_add h ((norm_sub_le _ _).trans he))

theorem local_center (ok : allowed p f c) (hb : 0 ≤ p.b) (ha : α ≤ 1)
    (hx : ‖x - vec f.v‖ ≤ val p.T)
    (hj : ‖x' - F p.H c x‖ ≤ val (charge p f c) * (val p.b * α)) :
    Rel (block p f c) (x - vec f.v) (x' - vec (next p f c).v) 1 := by
  apply compare ok hx
  · simpa only [sub_self,norm_zero] using ((norm_nonneg _).trans hx : 0 ≤ val p.T)
  have hz : ‖vec (next p f c).v - F p.H c (vec f.v)‖ ≤ val 1 := by
    rw [norm_sub_rev]
    exact calc_center f.v p.H c p.T
  have hc := val_nonneg.mpr ok.2.2.2.2.2
  have he := (mul_le_of_le_one_right (val_nonneg.mpr hb) ha)
  rw [block,mul_one]
  change _ ≤ val (1 + inc (charge p f c) p.b)
  rw [val_add,add_comm (val 1)]
  exact add_le_add (hj.trans ((mul_le_mul_of_nonneg_left he hc).trans (mul_le_inc _ _))) hz

theorem local_pair (ok : allowed p f c) (_hb : 0 ≤ p.b) (ha : 0 ≤ α) (hb' : 0 ≤ β)
    (hx : ‖x - vec f.v‖ ≤ val p.T) (hy : ‖y - vec f.v‖ ≤ val p.T)
    (hj : ‖x' - F p.H c x‖ ≤ val (charge p f c) * (val p.b * α))
    (hk : ‖y' - F p.H c y‖ ≤ val (charge p f c) * (val p.b * β)) :
    Rel (block p f c) (x - y) (x' - y') (α+β) := by
  apply compare ok hx hy
  refine (add_le_add hj hk).trans ?_
  rw [← mul_add,← mul_add,← mul_assoc]
  apply mul_le_mul_of_nonneg_right _ (add_nonneg ha hb')
  apply (mul_le_inc _ _).trans
  exact val_le.mpr (le_add_of_nonneg_left (by decide : (0:ℤ) ≤ 1))

end AdaBoost.Grid
