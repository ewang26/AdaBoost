import Minimum.GlobalMatched

/-! Converting an endpoint box to a grid center and two error bounds. -/
namespace AdaBoost.Grid
open Extras GlobalPrefix GlobalConvergence.Propagation
variable {n : ℕ}

structure Seed (n : ℕ) where
  v : V n
  δ : ℤ
  b : ℤ

def seed (H : Mask n) (p : Box n) : Seed n :=
  let v : V n := tab fun i => if H i then lo ((p.lo[i.val]:ℚ)/p.S) else 0
  let U := fun i : Fin n => hi ((p.hi[i.val]:ℚ)/p.S)
  ⟨v, big (fun i => if H i then U i - v[i.val] else 0),
      big (fun i => if H i then 0 else U i)⟩

structure NearSeed (H : Mask n) (s : Seed n) (x : R n) : Prop where
  near : ‖restrict H x - vec s.v‖ ≤ val s.δ
  small : Small H x (val s.b)

theorem seed_δ_nonneg (H : Mask n) (p : Box n) : 0 ≤ (seed H p).δ := big_nonneg _
theorem seed_b_nonneg (H : Mask n) (p : Box n) : 0 ≤ (seed H p).b := big_nonneg _

theorem seed_nonneg (H : Mask n) (p : Box n) (i : Fin n) : 0 ≤ (seed H p).v[i.val] := by
  have hs : (0:ℚ) ≤ S := by unfold S; norm_num
  simp only [seed,tab,Vector.getElem_ofFn]
  split
  · exact Int.floor_nonneg.mpr (mul_nonneg hs (by positivity))
  · exact le_rfl

theorem seed_sound (H : Mask n) {p : Box n} {x : R n} (hc : Contains p x) :
    NearSeed H (seed H p) x := by
  have hp : 0 < (p.S:ℝ) := by exact_mod_cast hc.1
  have lower (i : Fin n) : val (lo ((p.lo[i.val]:ℚ)/p.S)) ≤ x i := by
    rw [val_lo]
    push_cast
    apply le_trans _ ((div_le_iff₀ hp).mpr (by simpa [mul_comm] using (hc.2 i).1) :
      (p.lo[i.val]:ℝ)/p.S ≤ x i)
    exact (div_le_iff₀ spos).mpr (by rw [mul_comm]; exact Int.floor_le _)
  have upper (i : Fin n) : x i ≤ val (hi ((p.hi[i.val]:ℚ)/p.S)) := by
    rw [val_hi]
    push_cast
    exact ((le_div_iff₀ hp).mpr (by simpa [mul_comm] using (hc.2 i).2)).trans (le_up spos _)
  constructor
  · have hδ := val_nonneg.mpr (seed_δ_nonneg H p)
    apply (pi_norm_le_iff_of_nonneg hδ).mpr
    intro i
    rw [Pi.sub_apply,Real.norm_eq_abs]
    by_cases hm : H i = true
    · have h := val_le.mpr (le_big (fun j : Fin n =>
        if H j then hi ((p.hi[j.val]:ℚ)/p.S) - (seed H p).v[j.val] else 0) i)
      rw [ite_eq_left hm,val_sub] at h
      have low : vec (seed H p).v i ≤ x i := by
        simpa only [vec,seed,tab,Vector.getElem_ofFn,hm,ite_true] using lower i
      rw [restrict,ite_eq_left hm,abs_of_nonneg (sub_nonneg.mpr low)]
      exact (sub_le_sub (upper i) le_rfl).trans h
    · simpa [restrict,vec,seed,tab,hm] using hδ
  · intro i hm
    have h := val_le.mpr (le_big (fun j : Fin n =>
      if H j then 0 else hi ((p.hi[j.val]:ℚ)/p.S)) i)
    rw [ite_eq_right (by simp [hm])] at h
    exact (upper i).trans h

end AdaBoost.Grid
