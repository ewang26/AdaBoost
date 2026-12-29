import AdaBoost.Product

namespace AdaBoost.GlobalReduction.Gadget

def Preferred (M : Fin 4 → Fin 4 → ℝ) (w : ℕ → Fin 4 → ℝ) (j : ℕ → Fin 4) : Prop :=
  ∀ t k, Maximizing M (w t) k → (j t).val ≤ k.val

theorem first_order :
    ∃ w j, w 0 = uniform (Fin 4) ∧ Trajectory LA w j ∧ Preferred LA w j := by
  classical
  have top (v : Fin 4 → ℝ) :
      ∃ k, Maximizing LA v k ∧ ∀ a, Maximizing LA v a → k.val ≤ a.val := by
    let S := Finset.univ.filter (Maximizing LA v)
    obtain ⟨k,_,hk⟩ := Finset.exists_max_image Finset.univ (edge LA v) Finset.univ_nonempty
    have hS : S.Nonempty :=
      ⟨k, Finset.mem_filter.mpr ⟨Finset.mem_univ _,fun i => hk i (Finset.mem_univ _)⟩⟩
    obtain ⟨a,ha,h⟩ := Finset.exists_min_image S Fin.val hS
    exact ⟨a, (Finset.mem_filter.mp ha).2,
      fun i hi => h i (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hi⟩)⟩
  choose f hf using top
  let w (t : ℕ) : Fin 4 → ℝ := Nat.rec (uniform (Fin 4)) (fun _ v => update LA v (f v)) t
  let j (t : ℕ) := f (w t)
  have hs (t : ℕ) : w (t+1) = update LA (w t) (j t) := rfl
  have hd (t : ℕ) : Distribution (w t) ∧ Positive (w t) := by
    induction t with
    | zero => exact ⟨uniform_distribution, uniform_positive⟩
    | succ t ih =>
      have hr : Regular LA (w t) (j t) :=
        regular_of_positive signMatrix_LA mixedColumns_LA ih.1 ih.2
      rw [hs t]
      exact ⟨update_distribution signMatrix_LA hr ih.1, update_positive signMatrix_LA hr ih.2⟩
  exact ⟨w,j,rfl,⟨fun t => (hd t).1, fun t => (hf _).1,
    fun t => regular_of_positive signMatrix_LA mixedColumns_LA (hd t).1 (hd t).2,hs⟩,
    fun t => (hf _).2⟩

variable {w : ℕ → Fin 4 → ℝ} {j : ℕ → Fin 4}

theorem forced (tr : Trajectory LA w j) (pr : Preferred LA w j)
    {t : ℕ} {v v' : Fin 4 → ℝ} (hv : w t = v) (k : Fin 4)
    (hm : ∀ a, edge LA v a ≤ edge LA v k)
    (ht : ∀ a, a.val < k.val → edge LA v a < edge LA v k)
    (hs : update LA v k = v') : w (t+1) = v' := by
  have ha : Maximizing LA (w t) k := by rw [hv]; exact hm
  have hle := pr t k ha
  have hge : k.val ≤ (j t).val := by
    by_contra! hh
    have h := tr.maximizing t k
    rw [hv] at h
    exact (ht (j t) hh).not_ge h
  rw [tr.step t, hv, Fin.ext (le_antisymm hle hge), hs]

set_option maxHeartbeats 2000000 in
theorem first_four (tr : Trajectory LA w j) (pr : Preferred LA w j)
    (h0 : w 0 = uniform (Fin 4)) : w 4 = ![1/6, 5/14, 1/3, 1/7] := by
  have h1 : w 1 = ![1/6, 1/2, 1/6, 1/6] := by
    refine forced tr pr h0 0 ?_ ?_ ?_
    · intro a; fin_cases a <;> norm_num [edge, LA, uniform, Fin.sum_univ_succ]
    · intro a ha; omega
    · funext i; fin_cases i <;> norm_num [update, edge, LA, uniform, Fin.sum_univ_succ]
  have h2 : w 2 = ![1/8, 3/8, 1/4, 1/4] := by
    refine forced tr pr h1 1 ?_ ?_ ?_
    · intro a; fin_cases a <;> norm_num [edge, LA, Fin.sum_univ_succ]
    · intro a ha
      have he : a = 0 := Fin.ext (by change a.val < 1 at ha; change a.val = 0; omega)
      rw [he]
      norm_num [edge, LA, Fin.sum_univ_succ]
    · funext i; fin_cases i <;> norm_num [update, edge, LA, Fin.sum_univ_succ]
  have h3 : w 3 = ![1/10, 1/2, 1/5, 1/5] := by
    refine forced tr pr h2 0 ?_ ?_ ?_
    · intro a; fin_cases a <;> norm_num [edge, LA, Fin.sum_univ_succ]
    · intro a ha; omega
    · funext i; fin_cases i <;> norm_num [update, edge, LA, Fin.sum_univ_succ]
  refine forced tr pr h3 2 ?_ ?_ ?_
  · intro a; fin_cases a <;> norm_num [edge, LA, Fin.sum_univ_succ]
  · intro a ha
    have he : a = 0 ∨ a = 1 := by
      have hh : a.val = 0 ∨ a.val = 1 := by change a.val < 2 at ha; omega
      exact hh.imp (fun h => Fin.ext h) (fun h => Fin.ext h)
    rcases he with rfl | rfl <;> norm_num [edge, LA, Fin.sum_univ_succ]
  · funext i; fin_cases i <;> norm_num [update, edge, LA, Fin.sum_univ_succ]

end AdaBoost.GlobalReduction.Gadget
