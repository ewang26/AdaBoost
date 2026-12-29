import Minimum.GlobalGrid

/-! The core retains the active examples. Each group shares a column sign. -/
namespace AdaBoost.Grid
variable {n : ℕ}

def G (H c : Fin n → Bool) (b : Bool) : Finset (Fin n) :=
  Finset.univ.filter fun i => H i = true ∧ c i = b

@[simp] theorem mem_G {H c : Fin n → Bool} {b : Bool} {i : Fin n} :
    i ∈ G H c b ↔ H i = true ∧ c i = b := by simp [G]

def group (v : V n) (H c : Fin n → Bool) (b : Bool) : ℤ :=
  total fun i => if H i = true ∧ c i = b then v[i.val] else 0

theorem group_val (v : V n) (H c : Fin n → Bool) (b : Bool) :
    val (group v H c b) = ∑ i ∈ G H c b, vec v i := by
  rw [group,val_total,G,Finset.sum_filter]
  refine Finset.sum_congr rfl fun i _ => ?_
  split <;> simp [vec]

theorem val_group (v : V n) (H c : Fin n → Bool) (b : Bool) :
    val (group v H c b) = ∑ i ∈ G H c b, vec v i := group_val v H c b

noncomputable def F (H c : Fin n → Bool) (x : R n) : R n :=
  fun i => if H i then x i / (2 * ∑ j ∈ G H c (c i), x j) else 0
end AdaBoost.Grid
