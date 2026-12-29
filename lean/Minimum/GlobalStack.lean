import Minimum.GlobalGrid

/-! Balanced products for error estimates, with a parameter d for
distinguishing center rounding (d = 1) from differences of two orbits. -/
namespace AdaBoost.Grid
open GlobalConvergence.Propagation
variable {n : ℕ}

structure Rel (a : Block n) (u v : R n) (d : ℝ) : Prop where
  err : 0 ≤ a.err
  bound : ‖v - op a.A u‖ ≤ val a.err * ‖u‖ + val a.add * d

def gain (a : Block n) : ℤ := mag a.A + a.err
def spread (a : Block n) (r : ℤ) := inc (gain a) r + a.add
variable {a b : Block n} {u v w : R n} {d : ℝ}

theorem Rel.gain_nn (h : Rel a u v d) : 0 ≤ gain a :=
  add_nonneg (big_nonneg _) h.err

theorem Rel.norm (h : Rel a u v d) :
    ‖v‖ ≤ val (gain a) * ‖u‖ + val a.add * d := by
  rw [gain,val_add]
  exact radius_bound (op_bound _) h.bound

theorem Rel.spread (h : Rel a u v 1) {r : ℤ} (hu : ‖u‖ ≤ val r) :
    ‖v‖ ≤ val (Grid.spread a r) := by
  rw [Grid.spread,val_add]
  refine h.norm.trans ?_
  rw [mul_one]
  exact add_le_add ((mul_le_mul_of_nonneg_left hu (val_nonneg.mpr h.gain_nn)).trans
    (mul_le_inc _ _)) le_rfl

theorem Rel.follow (h : Rel a u v d) (g : Rel b v w d) (hd : 0 ≤ d) :
    Rel (comp b a) u w d := by
  refine ⟨add_nonneg (add_nonneg (inc_nonneg g.err h.gain_nn)
    (inc_nonneg (big_nonneg _) h.err)) (Int.natCast_nonneg _),?_⟩
  have z := compose (op_bound a.A) (op_bound b.A)
    (rounding_bound (A := (op b.A).comp (op a.A)) (P := op (prod b.A a.A))
      spos (op_prod b.A a.A)) (val_nonneg.mpr g.err) h.bound g.bound
  refine z.trans ?_
  simp only [comp,val_add,Fintype.card_fin]
  rw [← mul_assoc, ← add_mul]
  apply add_le_add
  · apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
    refine add_le_add (add_le_add ?_ (mul_le_inc _ _)) ?_
    · rw [← val_add]; exact mul_le_inc _ _
    · simp [val,div_eq_mul_inv]
  · apply mul_le_mul_of_nonneg_right _ hd
    rw [← val_add]
    exact add_le_add le_rfl (mul_le_inc _ _)

abbrev Stack (n : ℕ) := List (ℕ × Block n)
def push (k : ℕ) (b : Block n) : Stack n → Stack n
  | [] => [(k,b)]
  | (l,a)::xs => if k = l then push (k+1) (comp b a) xs else (k,b)::(l,a)::xs

def reduce (b : Block n) : Stack n → Block n
  | [] => b
  | (_,a)::xs => reduce (comp b a) xs

def joined : Stack n → Option (Block n)
  | [] => none
  | (_,b)::xs => some (reduce b xs)

inductive Chain (d : ℝ) (u : R n) : Stack n → R n → Prop
  | nil : Chain d u [] u
  | cons {a v w k s} : Chain d u s v → Rel a v w d → Chain d u ((k,a)::s) w

theorem Chain.extend {s : Stack n} (h : Chain d u s v) (g : Rel b v w d)
    (hd : 0 ≤ d) (k : ℕ) : Chain d u (push k b s) w := by
  induction h generalizing b k with
  | nil => exact .cons .nil g
  | @cons a x y l s prev f ih =>
    rw [push]
    split
    · exact ih (f.follow g hd) _
    · exact .cons (.cons prev f) g

theorem Chain.reduce {s : Stack n} (h : Chain d u s v) (g : Rel b v w d)
    (hd : 0 ≤ d) : Rel (Grid.reduce b s) u w d := by
  induction h generalizing b with
  | nil => exact g
  | cons prev f ih => exact ih (f.follow g hd)

theorem Chain.join {s : Stack n} (h : Chain d u s v) (hd : 0 ≤ d)
    (hs : joined s = some a) : Rel a u v d := by
  cases h with
  | nil => contradiction
  | cons prev f =>
    cases Option.some.inj hs
    exact prev.reduce f hd

end AdaBoost.Grid
