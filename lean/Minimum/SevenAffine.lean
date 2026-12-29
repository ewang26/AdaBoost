import Minimum.Dyad
import Minimum.SevenMatrix

/-! Five shared noise variables keep track of correlations during one return. -/
namespace AdaBoost.Seven
open AdaBoost.Seven.Dyad

def perm (b : Bool) : Fin 7 → Fin 7 := if b then id else ![0,4,6,3,1,5,2]
def orient (b : Bool) (x : State) : State := fun i => x (perm b i)

structure Form where
  c : D
  a : Fin 5 → D
abbrev Forms := Fin 7 → Form
abbrev Noise := Fin 5 → ℝ
def UnitNoise (u : Noise) := ∀ i, -1 ≤ u i ∧ u i ≤ 1
def Fits (u : Noise) (p : Form) (x : ℝ) := ∃ c : ℝ, ∃ a : Noise, Has p.c c ∧ (∀ i, Has (p.a i) (a i)) ∧ x = c + ∑ i, a i * u i
def Covers (p : Forms) (x : State) := ∃ u : Noise, UnitNoise u ∧ ∀ i, Fits u (p i) (x i)

namespace Form
def const (c : D) : Form := ⟨c, fun _ => 0⟩
def axis (c r : D) (i : Fin 5) : Form := ⟨c, fun j => if j = i then r else 0⟩
instance : Zero Form := ⟨const 0⟩
instance : One Form := ⟨const 1⟩
instance : Add Form := ⟨fun p q => ⟨p.c + q.c, fun i => p.a i + q.a i⟩⟩
instance : Neg Form := ⟨fun p => ⟨-p.c, fun i => -p.a i⟩⟩
instance : Sub Form := ⟨fun p q => p + -q⟩
def range (p : Form) : D :=
  let a := fun i => p.a i * raw (-1) 1 1
  p.c + (a 0 + (a 1 + (a 2 + (a 3 + (a 4 + 0)))))
instance : Mul Form := ⟨fun p q =>
  let r := p.range
  ⟨p.c*q.c, fun i => p.a i*q.c + r*q.a i⟩⟩
def bad : Form := const ⟨0,0,false⟩
def cache (f : Fin 5 → D) : Fin 5 → D :=
  let v := Vector.ofFn f
  fun i => v[i.val]
@[simp] theorem cache_eq (f : Fin 5 → D) : cache f = f := by
  funext i
  simp [cache]
def quotient (p q : Form) : Form :=
  let r := q.range
  let z := p.c/q.c
  if (inv q.c).ok && (inv r).ok then
    ⟨z, cache (fun i => (p.a i + -(z*q.a i))/r)⟩
  else bad
instance : Div Form := ⟨quotient⟩
end Form

variable {u : Noise} {p q' : Form} {x y : ℝ}
theorem fits_const {c : D} (h : Has c x) : Fits u (Form.const c) x :=
  ⟨x, fun _ => 0, h, fun _ => zero_has, by simp⟩
theorem fits_zero : Fits u 0 0 := fits_const zero_has
theorem fits_one : Fits u 1 1 := fits_const one_has
theorem fits_axis {c r : D} (hc : Has c x) (hr : Has r y) (i : Fin 5) :
    Fits u (Form.axis c r i) (x+y*u i) := by
  refine ⟨x,fun j => if j = i then y else 0,hc,?_,?_⟩
  · intro j
    simp only [Form.axis]
    split
    · exact hr
    · exact zero_has
  · simp [ite_mul]

theorem Fits.add (h : Fits u p x) (k : Fits u q' y) : Fits u (p+q') (x+y) := by
  obtain ⟨c,a,hc,ha,rfl⟩ := h
  obtain ⟨d,b,hd,hb,rfl⟩ := k
  refine ⟨c+d,fun i => a i + b i,hc.add hd,fun i => (ha i).add (hb i),?_⟩
  simp only [add_mul,Finset.sum_add_distrib]
  ring

theorem Fits.neg (h : Fits u p x) : Fits u (-p) (-x) := by
  obtain ⟨c,a,hc,ha,rfl⟩ := h
  exact ⟨-c,fun i => -a i,hc.neg,fun i => (ha i).neg,by simp [Finset.sum_neg_distrib,add_comm]⟩
theorem Fits.sub (h : Fits u p x) (k : Fits u q' y) : Fits u (p-q') (x-y) := by
  rw [sub_eq_add_neg]
  exact h.add k.neg

theorem Fits.range (h : Fits u p x) (hu : UnitNoise u) : Has p.range x := by
  obtain ⟨c,a,hc,ha,rfl⟩ := h
  have m (i : Fin 5) : Has (p.a i * raw (-1) 1 1) (a i*u i) :=
    (ha i).mul (raw_has (by simpa using hu i))
  simp only [Fin.sum_univ_succ, Finset.univ_eq_empty, Finset.sum_empty]
  exact hc.add ((m 0).add ((m 1).add ((m 2).add ((m 3).add ((m 4).add zero_has)))))

theorem Fits.mul (h : Fits u p x) (k : Fits u q' y) (hu : UnitNoise u) : Fits u (p*q') (x*y) := by
  have hx := h.range hu
  obtain ⟨c,a,hc,ha,xe⟩ := h
  obtain ⟨d,b,hd,hb,ye⟩ := k
  refine ⟨c*d,fun i => a i*d+x*b i,hc.mul hd,fun i => ((ha i).mul hd).add (hx.mul (hb i)),?_⟩
  simp only [add_mul,Finset.sum_add_distrib, mul_assoc, mul_left_comm _ d, ← Finset.mul_sum]
  rw [xe,ye]
  ring

private theorem inv_ne {v : D} {z : ℝ} (h : Has v z) (ho : (inv v).ok = true) : z ≠ 0 := by
  simp only [inv,Bool.and_eq_true,decide_eq_true_eq] at ho
  have hh := (h ho.1).1
  have hl : (0 : ℝ) < v.lo := by exact_mod_cast ho.2
  intro hz
  rw [hz,zero_mul] at hh
  exact hl.not_ge hh

theorem Fits.div (h : Fits u p x) (k : Fits u q' y) (hu : UnitNoise u) : Fits u (p/q') (x/y) := by
  have hy := k.range hu
  change Fits u (Form.quotient p q') _
  unfold Form.quotient
  dsimp only
  split
  · rename_i hok
    simp only [Form.cache_eq]
    obtain ⟨oc,or'⟩ := Bool.and_eq_true _ _ |>.mp hok
    obtain ⟨c,a,hc,ha,xe⟩ := h
    obtain ⟨d,b,hd,hb,ye⟩ := k
    have dn := inv_ne hd oc
    have yn := inv_ne hy or'
    refine ⟨c/d,fun i => (a i + -(c/d*b i))/y,hc.div hd,
      fun i => ((ha i).add (((hc.div hd).mul (hb i)).neg)).div hy,?_⟩
    simp only [div_mul_eq_mul_div, ← Finset.sum_div,add_mul, Finset.sum_add_distrib,
      neg_mul,Finset.sum_neg_distrib, mul_assoc, ← Finset.mul_sum]
    field_simp
    rw [xe,ye]
    ring
  · exact fits_const (by intro h; contradiction)
end AdaBoost.Seven
