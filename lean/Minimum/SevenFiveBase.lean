import Minimum.SevenAffine
import Minimum.SevenRegion

/-! One orientation suffices for both bursts. Besides the seven common
columns the tests include X and its image under the row exchange. -/
namespace AdaBoost.Seven
open AdaBoost.Seven.Dyad
theorem orient_dist {w : State} (b : Bool) (hd : Distribution w) :
    Distribution (orient b w) := by
  refine ⟨fun i => hd.1 _,?_⟩
  refine Eq.trans ?_ hd.2
  cases b <;> norm_num [orient,perm,Fin.sum_univ_succ]
  ring

theorem orient_edge {w : State} (b : Bool) (he : edge matrix w 0 = 0) :
    edge matrix (orient b w) 0 = 0 := by
  refine Eq.trans ?_ he
  cases b <;> norm_num [orient,perm,edge,matrix,Fin.sum_univ_succ]
  ring

theorem orient_pos {w : State} (b : Bool) (hp : Positive w) : Positive (orient b w) :=
  fun _ => hp _

namespace Five

def masks : Fin 9 → ℕ := ![101,88,67,14,21,40,18,52,98]
def missed (c : Fin 9) (i : Fin 7) := (masks c).testBit i.val

def group (p : Forms) (c : Fin 9) (s : Bool) : Form :=
  (List.finRange 7).foldl (fun z i => z + if missed c i == s then p i else 0) 0

def guard (p : Forms) (c : Fin 9) (dual : Bool) : Bool :=
  let x := group p c true
  (List.finRange 9).all fun k =>
    let y := group p k true
    (decide (c = k) || (dual && decide (k = 3)) || gt (y-x).range 0 1) &&
      lt (y+x).range 1 1

structure Frame where
  ok : Bool
  out : Forms
  growth : D

def start (p : Forms) : Frame := ⟨true,p,1⟩

def freeze (p : Form) : Form :=
  let a := Vector.ofFn p.a
  ⟨p.c, fun i => a[i.val]⟩

theorem freeze_eq (p : Form) : freeze p = p := by simp [freeze]

def step (f : Frame) (c : Fin 9) (skip : Bool := false) : Frame :=
  let m := group f.out c true
  let r := group f.out c false
  let a := m + m
  let b := r + r
  let next := Vector.ofFn (fun i : Fin 7 => freeze (f.out i / (if missed c i then a else b)))
  ⟨f.ok && (skip || guard f.out c false),fun i => next[i.val],
   f.growth / (if missed c 6 then a else b).range⟩

def run (skip : Bool) (p : Forms) : Frame :=
  step (step (step (step (step (start p) 1 skip) 2) 5) 6) 0

end Five

def first (p : Forms) : Bool := Five.guard p 1 true

def five (skip : Bool) (p : Forms) : Bool × Forms :=
  let f := Five.run skip p
  (f.ok && gt f.growth 3 2, f.out)

end AdaBoost.Seven
