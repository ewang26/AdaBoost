import Minimum.GlobalExtras
import Minimum.GlobalLocal
namespace AdaBoost.Grid
open Extras GlobalPrefix
variable {n : ℕ} {p : Params n} {f g : Frame n} {w : ℕ → R n} {a b : ℕ}
  {u v z : R n} {α β : ℝ} {s : List ℕ} {k : ℕ}

structure Track (p : Params n) (f : Frame n) (w : ℕ → R n) (a : ℕ) (u : R n) (α : ℝ) : Prop where
  nn : 0 ≤ α
  le : α ≤ 1
  start : ‖u‖ ≤ val p.width
  tube : ‖restrict p.H (w a) - vec f.v‖ ≤ val p.T
  box : Covered p.H f.B (w a) (val p.b * α)
  chain : Chain 1 u f.stack (restrict p.H (w a) - vec f.v)

theorem Track.first {v : V n} (ha : 0 ≤ α) (ha' : α ≤ 1)
    (hu : ‖restrict p.H (w a) - vec v‖ ≤ val p.width)
    (ht : p.width ≤ p.T) (hs : Small p.H (w a) (val p.b * α)) :
    Track p (init v) w a (restrict p.H (w a) - vec v) α := by
  refine ⟨ha,ha',hu,hu.trans (val_le.mpr ht),?_,.nil⟩
  exact ⟨_,List.mem_singleton.mpr rfl,fun i hi => by simpa [vec] using hs i hi⟩

variable {j : ℕ → Cols p.X}

theorem Track.one (h : Track p f w a u α) (tr : Trajectory (matrix n p.X) w j)
    (pb : 0 ≤ p.b) (ok : allowed p f (bad k))
    (ht : fitsTube p (next p f (bad k)) = true) :
    Track p (next p f (bad k)) w (a+1) u α ∧
    (∀ i, p.H i = true → bad p.X[(j a).val] i = bad k i) ∧
    ‖restrict p.H (w (a+1)) - F p.H (bad k) (restrict p.H (w a))‖ ≤
       val (charge p f (bad k)) * (val p.b * α) := by
  have hp := val_nonneg.mpr pb
  have hb : val (sumBox p.H f.B) * (val p.b * α) ≤ val p.T :=
    (mul_le_mul_of_nonneg_left (mul_le_of_le_one_right hp h.le)
      (val_nonneg.mpr ok.2.2.2.1)).trans
        ((mul_le_inc _ _).trans (val_le.mpr ok.2.2.2.2.1))
  obtain ⟨choice,box,err⟩ := Extras.step (tr.distribution a) (tr.maximizing a)
    (mul_nonneg hp h.nn) h.box h.tube hb ok.1
  rw [← tr.step] at box err
  have rel := local_center ok pb h.le h.tube err
  have ch : Chain 1 u (next p f (bad k)).stack
      (restrict p.H (w (a+1)) - vec (next p f (bad k)).v) :=
    h.chain.extend rel zero_le_one 0
  refine ⟨⟨h.nn,h.le,h.start,?_,box,ch⟩,choice,err⟩
  unfold fitsTube at ht
  split at ht
  · contradiction
  · rename_i a eq
    exact ((ch.join zero_le_one eq).spread h.start).trans (val_le.mpr (of_decide_eq_true ht))

theorem Matched.cons {X : Array ℕ} {j : ℕ → Cols X} {H : Mask n}
    (h : Matched H w j (a+1) s)
    (hc : ∀ i, H i = true → bad X[(j a).val] i = bad k i)
    (hm : ∀ t, val 1 ≤ ∑ i ∈ G H (bad k) t, w a i) : Matched H w j a (k::s) := by
  constructor
  · rintro (_|t) ht
    · exact hc
    · simpa only [Nat.add_assoc, Nat.add_comm 1 t,List.getElem_cons_succ] using
        h.agree t (by simpa using ht)
  · rintro (_|t) ht
    · exact hm
    · simpa only [Nat.add_assoc, Nat.add_comm 1 t,List.getElem_cons_succ] using
        h.floor t (by simpa using ht)

theorem trace_aux (tr : Trajectory (matrix n p.X) w j) (pb : 0 ≤ p.b)
    (x : Track p f w a u α) (y : Track p f w b v β)
    (ch : Chain (α+β) z f.stack (restrict p.H (w a) - restrict p.H (w b)))
    (ok : trace p s f = some g) :
    Track p g w (a+s.length) u α ∧ Track p g w (b+s.length) v β ∧
    Chain (α+β) z g.stack (restrict p.H (w (a+s.length)) - restrict p.H (w (b+s.length))) ∧
    Matched p.H w j a s := by
  induction s generalizing f a b with
  | nil =>
    obtain rfl := Option.some.inj ok
    exact ⟨x,y,ch,⟨by simp,by simp⟩⟩
  | cons k s ih =>
    rw [trace] at ok
    split at ok
    · rename_i hk
      dsimp only at ok
      split at ok
      · rename_i ht
        obtain ⟨x',c,dx⟩ := x.one tr pb hk ht
        obtain ⟨y',_,dy⟩ := y.one tr pb hk ht
        have rel := local_pair hk pb x.nn y.nn x.tube y.tube dx dy
        obtain ⟨i,l,q,m⟩ := ih x' y' (ch.extend rel (add_nonneg x.nn y.nn) 0) ok
        rw [List.length_cons,show a+(s.length+1)=a+1+s.length by omega,
          show b+(s.length+1)=b+1+s.length by omega]
        exact ⟨i,l,q,m.cons c (local_floor hk x.tube)⟩
      · contradiction
    · contradiction

theorem trace_sound {v₀ : V n} {A : Block n}
    (tr : Trajectory (matrix n p.X) w j) (pb : 0 ≤ p.b)
    (pt : p.width ≤ p.T)
    (x : ‖restrict p.H (w a) - vec v₀‖ ≤ val p.width)
    (y : ‖restrict p.H (w b) - vec v₀‖ ≤ val p.width)
    (ha : 0 ≤ α) (ha' : α ≤ 1) (hb : 0 ≤ β) (hb' : β ≤ 1)
    (sx : Small p.H (w a) (val p.b * α)) (sy : Small p.H (w b) (val p.b * β))
    (ok : trace p s (init v₀) = some g) (done : joined g.stack = some A) :
    Rel A (restrict p.H (w a) - vec v₀) (restrict p.H (w (a+s.length)) - vec g.v) 1 ∧
    Rel A (restrict p.H (w a) - restrict p.H (w b))
      (restrict p.H (w (a+s.length)) - restrict p.H (w (b+s.length))) (α+β) ∧
    Covered p.H g.B (w (a+s.length)) (val p.b * α) ∧ Matched p.H w j a s := by
  obtain ⟨u,_,r,m⟩ := trace_aux (p:=p) tr pb
    (Track.first ha ha' x pt sx) (Track.first hb hb' y pt sy) .nil ok
  exact ⟨u.chain.join zero_le_one done,r.join (add_nonneg ha hb) done,u.box,m⟩
end AdaBoost.Grid
