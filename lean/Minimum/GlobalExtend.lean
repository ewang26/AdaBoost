import Minimum.GlobalTrace
import Minimum.GlobalFinish

namespace AdaBoost.Grid
open GlobalPrefix Extras GlobalConvergence.Priority

theorem extend_sound {n : ℕ} {X : Array ℕ} {w : ℕ → R n} {j : ℕ → Cols X}
    {H : Mask n} {s t : Seed n} {a : ℕ} {pre : List ℕ}
    (tr : Trajectory (matrix n X) w j) (near : NearSeed H s (w a))
    (he : extend X H s pre = some t) :
    NearSeed H t (w (a+pre.length)) := by
  unfold extend at he
  split at he
  · rename_i hp
    obtain rfl := Option.some.inj he
    simpa [hp] using near
  split at he
  · rename_i h
    split at he
    · contradiction
    · rename_i f hf
      split at he
      · contradiction
      · rename_i A hA
        obtain rfl := Option.some.inj he
        have hs : Small H (w a) (val s.b * 1) := by rw [mul_one]; exact near.small
        have hx := trace_sound (p:=moreP X H s) tr h.2.1 h.2.2
          near.near near.near zero_le_one le_rfl zero_le_one le_rfl hs hs hf hA
        exact ⟨hx.1.spread near.near,fun i hi => by simp [h.1 i] at hi⟩
  · contradiction

def ReturnConclusion : Prop :=
  ∀ {n : ℕ} {X : Array ℕ} {w : ℕ → R n} {j : ℕ → Cols X}
    {d : Hint n} {s : Seed n} {a : ℕ},
    Trajectory (matrix n X) w j → (∀ t, Positive (w t)) →
    NearSeed d.H s (w a) → checkReturn X d s = true → FiniteCycle w

theorem record_cycle (hc : ReturnConclusion) (e : Entry) (d : Hint e.rows) (s : Seed e.rows)
    (he : Landed e) (ext : extend e.columns d.H (seed d.H e.target) d.pre = some s)
    (ok : checkReturn e.columns d s = true) : GlobalReduction.Cycles (game e) := by
  obtain ⟨hX,hn,hm,hb⟩ := he
  let _ : Nonempty (Cols e.columns) := ⟨⟨0,hX⟩⟩
  let _ : Nonempty (Rows e.rows) := ⟨⟨0,hn⟩⟩
  have hs := signs e.rows e.columns
  have tr := trajectory hs hm Fin.val
  have pos (k : ℕ) : Positive (orbit (game e) Fin.val k) := by
    induction k with
    | zero => exact uniform_positive
    | succ n ih => rw [tr.step]; exact update_positive hs (tr.regular n) ih
  have start := extend_sound tr (seed_sound d.H hb) ext
  exact ⟨_,_,Fin.val,Fin.val_injective,rfl,tr,fun t => (pick_spec _ _ _).2,
    hc tr pos start ok⟩
end AdaBoost.Grid
