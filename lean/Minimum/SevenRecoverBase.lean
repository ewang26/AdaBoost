import Minimum.SevenChart
import Minimum.SevenFiveBase

/-! After a switch, keep the current center and enclose the deviations
in the three contracting coordinates. Two more coordinates cover the
weights of rows 2 and 6. The two group masses determine the remaining rows. -/
namespace AdaBoost.Seven
open AdaBoost.Seven.Dyad

namespace Recenter

def radial (a : D) : D :=
  let r := max (-a.lo) a.hi
  ⟨r,r,a.ok⟩

def linear (p : Form) : Form := ⟨0,p.a⟩

def select {α : Type} (x : Fin 7 → α) : Fin 5 → α :=
  ![x 0,x 1,x 3,x 2,x 6]

def stable {α : Type} (x : Fin 5 → α) : Fin 3 → α := ![x 0,x 1,x 2]

def combine {α : Type} (x : Fin 3 → α) (y : Fin 5 → α) : Fin 5 → α :=
  ![x 0,x 1,x 2,y 3,y 4]

def deviations (p : Fin 5 → Form) : Fin 5 → Form :=
  let d := fun i => linear (p i)
  combine (change (stable d)) d

def axes (v : Fin 5 → Form) : Fin 5 → Form :=
  let a := Vector.ofFn fun i => Form.axis 0 (radial (v i).range) i
  fun i => a[i.val]

def shifted (p : Fin 5 → Form) : Fin 5 → Form :=
  let a := axes (deviations p)
  let d := combine (unchange (stable a)) a
  fun i => Form.const (p i).c + d i

end Recenter
open Recenter

def compress (p : Forms) : Forms := assemble (shifted (select p))

/-- Cache the axes once per word, instead of rebuilding them on each
access to a row. This is an exact change of evaluation order. -/
def pack (p : Forms) : Vector Form 7 :=
  let v := select p
  let z := deviations v
  let a := Vector.ofFn fun i => Form.axis 0 (radial (z i).range) i
  let r := fun i : Fin 5 => a[i.val]
  let d := combine (unchange (stable r)) r
  let y := Vector.ofFn fun i => Five.freeze (Form.const (v i).c + d i)
  Vector.ofFn (assemble (fun i => y[i.val]))

theorem pack_eq (p : Forms) : (fun i : Fin 7 => (pack p)[i.val]) = compress p := by
  funext i
  simp only [pack,Vector.getElem_ofFn, Fin.eta, Five.freeze_eq, compress, shifted, axes]

def recovery : ℕ → Forms → Bool
  | 0,p => inside p
  | n+1,p =>
    let w := five false p
    let a := pack w.2
    gt (p 1).range 1 100 && w.1 && recovery n (if n=0 then w.2 else fun i => a[i.val])

end AdaBoost.Seven
