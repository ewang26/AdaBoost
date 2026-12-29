import Minimum.SevenRecoverBase

/-! The two finite covers used by the return argument. Endpoints overlap
so that either choice is allowed at an exact tie. -/
namespace AdaBoost.Seven
open AdaBoost.Seven.Dyad

def delta (p : Forms) : Form := p 1 + p 2 - p 4 - p 6
def ordinary (i : ℕ) : Forms := seed (10^7) i (i+1)
def incoming (i : ℕ) : Forms := seed 5 (246+2*i) (248+2*i)
def swap (p : Forms) : Forms := fun i => p (perm false i)

def bounds (p : Forms) : Bool :=
  gt (p 1).range 1 100 &&
  gt (Form.const (q 10 1) * p 1 - Form.const (q 11 1) * p 4).range 0 1

def localTest (i : ℕ) : Bool :=
  let p := ordinary i
  first p && bounds p &&
    (decide (246 ≤ i) || gt (delta p).range 0 1) &&
    (lt (delta p).range 0 1 || ((five true p).1 && inside (five true p).2))

def switchTest (i : ℕ) : Bool :=
  let m := five true (swap (incoming i))
  let a := pack m.2
  m.1 && recovery 19 (fun i => a[i.val])

end AdaBoost.Seven
