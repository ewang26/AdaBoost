import Minimum.SevenAffine

/-! The chart for a run of HEAJD. The three independent core weights are
rows 0, 1 and 3. The errors on D have total weight one half, determining
rows 4 and 5 from these and the two auxiliary weights. -/
namespace AdaBoost.Seven
open AdaBoost.Seven.Dyad

def pNum : Fin 3 → Fin 3 → ℤ :=
  ![![-44,78,0],![-73,-27,48],![53,23,21]]

def invNum : Fin 3 → Fin 3 → ℤ :=
  ![![-16710,-16380,37440],![40770,-9240,21120],![-2480,51460,68820]]

def lin (m : Fin 3 → Fin 3 → ℤ) (d : ℤ) (x : Fin 3 → Form) (i : Fin 3) : Form :=
  Form.const (q (m i 0) d) * x 0 + Form.const (q (m i 1) d) * x 1 +
    Form.const (q (m i 2) d) * x 2

noncomputable def linR (m : Fin 3 → Fin 3 → ℤ) (d : ℤ) (x : Fin 3 → ℝ) (i : Fin 3) : ℝ :=
  ((m i 0:ℝ)/d) * x 0 + ((m i 1:ℝ)/d) * x 1 + ((m i 2:ℝ)/d) * x 2

def change := lin invNum 39153
def unchange := lin pNum 100
noncomputable def changeR := linR invNum 39153
noncomputable def unchangeR := linR pNum 100

def assemble (x : Fin 5 → Form) : Forms :=
  let h := Form.const (q 1 2)
  ![x 0,x 1,x 3,x 2,h - x 1 - x 2,h - x 0 - x 3 - x 4,x 4]

def num : Fin 3 → Fin 5 → ℤ :=
  ![![229491913,-1034714630,-939513900,-3626260000,-48963300000],
    ![194695574,-18198750,393304710,2102320000,50656800000],
    ![140129912,-155424980,-607975640,-2418760000,-29490300000]]

def curve (f : Form) (i : Fin 3) : Form :=
  let c := fun k => Form.const (q (num i k) (10^9))
  (((c 4 * f + c 3) * f + c 2) * f + c 1) * f + c 0

noncomputable def curveR (f : ℝ) (i : Fin 3) : ℝ :=
  let c := fun k => (num i k:ℝ) / ((10^9:ℤ):ℝ)
  (((c 4 * f + c 3) * f + c 2) * f + c 1) * f + c 0

def chart (x : Forms) : Fin 3 → Form :=
  change fun i => ![x 0,x 1,x 3] i - curve (x 6) i

noncomputable def coords (x : State) : Fin 3 → ℝ :=
  changeR fun i => ![x 0,x 1,x 3] i - curveR (x 6) i

def radius : Fin 3 → ℤ := ![25,50,50]

structure Tube (x : State) : Prop where
  e : x 2 ≤ 1 / 10^6
  f : x 6 ≤ 456 / 10^4
  h : ∀ i, |coords x i| ≤ (radius i:ℝ) / 10^6

def seed (e l r : ℤ) : Forms :=
  let a := Form.axis (q e (2*10^13)) (q e (2*10^13)) 3
  let f := Form.axis (q (l+r) 20000) (q (r-l) 20000) 4
  let u := fun i : Fin 3 => Form.axis 0 (q (radius i) (10^6)) i.castSucc.castSucc
  let x := fun i => curve f i + unchange u i
  assemble ![x 0,x 1,x 2,a,f]

def inside (p : Forms) : Bool :=
  within (p 2).range (-1) 1 (10^6) &&
  within (p 6).range (-456) 456 (10^4) &&
  decide (∀ i : Fin 3, within (chart p i).range (-radius i) (radius i) (10^6) = true)

end AdaBoost.Seven
