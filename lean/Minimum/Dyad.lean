import AdaBoost.Basic

/-! Outward-rounded arithmetic for the seven-row local checks.
All quantities are integers in units of 2^(-272). A failed denominator
test poisons the result, including through multiplication by zero. -/
namespace AdaBoost.Seven.Dyad

def S : ℤ := 2^272
structure D where
  lo : ℤ
  hi : ℤ
  ok : Bool := true
  deriving Repr, Inhabited

def raw (l u d : ℤ) : D := ⟨l*S/d, -((-u)*S/d), decide (0 < d)⟩
def q (n d : ℤ) : D := raw n n d
instance : Zero D := ⟨⟨0,0,true⟩⟩
instance : One D := ⟨⟨S,S,true⟩⟩
instance : Add D := ⟨fun a b => ⟨a.lo+b.lo, a.hi+b.hi, a.ok && b.ok⟩⟩
instance : Neg D := ⟨fun a => ⟨-a.hi,-a.lo,a.ok⟩⟩
instance : Sub D := ⟨fun a b => a + (-b)⟩
instance : Mul D := ⟨fun a b =>
  let l := min (min (a.lo*b.lo) (a.lo*b.hi)) (min (a.hi*b.lo) (a.hi*b.hi))
  let u := max (max (a.lo*b.lo) (a.lo*b.hi)) (max (a.hi*b.lo) (a.hi*b.hi))
  ⟨l/S,-((-u)/S),a.ok && b.ok⟩⟩
def inv (b : D) : D := ⟨S*S/b.hi,-(-(S*S)/b.lo),b.ok && decide (0 < b.lo)⟩
instance : Div D := ⟨fun a b => a * inv b⟩
def gt (a : D) (n d : ℤ) : Bool := a.ok && decide (n*S < d*a.lo)
def lt (a : D) (n d : ℤ) : Bool := a.ok && decide (d*a.hi < n*S)
def within (a : D) (l u d : ℤ) : Bool :=
  a.ok && decide (l*S ≤ d*a.lo ∧ d*a.hi ≤ u*S)

def Has (a : D) (x : ℝ) := a.ok = true → (a.lo:ℝ) ≤ x*S ∧ x*S ≤ a.hi
theorem s_pos : (0:ℝ) < S := by unfold S; positivity

theorem le_down (l d : ℤ) (hd : 0 < d) :
    ((l / d : ℤ) : ℝ) * d ≤ (l : ℝ) := by
  exact_mod_cast Int.ediv_mul_le l hd.ne'
theorem up_le (u d : ℤ) (hd : 0 < d) :
    (u : ℝ) ≤ ((-((-u) / d) : ℤ) : ℝ) * d := by
  push_cast
  linarith only [le_down (-u) d hd, Int.cast_neg (R := ℝ) u]

theorem raw_has {l u d : ℤ} {x : ℝ} (h : (l:ℝ) ≤ x*d ∧ x*d ≤ u) : Has (raw l u d) x := by
  intro hok
  have hd : 0 < d := of_decide_eq_true hok
  have pos : (0:ℝ) < d := by exact_mod_cast hd
  change (((l*S/d:ℤ):ℝ) ≤ _ ∧ _ ≤ ((-((-u)*S/d):ℤ):ℝ))
  have a := le_down (l*S) d hd
  have b := up_le (u*S) d hd
  rw [neg_mul] -- normalize sign of the numerator if present
  constructor
  · apply le_of_mul_le_mul_right _ pos
    rw [Int.cast_mul] at a
    nlinarith only [a,mul_le_mul_of_nonneg_right h.1 s_pos.le]
  · apply le_of_mul_le_mul_right _ pos
    rw [Int.cast_mul] at b
    nlinarith only [b,mul_le_mul_of_nonneg_right h.2 s_pos.le]

theorem zero_has : Has 0 0 := by
  intro _
  change ((0:ℤ):ℝ) ≤ _ ∧ _ ≤ ((0:ℤ):ℝ)
  simp
theorem one_has : Has 1 1 := by
  intro _
  change (S:ℝ) ≤ _ ∧ _ ≤ (S:ℝ)
  simp

variable {a b : D} {x y : ℝ}
theorem Has.add (h : Has a x) (k : Has b y) : Has (a+b) (x+y) := by
  intro ok
  obtain ⟨oa,ob⟩ := show a.ok = true ∧ b.ok = true from by simpa only [Bool.and_eq_true] using (show (a.ok && b.ok) = true from ok)
  change ((a.lo+b.lo:ℤ):ℝ) ≤ _ ∧ _ ≤ ((a.hi+b.hi:ℤ):ℝ)
  rw [Int.cast_add, Int.cast_add, add_mul]
  exact ⟨add_le_add (h oa).1 (k ob).1,add_le_add (h oa).2 (k ob).2⟩

theorem Has.neg (h : Has a x) : Has (-a) (-x) := by
  intro ok
  change ((-a.hi:ℤ):ℝ) ≤ _ ∧ _ ≤ ((-a.lo:ℤ):ℝ)
  rw [Int.cast_neg,Int.cast_neg,neg_mul]
  exact ⟨neg_le_neg (h ok).2,neg_le_neg (h ok).1⟩

private theorem bound (m a b t : ℝ) (h : a ≤ t ∧ t ≤ b) :
    min (a*m) (b*m) ≤ t*m ∧ t*m ≤ max (a*m) (b*m) := by
  rcases le_total 0 m with hm|hm
  · exact ⟨(min_le_left ..).trans (mul_le_mul_of_nonneg_right h.1 hm),
      (mul_le_mul_of_nonneg_right h.2 hm).trans (le_max_right ..)⟩
  · exact ⟨(min_le_right ..).trans (mul_le_mul_of_nonpos_right h.2 hm),
      (mul_le_mul_of_nonpos_right h.1 hm).trans (le_max_left ..)⟩

theorem Has.mul (h : Has a x) (k : Has b y) : Has (a*b) (x*y) := by
  intro ok
  obtain ⟨oa,ob⟩ := show a.ok = true ∧ b.ok = true from by simpa only [Bool.and_eq_true] using (show (a.ok && b.ok) = true from ok)
  let l := min (min (a.lo*b.lo) (a.lo*b.hi)) (min (a.hi*b.lo) (a.hi*b.hi))
  let u := max (max (a.lo*b.lo) (a.lo*b.hi)) (max (a.hi*b.lo) (a.hi*b.hi))
  have t := bound (y*S) _ _ _ (h oa)
  have va := bound (a.lo:ℝ) _ _ _ (k ob)
  have vb := bound (a.hi:ℝ) _ _ _ (k ob)
  simp only [mul_comm _ (a.lo:ℝ)] at va
  simp only [mul_comm _ (a.hi:ℝ)] at vb
  have br : (l:ℝ) ≤ x*S*(y*S) ∧ x*S*(y*S) ≤ u := by
    simp only [l,u,Int.cast_min,Int.cast_max,Int.cast_mul]
    exact ⟨(le_min ((min_le_left ..).trans va.1) ((min_le_right ..).trans vb.1)).trans t.1,
      t.2.trans (max_le (va.2.trans (le_max_left ..)) (vb.2.trans (le_max_right ..)))⟩
  have sp : 0 < S := by unfold S; positivity
  change ((l/S:ℤ):ℝ) ≤ _ ∧ _ ≤ ((-((-u)/S):ℤ):ℝ)
  rw [show x*S*(y*S) = x*y*S*S by ring] at br
  exact ⟨le_of_mul_le_mul_right ((le_down l S sp).trans br.1) s_pos,
    le_of_mul_le_mul_right (br.2.trans (up_le u S sp)) s_pos⟩

theorem Has.recip (h : Has b y) : Has (inv b) y⁻¹ := by
  intro ok
  obtain ⟨ob,p⟩ := show b.ok = true ∧ decide (0 < b.lo) = true from by simpa only [Bool.and_eq_true] using (show (b.ok && decide (0 < b.lo)) = true from ok)
  have l : 0 < b.lo := of_decide_eq_true p
  have pl : (0:ℝ) < b.lo := by exact_mod_cast l
  obtain ⟨hl,hu⟩ := h ob
  have py : 0 < y := pos_of_mul_pos_left (pl.trans_le hl) s_pos.le
  have pu : (0:ℝ) < b.hi := (pl.trans_le hl).trans_le hu
  have pre := le_down (S*S) b.hi (by exact_mod_cast pu)
  have post := up_le (S*S) b.lo l
  rw [Int.cast_mul] at pre post
  change ((S*S/b.hi:ℤ):ℝ) ≤ _ ∧ _ ≤ ((-(-(S*S)/b.lo):ℤ):ℝ)
  have pp : 0 < y⁻¹*(S:ℝ) := mul_pos (inv_pos.mpr py) s_pos
  have eq : y⁻¹*S*(y*S) = (S:ℝ)*S := by field_simp
  constructor
  · apply le_of_mul_le_mul_right _ pu
    exact pre.trans (eq ▸ mul_le_mul_of_nonneg_left hu pp.le)
  · apply le_of_mul_le_mul_right _ pl
    exact (mul_le_mul_of_nonneg_left hl pp.le).trans (eq.le.trans post)

theorem Has.div (h : Has a x) (k : Has b y) : Has (a/b) (x/y) := by
  rw [div_eq_mul_inv]
  exact h.mul k.recip

theorem gt_has {a : D} {x : ℝ} {l d : ℤ} (h : Has a x)
    (ok : gt a l d = true) (hd : 0 < d) : (l:ℝ) < d*x := by
  simp only [gt,Bool.and_eq_true,decide_eq_true_eq] at ok
  have t : (l:ℝ)*S < (d:ℝ)*a.lo := by exact_mod_cast ok.2
  apply lt_of_mul_lt_mul_right _ s_pos.le
  rw [mul_assoc]
  exact t.trans_le (mul_le_mul_of_nonneg_left (h ok.1).1 (by exact_mod_cast hd.le))

theorem lt_has {a : D} {x : ℝ} {l d : ℤ} (h : Has a x)
    (ok : lt a l d = true) (hd : 0 < d) : d*x < (l:ℝ) := by
  simp only [lt,Bool.and_eq_true,decide_eq_true_eq] at ok
  have t : (d:ℝ)*a.hi < (l:ℝ)*S := by exact_mod_cast ok.2
  apply lt_of_mul_lt_mul_right _ s_pos.le
  rw [mul_assoc]
  exact (mul_le_mul_of_nonneg_left (h ok.1).2 (by exact_mod_cast hd.le)).trans_lt t

end AdaBoost.Seven.Dyad
