import Minimum.GlobalConvergence

/-!
# Finite priority replay for the small-row families

The raw trace supplies column indices and endpoint enclosures. All comparisons
are checked again. A single common denominator per step allows exact initial
ties, then dyadic rounding. Equal-sign histories provide late tie witnesses.
-/

namespace AdaBoost.GlobalPrefix
open GlobalConvergence.Priority

abbrev Rows (n : ℕ) := Fin n
abbrev Cols (X : Array ℕ) := Fin X.size

variable {n : ℕ} {X : Array ℕ}

/-- A mask marks mistaken rows by one bits. -/
def bad (h : ℕ) (i : Rows n) : Bool := h.testBit i.val

def matrix (n : ℕ) (X : Array ℕ) (i : Rows n) (j : Cols X) : ℝ :=
  if bad X[j.val] i then -1 else 1

theorem signs (n : ℕ) (X : Array ℕ) : SignMatrix (matrix n X) := by
  intro i j
  unfold matrix
  split <;> simp

structure Box (n : ℕ) where
  S : ℕ
  lo : Vector ℕ n
  hi : Vector ℕ n
  deriving Inhabited

def start (n : ℕ) : Box n := ⟨n, Vector.replicate n 1, Vector.replicate n 1⟩

def Contains (b : Box n) (v : Rows n → ℝ) : Prop :=
  0 < b.S ∧ ∀ i : Rows n, (b.lo[i.val] : ℝ) ≤ (b.S : ℝ) * v i ∧
    (b.S : ℝ) * v i ≤ (b.hi[i.val] : ℝ)

theorem start_contains (hn : 0 < n) : Contains (start n) (uniform (Rows n)) := by
  refine ⟨hn,fun i => ?_⟩
  have hp : (n:ℝ) ≠ 0 := by positivity
  simp [start, uniform, Rows, hp]

def mass (v : Vector ℕ n) (h : ℕ) (e : Bool) : ℕ :=
  ∑ i : Rows n, if bad h i == e then v[i.val] else 0

def group (h : ℕ) (e : Bool) (v : Rows n → ℝ) : ℝ :=
  ∑ i : Rows n, if bad h i == e then v i else 0

theorem mass_bounds {b : Box n} {v : Rows n → ℝ} (hc : Contains b v) (h : ℕ) (e : Bool) :
    (mass b.lo h e : ℝ) ≤ (b.S:ℝ) * group h e v ∧
    (b.S:ℝ) * group h e v ≤ (mass b.hi h e : ℝ) := by
  simp only [mass, group, Finset.mul_sum, Nat.cast_sum]
  constructor
  · apply Finset.sum_le_sum
    intro i _
    split
    case isFalse => simp
    exact (hc.2 i).1
  · apply Finset.sum_le_sum
    intro i _
    split
    case isFalse => simp
    exact (hc.2 i).2

theorem edge_mass {v : Rows n → ℝ} (hd : Distribution v) (j : Cols X) :
    edge (matrix n X) v j = 1 - 2 * group X[j.val] true v := by
  have term (i : Rows n) : v i * matrix n X i j =
      v i - 2 * (if bad X[j.val] i == true then v i else 0) := by
    unfold matrix
    cases h : bad X[j.val] i <;> simp
    ring
  simp only [edge, term, Finset.sum_sub_distrib, hd.2, ← Finset.mul_sum, group]

theorem update_mass {v : Rows n → ℝ} (hd : Distribution v) (j : Cols X) (i : Rows n) :
    update (matrix n X) v j i = v i / (2 * group X[j.val] (bad X[j.val] i) v) := by
  let G := Finset.univ.filter fun k : Rows n => bad X[j.val] k == bad X[j.val] i
  have eq (k : Rows n) : k ∈ G ↔ matrix n X k j = matrix n X i j := by
    unfold G matrix
    cases hk : bad X[j.val] k <;> cases hi : bad X[j.val] i <;> norm_num <;> exact hk
  rw [GlobalConvergence.Propagation.update_group (signs n X) hd j i G eq]
  simp only [G, Finset.sum_filter, group]

def ceilDiv (u d : ℕ) : ℕ := (u + d - 1) / d

theorem lower_div (u d : ℕ) (hd : 0 < d) : ((u/d : ℕ):ℝ) ≤ (u : ℝ) / d := by
  rw [le_div_iff₀ (by exact_mod_cast hd : 0 < (d : ℝ))]
  exact_mod_cast Nat.div_mul_le_self u d

theorem upper_div (u d : ℕ) (hd : 0 < d) : (u : ℝ) / d ≤ (ceilDiv u d : ℝ) := by
  rw [div_le_iff₀ (by exact_mod_cast hd : 0 < (d : ℝ))]
  have h := Nat.mod_add_div (u+d-1) d
  have hm := Nat.mod_lt (u+d-1) hd
  have hle : u ≤ ceilDiv u d * d := by unfold ceilDiv; rw [Nat.mul_comm]; omega
  exact_mod_cast hle

theorem scalar_step {w m : ℝ} {S L H A B T : ℕ}
    (hs : 0 < S) (ha : 0 < A) (hw : 0 ≤ w)
    (hl : (L:ℝ) ≤ S*w) (hh : (S:ℝ)*w ≤ H)
    (hma : (A:ℝ) ≤ S*m) (hmb : (S:ℝ)*m ≤ B) :
    ((L*T/(2*B) : ℕ) : ℝ) ≤ (T:ℝ) * (w/(2*m)) ∧
     (T:ℝ) * (w/(2*m)) ≤ (ceilDiv (H*T) (2*A) : ℝ) := by
  have hs' : (0:ℝ) < S := by positivity
  have ha' : (0:ℝ) < A := by positivity
  have hb' : (0:ℝ) < B := (ha'.trans_le hma).trans_le hmb
  have hb : 0 < B := by exact_mod_cast hb'
  have hm := pos_of_mul_pos_right (ha'.trans_le hma) hs'.le
  have eq : (T:ℝ) * (w/(2*m)) = (S*w*T)/(2*(S*m)) := by field_simp
  rw [eq]
  constructor
  · apply (lower_div (L*T) (2*B) (by positivity)).trans
    push_cast
    exact div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_right hl (by positivity))
      (by positivity) (by linarith)
  · apply le_trans _ (upper_div (H*T) (2*A) (by positivity))
    push_cast
    exact div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_right hh (by positivity))
      (by positivity) (by linarith)

/-- With this scale, exact input counts lead to exact output counts.
The step proof works for every positive new denominator. -/
def denominator (b : Box n) (h S : ℕ) (exactStep : Bool) : ℕ :=
  if exactStep then 2 * mass b.lo h true * mass b.lo h false else S

def advanceBox (b : Box n) (h T : ℕ) : Box n :=
  let lp := 2 * mass b.lo h false
  let ln := 2 * mass b.lo h true
  let hp := 2 * mass b.hi h false
  let hn := 2 * mass b.hi h true
  ⟨T, Vector.ofFn fun i : Rows n => b.lo[i.val]*T / (if bad h i then hn else hp),
      Vector.ofFn fun i : Rows n => ceilDiv (b.hi[i.val]*T) (if bad h i then ln else lp)⟩

theorem advance_contains {b : Box n} {v : Rows n → ℝ} (hc : Contains b v)
    (hd : Distribution v) (j : Cols X) {T : ℕ} (ht : 0 < T)
    (hp : ∀ e : Bool, 0 < mass b.lo X[j.val] e) :
    Contains (advanceBox b X[j.val] T) (update (matrix n X) v j) := by
  refine ⟨ht, fun i => ?_⟩
  rw [update_mass hd]
  have h := scalar_step (T := T) hc.1 (hp (bad X[j.val] i)) (hd.1 i)
    (hc.2 i).1 (hc.2 i).2 (mass_bounds hc X[j.val] (bad X[j.val] i)).1
    (mass_bounds hc X[j.val] (bad X[j.val] i)).2
  cases hi : bad X[j.val] i <;> simpa only [advanceBox, Vector.getElem_ofFn, hi,
    Bool.false_eq_true, ite_true, ite_false] using h


def Symmetric (hist : List ℕ) (v : Rows n → ℝ) : Prop :=
  ∀ i j, (∀ h ∈ hist, bad h i = bad h j) → v i = v j

theorem symmetric_advance {hist : List ℕ} {v : Rows n → ℝ} (hs : Symmetric hist v)
    (j : Cols X) : Symmetric (X[j.val] :: hist) (update (matrix n X) v j) := by
  intro i k h
  have h₀ := h X[j.val] List.mem_cons_self
  have h₁ := hs i k (fun a ha => h a (List.mem_cons_of_mem _ ha))
  simp only [update, matrix, h₁, h₀]

def swapTie (n : ℕ) (hist : List ℕ) (u v : ℕ) : Prop :=
  ∃ i j : Rows n, (∀ k : Rows n, bad u k = bad v (Equiv.swap i j k)) ∧
    ∀ h ∈ hist, bad h i = bad h j

instance (n : ℕ) (hist : List ℕ) (u v : ℕ) : Decidable (swapTie n hist u v) := by
  unfold swapTie; infer_instance

theorem swap_eq {v : Rows n → ℝ} {hist : List ℕ} {u w : ℕ}
    (hs : Symmetric hist v) (ht : swapTie n hist u w) :
    group u true v = group w true v := by
  obtain ⟨i,j,h,hij⟩ := ht
  have he (k : Rows n) : v (Equiv.swap i j k) = v k := by
    have hev := hs i j hij
    by_cases hi : k = i
    · simp [hi, hev]
    by_cases hj : k = j
    · simp [hj, hev]
    rw [Equiv.swap_apply_of_ne_of_ne hi hj]
  unfold group
  conv_rhs => rw [← Equiv.sum_comp (Equiv.swap i j)]
  apply Finset.sum_congr rfl
  intro k _
  rw [h, he]

def wins (b : Box n) (hist : List ℕ) (j : Cols X) : Prop :=
  let top := mass b.hi X[j.val] true
  ∀ k : Cols X, j = k ∨ top < mass b.lo X[k.val] true ∨
    (j.val ≤ k.val ∧ (top ≤ mass b.lo X[k.val] true ∨ swapTie n hist X[j.val] X[k.val]))

instance (b : Box n) (hist : List ℕ) (j : Cols X) : Decidable (wins b hist j) := by
  unfold wins; infer_instance

theorem chosen [Nonempty (Cols X)] {hist : List ℕ} {b : Box n} {v : Rows n → ℝ}
    (hd : Distribution v) (hs : Symmetric hist v) (hc : Contains b v) (j : Cols X)
    (hj : wins b hist j) : pick (matrix n X) Fin.val v = j := by
  have hs' : (0:ℝ) < b.S := by exact_mod_cast hc.1
  have hv (k : Cols X) :
      edge (matrix n X) v k < edge (matrix n X) v j ∨
      (edge (matrix n X) v k ≤ edge (matrix n X) v j ∧ j.val ≤ k.val) := by
    rw [edge_mass hd, edge_mass hd]
    rcases hj k with he|h|⟨hprior,he|ht⟩
    · exact Or.inr (by rw [he]; exact ⟨le_rfl, le_rfl⟩)
    · have hu : (mass b.hi X[j.val] true : ℝ) < mass b.lo X[k.val] true := by exact_mod_cast h
      have hlt := lt_of_mul_lt_mul_left
        (((mass_bounds hc X[j.val] true).2.trans_lt hu).trans_le
          (mass_bounds hc X[k.val] true).1) hs'.le
      left
      linarith
    · have hu : (mass b.hi X[j.val] true : ℝ) ≤ mass b.lo X[k.val] true := by exact_mod_cast he
      have hle := le_of_mul_le_mul_left (((mass_bounds hc X[j.val] true).2.trans hu).trans
          (mass_bounds hc X[k.val] true).1) hs'
      exact Or.inr ⟨by linarith, hprior⟩
    · exact Or.inr ⟨by rw [swap_eq hs ht], hprior⟩
  refine pick_eq Fin.val_injective (fun k => ?_) (fun k hk => ?_)
  · exact (hv k).elim le_of_lt And.left
  · exact ((hv k).resolve_left (not_lt.mpr (hk j))).2


def replay (X : Array ℕ) (S : ℕ) :
    List ℕ → Box n → List ℕ → ℕ → Option (Box n)
  | [], b, _, _ => some b
  | c::cs, b, hist, t =>
    if hj : c < X.size then
      let j : Cols X := ⟨c,hj⟩
      let T := denominator b X[c] S (t != 0)
      if wins b hist j ∧ 0 < T ∧ ∀ e : Bool, 0 < mass b.lo X[c] e then
        replay X S cs (advanceBox b X[c] T) (X[c] :: hist) (t-1)
      else none
    else none

theorem replay_sound [Nonempty (Cols X)] {w : ℕ → Rows n → ℝ}
    (tr : Trajectory (matrix n X) w (pick (matrix n X) Fin.val ∘ w))
    {b out : Box n} {S t k : ℕ} {word hist : List ℕ}
    (hc : Contains b (w k)) (hs : Symmetric hist (w k))
    (ok : replay X S word b hist t = some out) :
    Contains out (w (k+word.length)) := by
  induction word generalizing b k hist t with
  | nil =>
    simp only [replay, Option.some.injEq] at ok
    exact ok ▸ hc
  | cons c cs ih =>
    rw [replay] at ok
    split at ok
    case isFalse => contradiction
    rename_i hj
    dsimp only at ok
    split at ok
    case isFalse => contradiction
    rename_i h
    obtain ⟨hwin,hpos,hden⟩ := h
    let j : Cols X := ⟨c,hj⟩
    have hw : w (k+1) = update (matrix n X) (w k) j := by
      rw [tr.step, Function.comp_apply, chosen (tr.distribution k) hs hc j hwin]
    have hb := advance_contains hc (tr.distribution k) j hpos hden
    have hs' := symmetric_advance hs j
    rw [← hw] at hb hs'
    rw [List.length_cons, show k + (cs.length + 1) = k+1+cs.length by omega]
    exact ih hb hs' ok

def fits (b t : Box n) : Prop :=
  0 < t.S ∧ ∀ i : Rows n, t.lo[i.val] * b.S ≤ b.lo[i.val] * t.S ∧
    b.hi[i.val] * t.S ≤ t.hi[i.val] * b.S

instance (b t : Box n) : Decidable (fits b t) := by unfold fits; infer_instance

theorem fit_contains {v : Rows n → ℝ} {b t : Box n}
    (hc : Contains b v) (hf : fits b t) : Contains t v := by
  have hs : (0:ℝ) < b.S := by exact_mod_cast hc.1
  have ht : (0:ℝ) < t.S := by exact_mod_cast hf.1
  refine ⟨hf.1, fun i => ?_⟩
  have h₁ : (t.lo[i.val] : ℝ) * b.S ≤ b.lo[i.val] * (t.S : ℝ) := by
    exact_mod_cast (hf.2 i).1
  have h₂ : (b.hi[i.val] : ℝ) * t.S ≤ t.hi[i.val] * (b.S : ℝ) := by
    exact_mod_cast (hf.2 i).2
  constructor
  · apply le_of_mul_le_mul_right _ hs
    linarith [mul_le_mul_of_nonneg_right (hc.2 i).1 ht.le]
  · apply le_of_mul_le_mul_right _ hs
    linarith [mul_le_mul_of_nonneg_right (hc.2 i).2 ht.le]

def check (X : Array ℕ) (early : ℕ) (word : List ℕ) (target : Box n) : Bool :=
  let S := 2 ^ (word.length + 320)
  match replay X S word (start n) [] early with
  | none => false
  | some out => decide (fits out target)

theorem check_sound [Nonempty (Cols X)] (hn : 0 < n) (hm : MixedColumns (matrix n X))
    {early : ℕ} {word : List ℕ} {target : Box n}
    (ok : check X early word target = true) :
    Contains target (orbit (matrix n X) Fin.val word.length) := by
  let _ : Nonempty (Rows n) := ⟨⟨0,hn⟩⟩
  have hd := trajectory (signs n X) hm Fin.val
  have hc : Contains (start n) (orbit (matrix n X) Fin.val 0) := start_contains hn
  have hs : Symmetric [] (orbit (matrix n X) Fin.val 0) := fun _ _ _ => rfl
  simp only [check] at ok
  split at ok
  · contradiction
  · rename_i out he
    have hu := replay_sound hd hc hs he
    rw [Nat.zero_add] at hu
    exact fit_contains hu (of_decide_eq_true ok)



/-- The data record keeps row count, canonical family number, and priority
list explicit. The target is a pair of integer vectors over 2^200. -/
structure Entry where
  rows : ℕ
  id : ℕ
  early : ℕ
  columns : Array ℕ
  word : List ℕ
  target : Box rows

def decode (s : String) : Option Entry := do
  let ns :: id :: early :: masks :: path :: endpoints := s.splitOn " " | none
  let n ← ns.toNat?
  let k ← id.toNat?
  let d ← early.toNat?
  let X ← (masks.splitOn ",").mapM String.toNat?
  let word := path.toList.map (fun c => c.toNat - 65)
  let vals ← endpoints.mapM String.toNat?
  let lo := (vals.take n).toArray
  let hi := (vals.drop n).toArray
  if h : lo.size = n ∧ hi.size = n then
    some ⟨n, k, d, X.toArray, word, ⟨2^200, ⟨lo,h.1⟩, ⟨hi,h.2⟩⟩⟩
  else none

def valid (e : Entry) : Bool :=
  decide (0 < e.rows ∧ 0 < e.columns.size ∧
    ∀ j : Cols e.columns, ∀ s : Bool, ∃ i : Rows e.rows, bad e.columns[j.val] i = s) &&
    check e.columns e.early e.word e.target

def Landed (e : Entry) : Prop :=
  ∃ h : 0 < e.columns.size,
    let _ : Nonempty (Cols e.columns) := ⟨⟨0,h⟩⟩
    0 < e.rows ∧ MixedColumns (matrix e.rows e.columns) ∧
      Contains e.target (orbit (matrix e.rows e.columns) Fin.val e.word.length)

theorem valid_sound {e : Entry} (ok : valid e = true) : Landed e := by
  simp only [valid, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨hn,hX,h⟩,hc⟩ := ok
  have hm : MixedColumns (matrix e.rows e.columns) := by
    intro j
    obtain ⟨a,ha⟩ := h j false
    obtain ⟨b,hb⟩ := h j true
    exact ⟨⟨a, by simp [matrix,ha]⟩,⟨b, by simp [matrix,hb]⟩⟩
  let _ : Nonempty (Cols e.columns) := ⟨⟨0,hX⟩⟩
  exact ⟨hX,hn,hm,check_sound hn hm hc⟩

def acceptLine (s : String) : Bool :=
  match decode s with
  | none => false
  | some e => valid e

theorem line_sound {s : String} (hs : acceptLine s = true) :
    ∃ e, decode s = some e ∧ Landed e := by
  unfold acceptLine at hs
  split at hs
  · contradiction
  · rename_i e he
    exact ⟨e,he,valid_sound hs⟩



/-- The untrusted file contains one explicit priority order, prefix word
and 200-bit target box per line. -/
def records : List String :=
  (include_str "data/prefix-data.txt").splitOn "\n"

set_option maxRecDepth 500000 in
theorem accepted : records.length = 4768 ∧ records.all acceptLine = true := by
  native_decide

/-- Each of the 4,768 replay records lands its fixed-order uniform orbit
in its claimed target. This theorem does not assert full family coverage
or invariance of any of the subsequent returns. -/
theorem all_land : records.length = 4768 ∧
    ∀ s ∈ records, ∃ e, decode s = some e ∧ Landed e := by
  exact ⟨accepted.1, fun s hs => line_sound ((List.all_eq_true.mp accepted.2) s hs)⟩


end AdaBoost.GlobalPrefix
