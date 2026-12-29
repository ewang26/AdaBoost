import Minimum.SevenFiveBase

/-!
# The affine check for a five-update return

Use the common orientation where the active word reads HEAJD.
Every chosen column is compared to all original and negated columns,
except that at the first comparison H and C may both be possible.
-/

namespace AdaBoost.Seven
open AdaBoost.Seven.Dyad
variable {w : ℕ → State} {j : ℕ → Choice} {t : ℕ} {b : Bool} {p : Forms} {skip : Bool}

namespace Five
variable {x : State} {u : Noise} {c : Fin 9}

def code (b : Bool) : Fin 8 → Fin 9 :=
  if b then ![0,1,2,3,4,5,6,7] else ![0,3,4,1,2,5,6,8]

def back (b : Bool) : Fin 9 → Fin 8 :=
  if b then ![0,1,2,3,4,5,6,7,7] else ![0,3,4,1,2,5,6,7,7]

private theorem code_back : ∀ b c, (c : Fin 9).val < 7 → code b (back b c) = c := by decide
private theorem back_code : ∀ b k, back b (code b k) = k := by decide
private theorem perm_invol : ∀ b i, perm b (perm b i) = i := by decide
private theorem perm_miss : ∀ b k i, missed (code b k) i =
    GlobalPrefix.bad Replay.X[k.val] (perm b i) := by decide

noncomputable def mass (x : State) (c : Fin 9) (s : Bool) : ℝ :=
  ∑ i : Fin 7, if missed c i == s then x i else 0

theorem mass_orient (b : Bool) (k : Fin 8) (s : Bool) (x : State) :
    mass (orient b x) (code b k) s = GlobalPrefix.group Replay.X[k.val] s x := by
  let e : Fin 7 ≃ Fin 7 := ⟨perm b,perm b,perm_invol b,perm_invol b⟩
  exact Fintype.sum_equiv e _ _ (fun i => by rw [perm_miss]; rfl)

theorem score (hd : Distribution x) (b : Bool) (k : Fin 8) :
    edge matrix x k = 1 - 2 * mass (orient b x) (code b k) true := by
  rw [mass_orient, Replay.edge_error hd]

theorem moved (hd : Distribution x) (b : Bool) (hc : c.val < 7) (i : Fin 7) :
    orient b (update matrix x (back b c)) i =
      orient b x i / (2*mass (orient b x) c (missed c i)) := by
  have hm (s) : mass (orient b x) c s = GlobalPrefix.group Replay.X[(back b c).val] s x := by
    simpa only [code_back b c hc] using mass_orient b (back b c) s x
  have hi : missed c i = GlobalPrefix.bad Replay.X[(back b c).val] (perm b i) := by
    simpa only [code_back b c hc] using perm_miss b (back b c) i
  rw [hm,hi,Replay.matrix_eq]
  exact GlobalPrefix.update_mass (X := Replay.X) hd (back b c) (perm b i)

theorem group_fits (h : ∀ i, Fits u (p i) (x i)) (c : Fin 9) (s : Bool) :
    Fits u (group p c s) (mass x c s) := by
  let y := fun i : Fin 7 => if missed c i == s then x i else 0
  have term (i) : Fits u (if missed c i == s then p i else 0) (y i) := by
    unfold y
    split
    · exact h i
    · exact fits_zero
  have aux (l : List (Fin 7)) {f : Form} {z : ℝ} (h0 : Fits u f z) :
      Fits u (l.foldl (fun a i => a + if missed c i == s then p i else 0) f)
        (z + (l.map y).sum) := by
    induction l generalizing f z with
    | nil => simpa using h0
    | cons i l ih =>
      simpa only [List.foldl_cons,List.map_cons,List.sum_cons,add_assoc] using
        ih (h0.add (term i))
  have hf := aux (List.finRange 7) fits_zero
  rw [zero_add,← List.sum_toFinset y (List.nodup_finRange 7)] at hf
  simpa only [List.toFinset_finRange] using! hf

theorem above {a : D} {x : ℝ} {l d : ℤ} (h : Has a x)
    (ok : gt a l d = true) (hd : 0 < d) : (l:ℝ) < d*x := by
  simp only [gt,Bool.and_eq_true,decide_eq_true_eq] at ok
  have t : (l:ℝ)*S < (d:ℝ)*a.lo := by exact_mod_cast ok.2
  apply lt_of_mul_lt_mul_right _ s_pos.le
  rw [mul_assoc]
  exact t.trans_le (mul_le_mul_of_nonneg_left (h ok.1).1 (by exact_mod_cast hd.le))

theorem below {a : D} {x : ℝ} (h : Has a x) (ok : lt a 1 1 = true) : x < 1 := by
  simp only [lt,Bool.and_eq_true,decide_eq_true_eq,one_mul] at ok
  have t : (a.hi:ℝ) < S := by exact_mod_cast ok.2
  apply lt_of_mul_lt_mul_right _ s_pos.le
  rw [one_mul]
  exact (h ok.1).2.trans_lt t

theorem forced {dual : Bool} (h : Run w j) (hp : Covers p (orient b (w t)))
    (hc : c.val < 7) (ok : guard p c dual = true) :
    j t = .inl (back b c) ∨ dual = true ∧ j t = .inl (back b 3) := by
  obtain ⟨u,hu,hf⟩ := hp
  have fit := fun d => group_fits hf d true
  have m := h.maximum t (back b c)
  rw [score (h.dist t) b, code_back b c hc] at m
  unfold guard at ok
  simp only [List.all_eq_true, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at ok
  cases hj : j t with
  | inl k =>
    rw [hj,edge_augment_inl,score (h.dist t) b] at m
    rcases (ok (code b k) (by simp)).1 with (hk|he)|gt
    · rw [hk,back_code]; exact .inl rfl
    · rw [← he.2,back_code]; exact .inr ⟨he.1,rfl⟩
    · have hh := above (((fit (code b k)).sub (fit c)).range hu) gt (by decide)
      norm_num at hh
      linarith
  | inr k =>
    rw [hj,edge_augment_inr,score (h.dist t) b] at m
    have hh := below (((fit (code b k)).add (fit c)).range hu) (ok (code b k) (by simp)).2
    linarith

structure Tracks (f : Frame) (x : State) (z : ℝ) : Prop where
  covers : Covers f.out x
  factor : ∃ r : ℝ, Has f.growth r ∧ x 6 = r * z

theorem Tracks.start (hp : Covers p x) : Tracks (Five.start p) x (x 6) :=
  ⟨hp,1,one_has,(one_mul _).symm⟩

theorem tracks_update {f : Frame} {z : ℝ} (h : Tracks f (orient b x) z)
    (hd : Distribution x) (hc : c.val < 7) :
    Tracks (step f c skip) (orient b (update matrix x (back b c))) z := by
  obtain ⟨⟨u,hu,hf⟩,r,hr,er⟩ := h
  let m (s : Bool) := group f.out c s
  let den (i : Fin 7) := if missed c i then m true + m true else m false + m false
  let d (i : Fin 7) := 2 * mass (orient b x) c (missed c i)
  have fits (i : Fin 7) : Fits u (den i) (d i) := by
    have fit (s : Bool) : Fits u (m s + m s) (2 * mass (orient b x) c s) := by
      rw [two_mul]
      exact (group_fits hf c s).add (group_fits hf c s)
    unfold den d
    cases hi : missed c i
    · exact fit false
    · exact fit true
  constructor
  · refine ⟨u,hu,?_⟩
    intro i
    rw [moved hd b hc]
    simp only [step,Vector.getElem_ofFn,freeze_eq]
    exact (hf i).div (fits i) hu
  · refine ⟨r / d 6,hr.div ((fits 6).range hu),?_⟩
    rw [moved hd b hc,er]
    change r * z / d 6 = _
    ring

theorem step_ok {f : Frame} (ok : (step f c skip).ok = true) :
    f.ok = true ∧ (skip = true ∨ guard f.out c false = true) := by
  simpa only [step,Bool.and_eq_true,Bool.or_eq_true] using ok

theorem advance {f : Frame} {z : ℝ} (h : Run w j) (tr : Tracks f (orient b (w t)) z)
    (hc : c.val < 7) (ok : (step f c skip).ok = true)
    (choice : skip = true → j t = .inl (back b c)) :
    Tracks (step f c skip) (orient b (w (t+1))) z ∧ j t = .inl (back b c) := by
  have picked : j t = .inl (back b c) := by
    rcases (step_ok ok).2 with e|g
    · exact choice e
    · exact (forced h tr.covers hc g).resolve_right (fun u => Bool.false_ne_true u.1)
  refine ⟨?_,picked⟩
  rw [h.step,picked,update_augment_inl]
  exact tracks_update tr (h.dist t) hc

theorem completed {f : Frame} {r : ℝ} (h : Run w j)
    (tr : Tracks f (orient b (w (t+5))) r) (ok : gt f.growth 3 2 = true)
    (e : r = orient b (w t) 6) :
    (3/2:ℝ)*w t (row b) ≤ w (t+5) (row b) := by
  obtain ⟨g,hg,eq⟩ := tr.factor
  have hg' := above hg ok (by decide)
  norm_num at hg'
  have ho (k : ℕ) : orient b (w k) 6 = w k (row b) := by cases b <;> rfl
  rw [e,ho,ho] at eq
  rw [eq]
  exact mul_le_mul_of_nonneg_right (by linarith) (h.dist t |>.1 _)

theorem chosen_word
    (a₁ : j t = .inl (back b 1)) (a₂ : j (t+1) = .inl (back b 2))
    (a₃ : j (t+2) = .inl (back b 5)) (a₄ : j (t+3) = .inl (back b 6))
    (a₅ : j (t+4) = .inl (back b 0)) :
    ∀ k (hk : k < (burst b).length), j (t+k) = .inl (burst b)[k] := by
  intro k hk
  have lt : k < 5 := by simpa only [burst_length] using hk
  interval_cases k <;> cases b <;> first | exact a₁ | exact a₂ | exact a₃ | exact a₄ | exact a₅

theorem ends_D (h : Run w j) (a₅ : j (t+4) = .inl (back b 0)) :
    edge matrix (w (t+5)) 0 = 0 := by
  have he : j (t+4) = .inl 0 := by cases b <;> exact a₅
  rw [show t+5=t+4+1 from rfl,h.step,he,update_augment_inl]
  exact edge_update_self signs
    (regular_of_positive signs mixed (h.dist _) (h.positive _)) (h.dist _)

end Five

theorem first_sound (h : Run w j) (hp : Covers p (orient b (w t))) (ok : first p = true) :
    j t = .inl (if b then 1 else 3) ∨ j t = .inl (if b then 3 else 1) := by
  rcases Five.forced (c := 1) (dual := true) h hp (by decide) ok with e|⟨_,e⟩
  · left; cases b <;> exact e
  · right; cases b <;> exact e

private theorem five_out (skip : Bool) (p : Forms) :
    (five skip p).2 = (Five.run skip p).out := rfl

set_option maxHeartbeats 900000 in
open Five in
theorem five_sound (h : Run w j) (hp : Covers p (orient b (w t)))
    (ok : (five skip p).1 = true) (choice : skip = true → j t = .inl (if b then 1 else 3)) :
    Covers (five skip p).2 (orient b (w (t+5))) ∧
    (∀ k (hk : k < (burst b).length), j (t+k) = .inl (burst b)[k]) ∧
    (3/2:ℝ)*w t (row b) ≤ w (t+5) (row b) ∧ edge matrix (w (t+5)) 0 = 0 := by
  let f₁ := Five.step (Five.start p) 1 skip
  let f₂ := Five.step f₁ 2
  let f₃ := Five.step f₂ 5
  let f₄ := Five.step f₃ 6
  let f₅ := Five.step f₄ 0
  obtain ⟨h₅,factor⟩ : f₅.ok = true ∧ gt f₅.growth 3 2 = true := Bool.and_eq_true _ _ |>.mp ok
  have h₄ := (step_ok (f := f₄) (c := 0) (skip := false) h₅).1
  have h₃ := (step_ok (f := f₃) (c := 6) (skip := false) h₄).1
  have h₂ := (step_ok (f := f₂) (c := 5) (skip := false) h₃).1
  have h₁ := (step_ok (f := f₁) (c := 2) (skip := false) h₂).1
  have alt : skip = true → j t = .inl (back b 1) := by cases b <;> exact choice
  obtain ⟨v₁,a₁⟩ := advance (c := 1) (skip := skip) h (Tracks.start hp) (by decide) h₁ alt
  obtain ⟨v₂,a₂⟩ := advance (c := 2) (skip := false) h v₁ (by decide) h₂ (by simp)
  obtain ⟨v₃,a₃⟩ := advance (c := 5) (skip := false) h v₂ (by decide) h₃ (by simp)
  obtain ⟨v₄,a₄⟩ := advance (c := 6) (skip := false) h v₃ (by decide) h₄ (by simp)
  obtain ⟨v₅,a₅⟩ := advance (c := 0) (skip := false) h v₄ (by decide) h₅ (by simp)
  rw [five_out]
  unfold Five.run
  exact ⟨v₅.covers, chosen_word a₁ a₂ a₃ a₄ a₅,
    completed (t := t) h v₅ factor rfl, ends_D (t := t) h a₅⟩

end AdaBoost.Seven
