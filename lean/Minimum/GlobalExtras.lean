import Minimum.GlobalBoxes

/-! A forced projected step. The full column can vary on the omitted rows.
Every such choice is propagated, with smaller boxes discarded by inclusion. -/
namespace AdaBoost.Grid.Extras
open GlobalConvergence.Propagation
open GlobalPrefix (bad Cols matrix)
variable {n : ℕ} {H c a d : Mask n} {X : Array ℕ} {v p : V n} {T E : ℤ}
  {x : R n} {B : List (V n)} {b : ℝ} {j : Cols X}

noncomputable def mass (H c : Mask n) (s : Bool) (x : R n) : ℝ :=
  ∑ i ∈ G H c s, x i

@[simp] theorem outside_iff {i : Fin n} : outside H i = true ↔ H i = false := by
  simp [outside]

theorem mass_congr (he : ∀ i, H i = true → a i = c i) (s : Bool) (x : R n) :
    mass H a s x = mass H c s x := by
  have h : G H a s = G H c s := by
    ext i
    by_cases hi : H i = true <;> simp [hi,he i]
  rw [mass,mass,h]

theorem mass_restrict (H c : Mask n) (s : Bool) (x : R n) :
    mass H c s (restrict H x) = mass H c s x := by
  exact Finset.sum_congr rfl fun i hi => by simp [restrict, (mem_G.mp hi).1]

theorem mass_nonneg (hd : Distribution x) (H c : Mask n) (s : Bool) :
    0 ≤ mass H c s x :=
  Finset.sum_nonneg fun i _ => hd.1 i

theorem split_mass (H : Mask n) (k : ℕ) (s : Bool) (x : R n) :
    GlobalPrefix.group k s x =
      mass H (bad k) s x + mass (outside H) (bad k) s x := by
  simp only [GlobalPrefix.group,mass,G,Finset.sum_filter,← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  cases h : H i <;> simp [outside,h]

theorem minimizes (H : Mask n) (hd : Distribution x) (hj : Maximizing (matrix n X) x j)
    {k : ℕ} (hk : k ∈ X.toList) :
    mass H (bad X[j.val]) true x + mass (outside H) (bad X[j.val]) true x ≤
      mass H (bad k) true x + mass (outside H) (bad k) true x := by
  obtain ⟨i,hi,rfl⟩ := Array.mem_iff_getElem.mp (Array.mem_toList_iff.mp hk)
  have h := hj ⟨i,hi⟩
  rw [GlobalPrefix.edge_mass hd,GlobalPrefix.edge_mass hd] at h
  rw [← split_mass,← split_mass]
  change 1 - 2 * GlobalPrefix.group X[i] true x ≤
    1 - 2 * GlobalPrefix.group X[j.val] true x at h
  linarith

theorem sumBox_nonneg (H : Mask n) (B : List (V n)) : 0 ≤ sumBox H B := by
  induction B with
  | nil => exact le_rfl
  | cons p B ih => exact le_max_of_le_right ih

theorem sumBox_le (H : Mask n) (hp : p ∈ B) :
    group p (outside H) (fun _ => true) true ≤ sumBox H B := by
  induction B with
  | nil => simp at hp
  | cons q B ih =>
    rcases List.mem_cons.mp hp with rfl|h
    · exact le_max_left _ _
    · exact le_max_of_le_right (ih h)

theorem extra_bound (hd : Distribution x) (hb : 0 ≤ b) (hB : Covered H B x b)
    (a : Mask n) (s : Bool) :
    mass (outside H) a s x ≤ val (sumBox H B) * b := by
  obtain ⟨p,hp,h⟩ := hB
  apply le_trans _ (mul_le_mul_of_nonneg_right (val_le.mpr (sumBox_le H hp)) hb)
  rw [group_val,Finset.sum_mul]
  have sub : G (outside H) a s ⊆ G (outside H) (fun _ => true) true :=
    fun _ hi => mem_G.mpr ⟨(mem_G.mp hi).1,rfl⟩
  exact (Finset.sum_le_sum_of_subset_of_nonneg sub (fun i _ _ => hd.1 i)).trans
    (Finset.sum_le_sum fun i hi => h i (outside_iff.mp (mem_G.mp hi).1))

theorem val_mul_int (a z : ℤ) : val (a*z) = (a : ℝ)*val z := by
  simp [val,mul_div_assoc]

theorem strict_gap (h : strict H c a v T E = true) :
    (∑ i ∈ G H c true, vec v i) +
      (((G H c true \ G H a true).card : ℝ) + (G H a true \ G H c true).card) * val T +
        val E < ∑ i ∈ G H a true, vec v i := by
  unfold strict at h
  have hv := val_lt.mpr (of_decide_eq_true h)
  simp only [val_add, val_mul_int, group_val, Int.cast_add, Int.cast_natCast] at hv
  exact hv

theorem chosen (hd : Distribution x) (hj : Maximizing (matrix n X) x j)
    (hb : 0 ≤ b) (hB : Covered H B x b) (hx : ‖restrict H x - vec v‖ ≤ val T)
    (he : val (sumBox H B) * b ≤ val E) (ok : valid H c X v T E = true) :
    ∀ i, H i = true → bad X[j.val] i = c i := by
  simp only [valid,Bool.and_eq_true,Bool.not_eq_true'] at ok
  have hne : variants H c X ≠ [] := fun eq => by simpa [eq] using ok.1.1
  obtain ⟨k,hk⟩ := List.exists_mem_of_ne_nil _ hne
  obtain ⟨hkm,hka⟩ := List.mem_filter.mp hk
  have hmin := minimizes H hd hj hkm
  rw [mass_congr (of_decide_eq_true hka)] at hmin
  have hjmem : X[j.val] ∈ X.toList := Array.mem_toList_iff.mpr (Array.getElem_mem _)
  rcases Bool.or_eq_true _ _ |>.mp (List.all_eq_true.mp ok.1.2 _ hjmem) with ha|h
  · exact of_decide_eq_true ha
  · have hlt := strict_choice _ _ hx ((extra_bound hd hb hB (bad k) true).trans he)
      (mass_nonneg hd (outside H) (bad X[j.val]) true) (strict_gap h)
    change mass H c true (restrict H x) + _ <
      mass H (bad X[j.val]) true (restrict H x) + _ at hlt
    rw [mass_restrict,mass_restrict] at hlt
    exact (not_lt_of_ge hmin hlt).elim

theorem extra_min (hd : Distribution x) (hj : Maximizing (matrix n X) x j)
    (ha : ∀ i, H i = true → bad X[j.val] i = c i) (k : ℕ) (hk : k ∈ variants H c X) :
    mass (outside H) (bad X[j.val]) true x ≤ mass (outside H) (bad k) true x := by
  obtain ⟨hkm,hka⟩ := List.mem_filter.mp hk
  have h := minimizes H hd hj hkm
  rw [mass_congr ha,mass_congr (of_decide_eq_true hka)] at h
  exact le_of_add_le_add_left h

theorem tightened_bound (hd : Distribution x) (hp : ∀ i : Fin n, H i = false → x i ≤ vec p i * b)
    (i : Fin n) (hi : H i = false) (ha : a i = true) (hd' : d i = false)
    (hmin : mass (outside H) a true x ≤ mass (outside H) d true x) :
    x i ≤ val (group p (outside H) (fun j => d j && !a j) true) * b := by
  let A := G (outside H) a true
  let D := G (outside H) d true
  let y := restrict (outside H) x
  have hy : ∀ i, 0 ≤ y i := by
    intro j
    unfold y restrict
    split
    · exact hd.1 j
    · exact le_rfl
  have hbox : ∀ i, y i ≤ restrict (outside H) (vec p) i * b := by
    intro j
    unfold y restrict
    split
    · rename_i h
      exact hp j (outside_iff.mp h)
    · simp
  have hmin' : mass (outside H) a true y ≤ mass (outside H) d true y := by
    simpa only [y,mass_restrict] using hmin
  have hi' : i ∈ A \ D := by simp [A,D,hi,ha,hd']
  have h := variant_box A D hi' hy hbox hmin'
  have he : D \ A = G (outside H) (fun j => d j && !a j) true := by
    ext j
    cases hH : H j <;> simp [D,A,hH]
  rw [he] at h
  change y i ≤ mass (outside H) _ true (restrict (outside H) (vec p)) * b at h
  rw [mass_restrict] at h
  have yi : y i = x i := by simp [y,restrict,hi]
  rw [yi] at h
  rw [group_val]
  exact h

theorem tighten_bound {D : List ℕ} (hd : Distribution x)
    (hp : ∀ i : Fin n, H i = false → x i ≤ vec p i * b)
    (hmin : ∀ k ∈ D, mass (outside H) a true x ≤ mass (outside H) (bad k) true x)
    (i : Fin n) (hi : H i = false) :
    x i ≤ val (tighten H a p D i) * b := by
  induction D with
  | nil => exact hp i hi
  | cons k D ih =>
    have hb₁ := ih (fun l hl => hmin l (List.mem_cons_of_mem _ hl))
    simp only [tighten,List.foldr_cons]
    split
    · rename_i h
      have ha : a i = true ∧ bad k i = false := by simpa using h
      have hb₂ := tightened_bound hd hp i hi ha.1 ha.2 (hmin k List.mem_cons_self)
      rw [min_def]
      split
      · exact hb₂
      · exact hb₁
    · exact hb₁

theorem retain_sound {q : V n} (h : Covered H (q :: B) x b) (hb : 0 ≤ b) :
    Covered H (retain q B) x b := by
  obtain ⟨r,hr,hx⟩ := h
  have up {p : V n} (hp : dominates p r = true) : ∀ i, H i = false → x i ≤ vec p i * b :=
    fun i hi => (hx i hi).trans
      (mul_le_mul_of_nonneg_right (val_le.mpr ((of_decide_eq_true hp) i)) hb)
  unfold retain
  split
  · rename_i h
    rcases List.mem_cons.mp hr with rfl | hm
    · obtain ⟨p,hp,hpr⟩ := List.any_eq_true.mp h
      exact ⟨p,hp,up hpr⟩
    · exact ⟨r,hm,hx⟩
  · rcases List.mem_cons.mp hr with rfl | hm
    · exact ⟨r,List.mem_cons_self,hx⟩
    · by_cases hpr : dominates q r = true
      · exact ⟨q,List.mem_cons_self,up hpr⟩
      · exact ⟨r,List.mem_cons_of_mem _ (List.mem_filter.mpr ⟨hm,by simp [hpr]⟩),hx⟩

theorem prune_sound (h : Covered H B x b) (hb : 0 ≤ b) :
    Covered H (B.foldr retain []) x b := by
  induction B with
  | nil => exact h
  | cons p B ih =>
    apply retain_sound _ hb
    obtain ⟨q,hq,hx⟩ := h
    rcases List.mem_cons.mp hq with rfl | hm
    · exact ⟨q,List.mem_cons_self,hx⟩
    · obtain ⟨r,hr,hy⟩ := ih ⟨q,hm,hx⟩
      exact ⟨r,List.mem_cons_of_mem _ hr,hy⟩

theorem mult_val (H c : Mask n) (v : V n) (T : ℤ) (s : Bool) :
    val (mult H c v T s) = up S
      (1 / (2 * ((∑ i ∈ G H c s, vec v i) - (G H c s).card * val T))) := by
  rw [mult,val_hi]
  push_cast
  simp only [cast_rat,group_val]

theorem mult_bound (hx : ‖restrict H x - vec v‖ ≤ val T)
    (ok : valid H c X v T E = true) (s : Bool) :
    0 < mass H c s (restrict H x) ∧
    1 / (2 * mass H c s (restrict H x)) ≤ val (mult H c v T s) := by
  have hh := of_decide_eq_true ((Bool.and_eq_true _ _).mp ok).2 s
  have h := val_lt.mpr hh
  rw [val_mul_int,group_val,Int.cast_natCast] at h
  constructor
  · have h₀ := (abs_le.mp ((group_mass_bound (G H c s) (restrict H x) (vec v)).trans
      (mul_le_mul_of_nonneg_left hx (by positivity)))).1
    unfold mass
    linarith
  · rw [mult_val]
    simpa only [mass,add_zero] using
      multiplier_upper (G H c s) spos (le_refl (0:ℝ)) hx h

theorem update_eq (hd : Distribution x) (ha : ∀ i, H i = true → bad X[j.val] i = c i)
    (i : Fin n) :
    update (matrix n X) x j i = x i / (2 *
      (mass H c (bad X[j.val] i) (restrict H x) +
        mass (outside H) (bad X[j.val]) (bad X[j.val] i) x)) := by
  rw [GlobalPrefix.update_mass hd,split_mass H,mass_congr ha,mass_restrict]

theorem propagated (hd : Distribution x) (hj : Maximizing (matrix n X) x j)
    (hb : 0 ≤ b) (hB : Covered H B x b) (hx : ‖restrict H x - vec v‖ ≤ val T)
    (ok : valid H c X v T E = true) (ha : ∀ i, H i = true → bad X[j.val] i = c i) :
    Covered H (propagate H c X (mult H c v T) B) (update (matrix n X) x j) b := by
  apply prune_sound _ hb
  obtain ⟨p,hp,hbox⟩ := hB
  have hm : X[j.val] ∈ variants H c X :=
    List.mem_filter.mpr ⟨Array.mem_toList_iff.mpr (Array.getElem_mem _),decide_eq_true ha⟩
  refine ⟨_,List.mem_flatMap.mpr ⟨p,hp,List.mem_map.mpr ⟨_,hm,rfl⟩⟩,?_⟩
  intro i hi
  have hu := tighten_bound hd hbox (extra_min hd hj ha) i hi
  obtain ⟨hmass,hM⟩ := mult_bound hx ok (bad X[j.val] i)
  have h₀ := mass_nonneg hd (outside H) (bad X[j.val]) (bad X[j.val] i)
  rw [update_eq hd ha]
  simp only [vec,advance,tab,Vector.getElem_ofFn,hi,Bool.false_eq_true,ite_false,val_inc]
  apply advance_box spos (add_pos_of_pos_of_nonneg hmass h₀) hb (hd.1 i) hu
  exact le_trans (div_le_div₀ zero_le_one le_rfl (by positivity)
    (mul_le_mul_of_nonneg_left (le_add_of_nonneg_right h₀) (by norm_num))) hM

theorem forcing (hd : Distribution x) (hb : 0 ≤ b) (hB : Covered H B x b)
    (hx : ‖restrict H x - vec v‖ ≤ val T) (ok : valid H c X v T E = true)
    (ha : ∀ i, H i = true → bad X[j.val] i = c i) :
    ‖restrict H (update (matrix n X) x j) - F H c (restrict H x)‖ ≤
      val (inc (max (mult H c v T true) (mult H c v T false)) (sumBox H B)) * b := by
  let M := max (mult H c v T true) (mult H c v T false)
  have hM (s : Bool) : 1 / (2 * mass H c s (restrict H x)) ≤ val M := by
    apply (mult_bound hx ok s).2.trans
    apply val_le.mpr
    cases s
    · exact le_max_right _ _
    · exact le_max_left _ _
  have hM₀ : 0 ≤ val M :=
    (div_nonneg zero_le_one (mul_nonneg (by norm_num) (mult_bound hx ok true).1.le)).trans
      (hM true)
  have h₀ : 0 ≤ val (inc M (sumBox H B)) * b :=
    mul_nonneg ((mul_nonneg hM₀ (val_nonneg.mpr (sumBox_nonneg H B))).trans
      (mul_le_inc _ _)) hb
  refine (pi_norm_le_iff_of_nonneg h₀).mpr (fun i => ?_)
  rw [Pi.sub_apply,Real.norm_eq_abs]
  by_cases hi : H i = true
  · let m := mass H c (c i) (restrict H x)
    let a := mass (outside H) (bad X[j.val]) (c i) x
    have hm : 0 < m := (mult_bound hx ok (c i)).1
    have ha₀ : 0 ≤ a := mass_nonneg hd _ _ _
    have hxm : x i ≤ m := by
      unfold m
      rw [mass_restrict]
      exact Finset.single_le_sum (fun k _ => hd.1 k) (mem_G.mpr ⟨hi,rfl⟩)
    have he : restrict H x i = x i := by simp [restrict,hi]
    change |(if H i then update (matrix n X) x j i else 0) -
      (if H i then restrict H x i / (2 * m) else 0)| ≤ _
    rw [ite_eq_left hi,ite_eq_left hi,he,update_eq hd ha,ha i hi]
    refine (core_forcing hm ha₀ (hd.1 i) hxm).trans ?_
    calc
      a / (2*m) = 1/(2*m) * a := by ring
      _ ≤ val M * (val (sumBox H B) * b) :=
        mul_le_mul (hM (c i)) (extra_bound hd hb hB _ _) ha₀ hM₀
      _ ≤ _ := by
        rw [← mul_assoc]
        exact mul_le_mul_of_nonneg_right (mul_le_inc _ _) hb
  · simpa only [restrict, F, hi, Bool.false_eq_true, ite_false, sub_self, abs_zero] using h₀

/-- One step of the projected orbit, including every possible choice on the
omitted rows. The last inequality bounds the resulting error on the core. -/
theorem step (hd : Distribution x) (hj : Maximizing (matrix n X) x j)
    (hb : 0 ≤ b) (hB : Covered H B x b) (hx : ‖restrict H x - vec v‖ ≤ val T)
    (he : val (sumBox H B) * b ≤ val E) (ok : valid H c X v T E = true) :
    (∀ i, H i = true → bad X[j.val] i = c i) ∧
      Covered H (propagate H c X (mult H c v T) B) (update (matrix n X) x j) b ∧
      ‖restrict H (update (matrix n X) x j) - F H c (restrict H x)‖ ≤
        val (inc (max (mult H c v T true) (mult H c v T false)) (sumBox H B)) * b := by
  have ha := chosen hd hj hb hB hx he ok
  exact ⟨ha,propagated hd hj hb hB hx ok ha,forcing hd hb hB hx ok ha⟩

end AdaBoost.Grid.Extras
