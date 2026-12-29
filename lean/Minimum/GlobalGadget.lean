import Minimum.GlobalGadgetMap
import Minimum.GlobalChoice
import Minimum.GlobalSingletons
import Minimum.GlobalConvergence
import AdaBoost.Stability

/-!
# The remaining four-row family

This is gadget A itself. The smallest-index priority enters a small
neighborhood of the ten-cycle after 52 updates. The two phases of the
same five-step branch then alternate forever.
-/
namespace AdaBoost.GlobalReduction.Gadget

open _root_.AdaBoost.Algebra Locking Filter
open scoped Topology
noncomputable section
variable {w : ℕ → Fin 4 → ℝ} {j : ℕ → Fin 4}

theorem prefix_result :
    ∃ out, initialRun = some out ∧
     (0.3628829 : ℚ) ≤ out[1].lo ∧ out[1].hi ≤ 0.3628834 ∧
     (0.2579951 : ℚ) ≤ out[3].lo ∧ out[3].hi ≤ 0.2579956 := by
  have h := entry
  unfold accepted at h
  split at h
  · contradiction
  next out ho => exact ⟨out, ho, of_decide_eq_true h⟩

theorem enter (tr : Trajectory LA w j) (pr : Preferred LA w j)
    (h0 : w 0 = uniform (Fin 4)) :
    ∃ s : Chart, Near s ∧ w 52 = simplexA s.1 s.2 := by
  obtain ⟨out,hr,h1,h2,h3,h4⟩ := prefix_result
  have hi (i : Fin 4) : start[i.val].Contains (w 4 i) := by
    rw [first_four tr pr h0]
    fin_cases i <;> norm_num [start, Interval.point, Interval.Contains]
  obtain ⟨v, run, hend⟩ := Prefix.replay_sound hi hr
  have ht : Trajectory (fun i k => if signsA i k then 1 else -1) w j := by
    change Trajectory (Locking.matrix signsA) w j
    rw [matrix_signsA]
    exact tr
  obtain ⟨hv, hsel⟩ := ConcretePrefix.forced_run run (by norm_num) ht (t := 4) rfl
  have hv' : w 52 = v := hv
  have hlast : j 51 = 1 := hsel ⟨47, by decide⟩
  have he : edge LA (w 52) 1 = 0 := by
    have he' := edge_update_self signMatrix_LA (tr.regular 51) (tr.distribution 51)
    rw [← tr.step 51, hlast] at he'
    exact he'
  refine ⟨(1-w 52 1, w 52 3), ?_, simplexA_of_balanced (tr.distribution 52) he⟩
  have hb := hend 1
  have hd := hend 3
  have hlo : (0.3628829:ℝ) ≤ v 1 := (show _ ≤ (out[1].lo : ℝ) by simpa only [Rat.cast_ofScientific] using (Rat.cast_le (K := ℝ)).mpr h1).trans hb.1
  have hhi : v 1 ≤ (0.3628834:ℝ) := hb.2.trans (by change (out[1].hi : ℝ) ≤ _; simpa only [Rat.cast_ofScientific] using (Rat.cast_le (K := ℝ)).mpr h2)
  have dlo : (0.2579951:ℝ) ≤ v 3 := (show _ ≤ (out[3].lo : ℝ) by simpa only [Rat.cast_ofScientific] using (Rat.cast_le (K := ℝ)).mpr h3).trans hd.1
  have dhi : v 3 ≤ (0.2579956:ℝ) := hd.2.trans (by change (out[3].hi : ℝ) ≤ _; simpa only [Rat.cast_ofScientific] using (Rat.cast_le (K := ℝ)).mpr h4)
  rw [hv']
  obtain ⟨ha,hb',hc,hd'⟩ := cycle_bounds
  simp only [Near, center, Prod.dist_eq, Real.dist_eq, max_le_iff, abs_le]
  constructor <;> constructor <;> linarith

def state (b : Bool) (s : Chart) := physicalA b (simplexA s.1 s.2)

theorem local_word {s : Chart} (h : Near s) (b : Bool) :
    CertifiedWord LA true (state b s) (phaseWord b) := by
  obtain ⟨hp,hd⟩ := near_bounds h
  obtain ⟨h1,h2,h3,h4⟩ := interior h
  have dist := (distribution_positive_simplexA h1 h2 h3 h4).1
  have hbox (i : Fin 4) : (box i).Contains (simplexA s.1 s.2 i) := by
    fin_cases i
    · simpa [box, simplexA] using
        Interval.sub_contains hp (by simpa using Interval.contains_point (1 / 2))
    · simpa [box, simplexA] using
        Interval.sub_contains (by simpa using Interval.contains_point 1) hp
    · simpa [box, simplexA] using
        Interval.sub_contains (by simpa using Interval.contains_point (1 / 2)) hd
    · simpa [box, simplexA] using hd
  have hw : CertifiedWord LA true (simplexA s.1 s.2) word0 := by
    rw [← matrix_signsA]
    exact Locking.replay_sound signsA dist hbox strict
  cases b with
  | false => exact hw
  | true =>
    change CertifiedWord LA true (simplexA s.1 s.2 ∘ reflectA) word1
    simpa only [word0_map_reflect_symm] using
      hw.reflected reflectA reflectA LA_reflection

theorem physical {s : Chart} (h : Near s) (b : Bool) :
    updateWord LA (phaseWord b) (state b s) = state (!b) (advance s) := by
  obtain ⟨h1,h2,h3,h4⟩ := interior h
  unfold state
  rw [normalizedStepA, advanceA, word0A_eq_branch _ _ h1 h2 h3 h4, simplexA_reflect]
  rfl

theorem strict_take {first a l} (hc : CertifiedWord LA first a l) (m : ℕ) :
    StrictWord LA (l.take m) a := by
  induction hc generalizing m with
  | nil => simp [StrictWord]
  | @cons flag v js k hr hg _ _ _ _ ih =>
    cases m with
    | zero => simp [StrictWord]
    | succ m =>
      rw [List.take_succ_cons]
      exact ⟨hr, fun k' hn => by linarith [hg k' hn], ih m⟩

def orbit (s : Chart) : ℕ → Chart
  | 0 => s
  | n+1 => advance (orbit s n)

theorem stays {s : Chart} (h : Near s) (n : ℕ) :
    Near (orbit s n) ∧ dist (orbit s n) center ≤ dist s center * (4/5)^n := by
  induction n with
  | zero => exact ⟨h, by simp [orbit]⟩
  | succ n ih =>
    have hb := contraction ih.1
    rw [orbit, pow_succ, ← mul_assoc]
    refine ⟨?_, hb.trans (mul_le_mul_of_nonneg_right ih.2 (by norm_num))⟩
    exact hb.trans (by have hh := ih.1; unfold Near at hh; linarith)

theorem limit {s : Chart} (h : Near s) : Tendsto (orbit s) atTop (𝓝 center) := by
  have ht : Tendsto (fun n : ℕ => dist s center * (4/5)^n) atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one
      (show (0:ℝ) ≤ 4/5 by norm_num) (by norm_num)).const_mul (dist s center)
  exact tendsto_iff_dist_tendsto_zero.mpr
    (squeeze_zero (fun _ => dist_nonneg) (fun n => (stays h n).2) ht)

def phase (n : ℕ) := decide (n%2 = 1)

theorem flip (n : ℕ) : phase (n+1) = !phase n := by
  by_cases h : n%2 = 1
  · simp [phase,h,show (n+1)%2 ≠ 1 by omega]
  · simp [phase,h,show (n+1)%2 = 1 by omega]

theorem follows (tr : Trajectory LA w j) {s : Chart} (h : Near s)
    (he : w 52 = simplexA s.1 s.2) (n : ℕ) :
    w (52 + n*5) = state (phase n) (orbit s n) := by
  induction n with
  | zero => exact he
  | succ n ih =>
    have hs := (stays h n).1
    have hw := strict_take (local_word hs (phase n)) 5
    rw [← phaseWord_length (phase n), List.take_length, ← ih] at hw
    have hend := strictWord_endpoint tr hw
    rw [phaseWord_length, ih, physical hs] at hend
    rw [show 52 + (n+1)*5 = 52+n*5+5 by omega, flip, orbit]
    exact hend

def observe (b : Bool) (m : ℕ) (s : Chart) :=
  updateWord LA ((phaseWord b).take m) (state b s)

theorem partial_step (tr : Trajectory LA w j) {s : Chart} (h : Near s)
    (he : w 52 = simplexA s.1 s.2) (n m : ℕ) (hm : m ≤ 5) :
    w (52 + n*5 + m) = observe (phase n) m (orbit s n) := by
  have ih := follows tr h he n
  have hw := strict_take (local_word (stays h n).1 (phase n)) m
  rw [← ih] at hw
  have hend := strictWord_endpoint tr hw
  rw [List.length_take, phaseWord_length, min_eq_left hm, ih] at hend
  exact hend

theorem continuous_observe (b : Bool) (m : ℕ) : ContinuousAt (observe b m) center := by
  have hc : Continuous (fun s : Chart => simplexA s.1 s.2) := by
    apply continuous_pi
    intro i
    fin_cases i <;> simp [simplexA] <;> fun_prop
  have hst : Continuous (state b) := by
    cases b
    · exact hc
    · exact continuous_pi (fun i => (continuous_apply (reflectA i)).comp hc)
  exact ContinuousAt.comp (f := state b) (continuousAt_updateWord signMatrix_LA
    (strict_take (local_word (show Near center by norm_num [Near]) b) m)) hst.continuousAt

theorem finite (tr : Trajectory LA w j) {s : Chart} (h : Near s)
    (he : w 52 = simplexA s.1 s.2) : FiniteCycle w := by
  apply GlobalConvergence.cycle_of_shift (a := 52) (h := 10) (by decide)
    (fun i => observe (phase (i.val/5)) (i.val%5) center)
  intro i
  have ht : Tendsto (fun k : ℕ => 2*k+i.val/5) atTop atTop :=
    tendsto_atTop_mono (fun k => by simp only [id]; omega) tendsto_id
  refine ((continuous_observe _ _).tendsto.comp ((limit h).comp ht)).congr'
    (Eventually.of_forall ?_)
  intro k
  have hh := partial_step tr h he (2*k+i.val/5) (i.val%5) (by omega)
  rw [show phase (2*k+i.val/5) = phase (i.val/5) by unfold phase; congr 2; omega,
    show 52+(2*k+i.val/5)*5+i.val%5 = 52+k*10+i.val by omega] at hh
  exact hh.symm

theorem cycles : Cycles LA := by
  obtain ⟨w,j,h0,tr,pr⟩ := first_order
  obtain ⟨s,hs,he⟩ := enter tr pr h0
  exact ⟨w,j,Fin.val,Fin.val_injective,h0,tr,pr,finite tr hs he⟩

end
end AdaBoost.GlobalReduction.Gadget

namespace AdaBoost.GlobalReduction
namespace Four

theorem one_cycle : Cycles (matrix one) := by
  let e : R ≃ R := Equiv.swap 0 1
  have hc : Cycles (reorder LA e) := by
    apply liftRows e.symm
    have he : reorder (reorder LA e) e.symm = LA := by
      funext i
      simp [reorder]
    rw [he]
    exact Gadget.cycles
  let c : R → Finset R := ![{0},{2,3},{1,2},{1,3}]
  refine table c ?_ ?_ ?_ ?_ hc
  · unfold c; decide
  · unfold c; decide
  · unfold c; decide
  · intro i j
    fin_cases i <;> fin_cases j <;>
      norm_num [c, reorder, LA, e, Equiv.swap_apply_def]

theorem reduced : ReducedCases (Fin 4) := of_one one_cycle
end Four

variable {I J : Type*} [Fintype I] [Nonempty I] [Fintype J] [Nonempty J]

/-- Every positive-margin game on at most four rows has a cycling fixed tie order. -/
theorem throughFour (hI : Fintype.card I ≤ 4) {M : I → J → ℝ}
    (hs : SignMatrix M) (hn : ∀ j, ∃ i, M i j = -1)
    (hm : 0 < weakLearningMargin M) : Cycles M := by
  by_cases hsmall : Fintype.card I ≤ 3
  · exact throughThree hsmall hs hn hm
  let e : I ≃ Fin 4 := Fintype.equivFinOfCardEq (by omega)
  apply liftRows e
  refine reduction_of_positive (fun i j => hs (e.symm i) j) ?_ ?_ Four.reduced
  · intro j
    obtain ⟨i, hi⟩ := hn j
    exact ⟨e i, by simpa [reorder] using hi⟩
  · intro w hw
    obtain ⟨j, hj⟩ := positiveEdge_of_margin hs hm _ (distribution_comp e hw)
    exact ⟨j, by simpa only [edge_reorder] using hj⟩

/-- Only the five- and six-row certificate proofs remain as hypotheses. -/
theorem throughSix_of_five_and_six (five : ReducedCases (Fin 5)) (six : ReducedCases (Fin 6))
    (hI : Fintype.card I ≤ 6) {M : I → J → ℝ}
    (hs : SignMatrix M) (hn : ∀ j, ∃ i, M i j = -1)
    (hm : 0 < weakLearningMargin M) : Cycles M := by
  refine throughSix_of_four_to_six ?_ hI hs hn hm
  intro n hlo hhi
  interval_cases n
  · exact Four.reduced
  · exact five
  · exact six

end AdaBoost.GlobalReduction
