import Minimum.SevenDynamics
import Minimum.SevenRecovery
import Minimum.SevenLanding

namespace AdaBoost.Seven
set_option maxHeartbeats 600000
variable {w : ℕ → State} {j : ℕ → Choice} {t : ℕ} {b : Bool}

theorem tube_cover {x : State} (hx : Tube x) (hd : Distribution x) (hp : Positive x)
    (hz : edge matrix x 0 = 0) :
    ∃ i : Fin 456, Covers (ordinary i) x ∧ (i.val:ℝ) ≤ x 6 * 10000 := by
  obtain ⟨i,hl,hu⟩ := band (n:=456) (by decide) (v:=x 6 * 10000)
    (by have := hp 6; positivity) (by norm_num; linarith [hx.f])
  refine ⟨i,seed_sound hx hd hp hz ?_ ?_,hl⟩
  · norm_num; linarith [hx.e]
  · push_cast; exact ⟨hl,hu⟩

theorem incoming_cover {x : State} (hx : Tube x) (hd : Distribution x) (hp : Positive x)
    (hz : edge matrix x 0 = 0) (hi : potential true x ≤ 1 / 10^14)
    (hy : 11*x 4 ≤ 10*x 1) (hf : 246 ≤ x 6 * 10000) :
    ∃ i : Fin 105, Covers (incoming i) x := by
  obtain ⟨i,hl,hu⟩ := band (n:=105) (by decide) (v:=(x 6 * 10000-246)/2)
    (by linarith) (by norm_num; linarith [hx.f])
  refine ⟨i,seed_sound hx hd hp hz ?_ ?_⟩
  · simpa only [Int.cast_ofNat] using small_e hd hp hi hy hf
  · push_cast; constructor <;> linarith

def RegularChecks := ∀ i : Fin 456, localTest i = true
def SwitchChecks := ∀ i : Fin 105, switchTest i = true

theorem zone_lower (ok : RegularChecks) (tr : Run w j) (z : Zone w t b) :
    (1:ℝ)/100 ≤ if b then w t 1 else w t 4 := by
  have e : (if b then w t 1 else w t 4) = orient b (w t) 1 := by cases b <;> rfl
  rw [e]
  rcases z with ⟨hz,_,ht | ⟨n,p,hp,hr⟩⟩
  · obtain ⟨i,h,_⟩ := tube_cover ht (orient_dist b (tr.dist _))
      (orient_pos b (tr.positive _)) (orient_edge b hz)
    exact (cut h (ok i)).2.1
  · exact (recovery_lower hp hr).le

theorem switch_start (ok : SwitchChecks) (tr : Run w j)
    (hz : edge matrix (w t) 0 = 0) (hi : potential b (w t) ≤ 1/10^14)
    (ht : Tube (orient b (w t))) (hy : 11 * orient b (w t) 4 ≤ 10 * orient b (w t) 1)
    (hf : 246 ≤ orient b (w t) 6 * 10000) (e : j t = .inl (if b then 3 else 1)) :
    Zone w (t+5) (!b) ∧ Move j t (w t) (w (t+5)) b (!b) := by
  obtain ⟨i,hp⟩ := incoming_cover ht (orient_dist b (tr.dist _)) (orient_pos b (tr.positive _))
    (orient_edge b hz) (by rw [orient_pot]; exact hi) hy hf
  have test := ok i
  simp only [switchTest,pack_eq,Bool.and_eq_true] at test
  obtain ⟨hc,hj,_,he⟩ := five_sound tr (swap_covers hp) test.1 (fun _ => by cases b <;> exact e)
  have move := switch_move tr hy hf hj
  refine ⟨⟨he,next_potential tr hi move,.inr ⟨18,_,?_,test.2⟩⟩,move⟩
  exact compress_sound hc (orient_dist _ (tr.dist _)) (orient_edge _ he)

theorem zone_step (ok : RegularChecks) (fl : SwitchChecks) (tr : Run w j) (z : Zone w t b) :
    ∃ d, Zone w (t+5) d ∧ Move j t (w t) (w (t+5)) b d := by
  rcases z with ⟨hz,hi,ht | ⟨n,p,hp,hr⟩⟩
  · obtain ⟨i,hp,hl⟩ := tube_cover ht (orient_dist b (tr.dist _))
      (orient_pos b (tr.positive _)) (orient_edge b hz)
    obtain ⟨h1,_,hy,stay,flip⟩ := cut hp (ok i)
    rcases first_sound tr hp h1 with e|e
    · obtain ⟨win,closed⟩ := stay (gap_pos tr e)
      obtain ⟨hc,hj,hg,he⟩ := five_sound tr hp win (fun _ => e)
      have move := repeat_move hj hg
      exact ⟨b,⟨he,next_potential tr hi move,.inl (inside_sound hc (orient_pos _ (tr.positive _)) closed)⟩,move⟩
    · have hu : (246:ℝ) ≤ i.val := by exact_mod_cast flip (gap_neg tr e)
      exact ⟨!b,switch_start fl tr hz hi ht hy (hu.trans hl) e⟩
  · obtain ⟨q,hq,valid,hj,hg,he⟩ := recovery_step tr hp hr
    have move := repeat_move hj hg
    refine ⟨b,⟨he,next_potential tr hi move,?_⟩,move⟩
    cases n with
    | zero => exact .inl (inside_sound hq (orient_pos _ (tr.positive _)) valid)
    | succ k => exact .inr ⟨k,q,hq,valid⟩

theorem no_cycle_checked (ok : RegularChecks) (fl : SwitchChecks) (tr : Run w j) :
    ¬ FiniteCycle w := by
  obtain ⟨a,hl,hz⟩ := tr.entry
  obtain ⟨ht,hi⟩ := landed hl
  exact tr.no_cycle_of_region a id (Zone w) (c:=1/100) (g:=3/2) (ε:=246/10000) (q:=9/10)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    ⟨true,hz,hi,.inl ht⟩ (fun _ _ => zone_lower ok tr) (fun _ _ => zone_step ok fl tr)

end AdaBoost.Seven
