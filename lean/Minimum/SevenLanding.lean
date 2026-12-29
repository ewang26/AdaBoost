import Minimum.SevenTube
import Minimum.SevenInvariant
import Minimum.SevenPrefixProof

/-! All four verified opening boxes enter the HEAJD chart with sufficiently
small potential. The preceding D update gives the separate half-mass identity. -/
namespace AdaBoost.Seven
open AdaBoost.Seven.Dyad
namespace Replay

def interval (a : Fin 4) (i : Fin 7) : D :=
  raw (target a).lo[i.val] (target a).hi[i.val] (target a).S

def initial (a : Fin 4) : Forms := fun i => Form.const (interval a i)

def initialPotential (a : Fin 4) : D :=
  let x := interval a
  x 2 * x 6 * x 1 / (x 0 * x 0 * x 4)

theorem verified : ∀ a : Fin 4,
    (∀ i : Fin 7, 0 < (target a).lo[i.val]) ∧
    inside (initial a) = true ∧ within (initialPotential a) 0 1 (10^14) = true := by
  native_decide

variable {a : Fin 4} {x : State}

theorem entry_has (h : GlobalPrefix.Contains (target a) x) (i : Fin 7) :
    Has (interval a i) (x i) := by
  apply raw_has
  rw [mul_comm]
  simpa only [Int.cast_natCast] using h.2 i

theorem entry_positive (h : GlobalPrefix.Contains (target a) x) : Positive x := by
  intro i
  have h₁ : 0 < ((target a).lo[i.val] : ℝ) := by exact_mod_cast (verified a).1 i
  exact pos_of_mul_pos_right (h₁.trans_le (h.2 i).1) (Nat.cast_nonneg _)

theorem entry_cover (h : GlobalPrefix.Contains (target a) x) : Covers (initial a) x := by
  exact ⟨fun _ => 0,fun _ => by norm_num,fun i => fits_const (entry_has h i)⟩

theorem entry_bound (h : GlobalPrefix.Contains (target a) x) :
    potential true x ≤ 1 / 10^14 := by
  have hh := entry_has h
  have hx : Has (initialPotential a) (potential true x) := by
    rw [potential,pow_two]
    exact (((hh 2).mul (hh 6)).mul (hh 1)).div (((hh 0).mul (hh 0)).mul (hh 4))
  have ok := (verified a).2.2
  simp only [within,Bool.and_eq_true,decide_eq_true_eq] at ok
  have upper := (hx ok.1).2
  have hi : (10:ℝ)^14 * (initialPotential a).hi ≤ (1:ℝ) * S := by exact_mod_cast ok.2.2
  rw [le_div_iff₀ (by positivity : (0:ℝ) < 10^14)]
  apply le_of_mul_le_mul_right _ s_pos
  linarith only [hi,mul_le_mul_of_nonneg_left upper (by positivity : (0:ℝ) ≤ 10^14)]

end Replay

theorem landed {x : State} (h : Replay.Landed x) : Tube x ∧ potential true x ≤ 1 / 10^14 := by
  obtain ⟨a,ha⟩ := h
  exact ⟨inside_sound (Replay.entry_cover ha) (Replay.entry_positive ha) (Replay.verified a).2.1,
    Replay.entry_bound ha⟩

end AdaBoost.Seven
