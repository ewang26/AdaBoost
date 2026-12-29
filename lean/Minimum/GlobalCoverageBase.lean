import Minimum.GlobalReduction
import Minimum.GlobalPrefix

namespace AdaBoost.GlobalCoverage
open GlobalReduction

abbrev Mask (n : ℕ) := Finset (Fin n)
abbrev Family (n : ℕ) := Finset (Mask n)

variable {n : ℕ}

def mask (n h : ℕ) : Mask n :=
  Finset.univ.filter (fun i => GlobalPrefix.bad h i)

def familyOf (n : ℕ) (e : GlobalPrefix.Entry) : Family n :=
  (e.columns.toList.map (mask n)).toFinset

def entries (n : ℕ) : List GlobalPrefix.Entry :=
  (GlobalPrefix.records.filterMap GlobalPrefix.decode).filter (fun e => e.rows == n)

def W (n : ℕ) : Finset (Family n) := ((entries n).map (familyOf n)).toFinset

theorem mem_W {G : Family n} : G ∈ W n ↔
    ∃ e ∈ entries n, familyOf n e = G := by simp [W]

theorem entries_land {e : GlobalPrefix.Entry} (he : e ∈ entries n) :
    e.rows = n ∧ GlobalPrefix.Landed e := by
  obtain ⟨h,hrows⟩ := List.mem_filter.mp he
  obtain ⟨s,hs,hd⟩ := List.mem_filterMap.mp h
  obtain ⟨e',hd',hl⟩ := GlobalPrefix.all_land.2 s hs
  rw [hd] at hd'
  cases hd'
  exact ⟨eq_of_beq hrows,hl⟩

end AdaBoost.GlobalCoverage
