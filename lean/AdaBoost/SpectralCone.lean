import AdaBoost.ConcreteCone
import AdaBoost.AlgebraSpectrum

/-! Instantiation of both sector certificates at the exact spectral directions. -/

namespace AdaBoost.ConcreteCone

open _root_.AdaBoost.Algebra

theorem thetaA_mem : Entry.thetaABounds.Contains slopeA := by
  have h := slopeA_bounds
  norm_num [Entry.thetaABounds, Interval.Contains] at h ⊢
  exact h

theorem etaB_mem : Entry.etaBBounds.Contains slopeB := by
  have h := slopeB_bounds
  norm_num [Entry.etaBBounds, Interval.Contains] at h ⊢
  exact h

theorem chiB_mem : Entry.chiBBounds.Contains slopeBE := by
  have h := slopeBE_bounds
  norm_num [Entry.chiBBounds, Interval.Contains] at h ⊢
  exact h

theorem spectral_certificateA :
    TaylorCertificate boundsA advanceA xA (vA slopeA) multiplierA := by
  apply certificateA (c := multiplierA) (θ := slopeA) thetaA_mem
  · exact ⟨by linarith only [multiplierA_bounds.1], by linarith only [multiplierA_bounds.2]⟩
  · simpa only [EigenA, centerA, baseA] using eigen_eq_A

set_option maxRecDepth 4000 in
theorem spectral_certificateB :
    TaylorCertificate boundsB advanceB xB (vB slopeB slopeBE) multiplierB := by
  apply certificateB (c := multiplierB) (η := slopeB) (χ := slopeBE) etaB_mem chiB_mem
  · exact ⟨by linarith only [multiplierB_bounds.1], by linarith only [multiplierB_bounds.2]⟩
  · simpa only [EigenB, centerB, baseB] using eigen_eq_B

end AdaBoost.ConcreteCone
