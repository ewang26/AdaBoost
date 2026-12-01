import AdaBoost.Jet
import Mathlib.LinearAlgebra.Pi

/-!
# Rational branch expressions and their checked directional decomposition
-/

namespace AdaBoost

inductive ConeExpr (ι : Type*) where
  | lit (q : ℚ)
  | var (i : ι)
  | add (a b : ConeExpr ι)
  | neg (a : ConeExpr ι)
  | mul (a b : ConeExpr ι)
  | div (a b : ConeExpr ι)

namespace ConeExpr

instance : Add (ConeExpr ι) := ⟨.add⟩
instance : Neg (ConeExpr ι) := ⟨.neg⟩
instance : Sub (ConeExpr ι) := ⟨fun a b => .add a (.neg b)⟩
instance : Mul (ConeExpr ι) := ⟨.mul⟩
instance : Div (ConeExpr ι) := ⟨.div⟩
instance (k : ℕ) : OfNat (ConeExpr ι) k := ⟨.lit k⟩

def pow (a : ConeExpr ι) : ℕ → ConeExpr ι
  | 0 => .lit 1
  | k + 1 => pow a k * a

instance : Pow (ConeExpr ι) ℕ := ⟨pow⟩

noncomputable def eval (u : ι → ℝ) : ConeExpr ι → ℝ
  | .lit q => q
  | .var i => u i
  | .add a b => eval u a + eval u b
  | .neg a => -eval u a
  | .mul a b => eval u a * eval u b
  | .div a b => eval u a / eval u b

@[simp] theorem eval_lit (u : ι → ℝ) (q : ℚ) : eval u (.lit q) = q := rfl
@[simp] theorem eval_var (u : ι → ℝ) (i : ι) : eval u (.var i) = u i := rfl
@[simp] theorem eval_add (u : ι → ℝ) (a b : ConeExpr ι) :
    eval u (a+b) = eval u a + eval u b := rfl
@[simp] theorem eval_neg (u : ι → ℝ) (a : ConeExpr ι) :
    eval u (-a) = -eval u a := rfl
@[simp] theorem eval_sub (u : ι → ℝ) (a b : ConeExpr ι) :
    eval u (a-b) = eval u a - eval u b := by simp [sub_eq_add_neg]; rfl
@[simp] theorem eval_mul (u : ι → ℝ) (a b : ConeExpr ι) :
    eval u (a*b) = eval u a * eval u b := rfl
@[simp] theorem eval_div (u : ι → ℝ) (a b : ConeExpr ι) :
    eval u (a/b) = eval u a / eval u b := rfl
@[simp] theorem eval_pow (u : ι → ℝ) (a : ConeExpr ι) (k : ℕ) :
    eval u (a^k) = eval u a ^ k := by
  induction k with
  | zero =>
    change eval u (.lit 1) = _
    simp
  | succ k ih =>
    change eval u (pow a k * a) = _
    rw [eval_mul, ← show a^k = pow a k from rfl, ih, pow_succ]

noncomputable def jet (x : ℝ) (u : ι → TaylorJet ℝ) : ConeExpr ι → TaylorJet ℝ
  | .lit q => TaylorJet.constant q
  | .var i => u i
  | .add a b => TaylorJet.addWith (· + ·) (jet x u a) (jet x u b)
  | .neg a => TaylorJet.negWith Neg.neg (jet x u a)
  | .mul a b => TaylorJet.mulWith (· + ·) (· * ·) x (jet x u a) (jet x u b)
  | .div a b => TaylorJet.divWith (· + ·) (· - ·) (· * ·) (· / ·) x (jet x u a) (jet x u b)

def check (X : Interval) (u : ι → TaylorJet Interval) : ConeExpr ι → Option (TaylorJet Interval)
  | .lit q => some ⟨Interval.point q, Interval.point 0, Interval.point 0⟩
  | .var i => some (u i)
  | .add a b => do
    let A ← check X u a
    let B ← check X u b
    return A.addI B
  | .neg a => do
    let A ← check X u a
    return A.negI
  | .mul a b => do
    let A ← check X u a
    let B ← check X u b
    return TaylorJet.mulI X A B
  | .div a b => do
    let A ← check X u a
    let B ← check X u b
    TaylorJet.divI X A B

/-- A successful check provides both enclosure and exact evaluation. -/
theorem check_sound {X : Interval} {x : ℝ} {U : ι → TaylorJet Interval}
    {u : ι → TaylorJet ℝ} (hx : X.Contains x) (hu : ∀ i, (U i).Contains (u i))
    (expr : ConeExpr ι) {J : TaylorJet Interval} (hJ : check X U expr = some J) :
    J.Contains (jet x u expr) ∧
      TaylorJet.value x (jet x u expr) = eval (fun i => TaylorJet.value x (u i)) expr := by
  induction expr generalizing J with
  | lit q =>
    have he := Option.some.inj hJ
    subst J
    exact ⟨⟨Interval.contains_point q, by simpa [jet, TaylorJet.constant] using Interval.contains_point (0 : ℚ),
      by simpa [jet, TaylorJet.constant] using Interval.contains_point (0 : ℚ)⟩,
      TaylorJet.value_constant ..⟩
  | var i =>
    have he := Option.some.inj hJ
    subst J
    exact ⟨hu i, rfl⟩
  | add a b iha ihb =>
    cases ha : check X U a with
    | none => simp [check, ha] at hJ
    | some A =>
      cases hb : check X U b with
      | none => simp [check, ha, hb] at hJ
      | some B =>
        have he : A.addI B = J := by simpa [check, ha, hb] using hJ
        subst J
        exact ⟨TaylorJet.addI_contains (iha ha).1 (ihb hb).1, by
          simp only [jet, TaylorJet.value_add, (iha ha).2, (ihb hb).2, eval]⟩
  | neg a iha =>
    cases ha : check X U a with
    | none => simp [check, ha] at hJ
    | some A =>
      have he : A.negI = J := by simpa [check, ha] using hJ
      subst J
      exact ⟨TaylorJet.negI_contains (iha ha).1, by
        simp only [jet, TaylorJet.value_neg, (iha ha).2, eval]⟩
  | mul a b iha ihb =>
    cases ha : check X U a with
    | none => simp [check, ha] at hJ
    | some A =>
      cases hb : check X U b with
      | none => simp [check, ha, hb] at hJ
      | some B =>
        have he : TaylorJet.mulI X A B = J := by simpa [check, ha, hb] using hJ
        subst J
        exact ⟨TaylorJet.mulI_contains hx (iha ha).1 (ihb hb).1, by
          simp only [jet, TaylorJet.value_mul, (iha ha).2, (ihb hb).2, eval]⟩
  | div a b iha ihb =>
    cases ha : check X U a with
    | none => simp [check, ha] at hJ
    | some A =>
      cases hb : check X U b with
      | none => simp [check, ha, hb] at hJ
      | some B =>
        have he : TaylorJet.divI X A B = some J := by simpa [check, ha, hb] using hJ
        obtain ⟨hJ, h0, hv⟩ := TaylorJet.divI_contains hx (iha ha).1 (ihb hb).1 he
        exact ⟨hJ, by
          simp only [jet, TaylorJet.value_div _ _ _ h0 hv, (iha ha).2, (ihb hb).2, eval]⟩

/-- The linear term is a linear functional of the direction at a fixed base. -/
noncomputable def linearPart (p : ι → ℝ) : ConeExpr ι → (ι → ℝ) →ₗ[ℝ] ℝ
  | .lit _ => 0
  | .var i => LinearMap.proj i
  | .add a b => linearPart p a + linearPart p b
  | .neg a => -linearPart p a
  | .mul a b => eval p a • linearPart p b + eval p b • linearPart p a
  | .div a b => (eval p b)⁻¹ • (linearPart p a - (eval p a / eval p b) • linearPart p b)

theorem jet_affine_base_linear (x : ℝ) (p v : ι → ℝ) (expr : ConeExpr ι) :
    (jet x (fun i => TaylorJet.affine (p i) (v i)) expr).base = eval p expr ∧
    (jet x (fun i => TaylorJet.affine (p i) (v i)) expr).linear = linearPart p expr v := by
  induction expr with
  | lit q => simp [jet, TaylorJet.constant, eval, linearPart]
  | var i => simp [jet, TaylorJet.affine, eval, linearPart]
  | add a b iha ihb =>
    simp [jet, TaylorJet.addWith, eval, linearPart, iha.1, iha.2, ihb.1, ihb.2]
  | neg a iha => simp [jet, TaylorJet.negWith, eval, linearPart, iha.1, iha.2]
  | mul a b iha ihb =>
    simp [jet, TaylorJet.mulWith, eval, linearPart, iha.1, iha.2, ihb.1, ihb.2, smul_eq_mul]
    ring
  | div a b iha ihb =>
    simp [jet, TaylorJet.divWith, eval, linearPart, iha.1, iha.2, ihb.1, ihb.2, smul_eq_mul]
    rw [div_eq_mul_inv (_ - _)]
    ring

/-- A checked residual enclosure gives an exact first-order expansion. -/
theorem check_expand {X : Interval} {x : ℝ} {P V : ι → Interval}
    {p v : ι → ℝ} (hx : X.Contains x) (hp : ∀ i, (P i).Contains (p i))
    (hv : ∀ i, (V i).Contains (v i)) (expr : ConeExpr ι) {J : TaylorJet Interval}
    (hJ : check X (fun i => ⟨P i, V i, Interval.point 0⟩) expr = some J) :
    ∃ err : ℝ, J.remainder.Contains err ∧
      eval (fun i => p i + x*v i) expr = eval p expr + x * linearPart p expr v + x^2 * err := by
  let u := fun i => TaylorJet.affine (p i) (v i)
  have hencl (i : ι) : (⟨P i, V i, Interval.point 0⟩ : TaylorJet Interval).Contains (u i) :=
    ⟨hp i, hv i, by simpa [u, TaylorJet.affine] using Interval.contains_point (0 : ℚ)⟩
  obtain ⟨hB, he⟩ := check_sound hx hencl expr hJ
  obtain ⟨hbase, hlin⟩ := jet_affine_base_linear x p v expr
  refine ⟨(jet x u expr).remainder, hB.2.2, ?_⟩
  have heval : (fun i => TaylorJet.value x (u i)) = (fun i => p i + x*v i) := by
    funext i
    exact TaylorJet.value_affine ..
  rw [heval] at he
  simpa only [u, TaylorJet.value, hbase, hlin] using he.symm

/-- Whether the checker encloses a quadratic coefficient in `[-K,K]`. -/
def quadraticBound (expr : ConeExpr ι) (X : Interval) (base velocity : ι → Interval) (K : ℚ) : Bool :=
  match check X (fun i => ⟨base i, velocity i, Interval.point 0⟩) expr with
  | none => false
  | some J => decide (-K ≤ J.remainder.lo ∧ J.remainder.hi ≤ K)

theorem quadraticBound_sound {expr : ConeExpr ι} {X : Interval} {x : ℝ}
    {base velocity : ι → Interval} {p v : ι → ℝ} {K : ℚ}
    (hx : X.Contains x) (hp : ∀ i, (base i).Contains (p i))
    (hv : ∀ i, (velocity i).Contains (v i))
    (hc : quadraticBound expr X base velocity K = true) :
    ∃ err : ℝ, |err| ≤ (K : ℝ) ∧
      eval (fun i => p i + x*v i) expr = eval p expr + x * linearPart p expr v + x^2 * err := by
  unfold quadraticBound at hc
  split at hc
  next => contradiction
  next J hJ =>
    have h := of_decide_eq_true hc
    obtain ⟨err, herr, hexpand⟩ := check_expand hx hp hv expr hJ
    refine ⟨err, abs_le.mpr ⟨?_, ?_⟩, hexpand⟩
    · exact (by exact_mod_cast h.1 : -(K : ℝ) ≤ (J.remainder.lo : ℝ)).trans herr.1
    · exact herr.2.trans (by exact_mod_cast h.2)

/-- Check an enclosure for one entry of the exact linear coefficient. -/
def linearIn (expr : ConeExpr ι) (base velocity : ι → Interval) (bound : Interval) : Bool :=
  match check (Interval.point 0) (fun i => ⟨base i, velocity i, Interval.point 0⟩) expr with
  | none => false
  | some J => decide (bound.lo ≤ J.linear.lo ∧ J.linear.hi ≤ bound.hi)

theorem linearIn_sound {expr : ConeExpr ι} {base velocity : ι → Interval} {p v : ι → ℝ}
    {bound : Interval} (hp : ∀ i, (base i).Contains (p i))
    (hv : ∀ i, (velocity i).Contains (v i)) (hc : linearIn expr base velocity bound = true) :
    bound.Contains (linearPart p expr v) := by
  unfold linearIn at hc
  split at hc
  next => contradiction
  next J hJ =>
    have h := of_decide_eq_true hc
    have hz : (Interval.point 0).Contains (0 : ℝ) := by
      simpa using Interval.contains_point (0 : ℚ)
    have hj (i : ι) : (⟨base i, velocity i, Interval.point 0⟩ : TaylorJet Interval).Contains
        (TaylorJet.affine (p i) (v i)) :=
      ⟨hp i, hv i, by simpa [TaylorJet.affine] using Interval.contains_point (0 : ℚ)⟩
    have hh := (check_sound hz hj expr hJ).1.2.1
    rw [(jet_affine_base_linear 0 p v expr).2] at hh
    exact ⟨(by exact_mod_cast h.1 : (bound.lo : ℝ) ≤ (J.linear.lo : ℝ)).trans hh.1,
      hh.2.trans (by exact_mod_cast h.2)⟩

end ConeExpr
end AdaBoost
