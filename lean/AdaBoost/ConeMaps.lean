import AdaBoost.ConeExpr
import AdaBoost.Algebra

/-!
# Reduced branch maps as checked rational expressions

The expressions below are evaluated by the same checker for linear
coefficients and quadratic remainders. The real semantics are identified
with the reduced five-update branch formulas in `AdaBoost.Algebra`.
-/

namespace AdaBoost.Algebra

private abbrev lit {n : ℕ} (q : ℚ) : ConeExpr (Fin n) := .lit q

def numeratorExprAP : ConeExpr (Fin 2) :=
  let p : ConeExpr (Fin 2) := .var 0
  let d : ConeExpr (Fin 2) := .var 1
  (lit 6) * p^4 - (lit 6) * p^3 * d + p^3
  - (lit 30) * p^2 * d^2 + (lit 14) * p^2 * d - (lit 2) * p^2
  - (lit 6) * p * d^3 + (lit 15) * p * d^2 - (lit 4) * p * d
  + (lit 4) * d^4 + (lit 2) * d^3 - (lit 2) * d^2

def denominatorExprAP : ConeExpr (Fin 2) :=
  let p : ConeExpr (Fin 2) := .var 0
  let d : ConeExpr (Fin 2) := .var 1
  (lit 8) * p^4 - (lit 8) * p^3 * d + (lit 2) * p^3
  - (lit 48) * p^2 * d^2 + (lit 22) * p^2 * d - (lit 3) * p^2
  - (lit 8) * p * d^3 + (lit 22) * p * d^2 - (lit 6) * p * d
  + (lit 8) * d^4 + (lit 2) * d^3 - (lit 3) * d^2

def exprAP : ConeExpr (Fin 2) := numeratorExprAP / denominatorExprAP

@[simp] theorem eval_exprAP (x : Fin 2 → ℝ) :
    ConeExpr.eval x exprAP = (branch0A (x 0, x 1)).1 := by
  simp [exprAP, numeratorExprAP, denominatorExprAP, branch0A, numeratorAP, denominatorAP]

def numeratorExprAD : ConeExpr (Fin 2) :=
  let p : ConeExpr (Fin 2) := .var 0
  let d : ConeExpr (Fin 2) := .var 1
  (lit 2) * p^3 * d - (lit 6) * p^2 * d^2 + p^2 * d
  + (lit 2) * p * d^3 + (lit 2) * d^4 - d^3

def denominatorExprAD : ConeExpr (Fin 2) :=
  let p : ConeExpr (Fin 2) := .var 0
  let d : ConeExpr (Fin 2) := .var 1
  (lit 2) * p^3 - (lit 24) * p^2 * d^2 + (lit 10) * p^2 * d
  - p^2 + (lit 6) * p * d^2 - (lit 2) * p * d
  + (lit 8) * d^4 - (lit 2) * d^3 - d^2

def exprAD : ConeExpr (Fin 2) := numeratorExprAD / denominatorExprAD

@[simp] theorem eval_exprAD (x : Fin 2 → ℝ) :
    ConeExpr.eval x exprAD = (branch0A (x 0, x 1)).2 := by
  simp [exprAD, numeratorExprAD, denominatorExprAD, branch0A, numeratorAD, denominatorAD]

def numeratorExprBP : ConeExpr (Fin 3) :=
  let p : ConeExpr (Fin 3) := .var 0
  let d : ConeExpr (Fin 3) := .var 1
  let e : ConeExpr (Fin 3) := .var 2
  (lit 6) * p^4 - (lit 6) * p^3 * d + p^3
  - (lit 30) * p^2 * d^2 - (lit 48) * p^2 * d * e + (lit 14) * p^2 * d
  - (lit 22) * p^2 * e^2 + (lit 8) * p^2 * e - (lit 2) * p^2
  - (lit 6) * p * d^3 - (lit 36) * p * d^2 * e + (lit 15) * p * d^2
  - (lit 46) * p * d * e^2 + (lit 30) * p * d * e - (lit 4) * p * d
  - (lit 16) * p * e^3 + (lit 15) * p * e^2 - (lit 4) * p * e
  + (lit 4) * d^4 + (lit 16) * d^3 * e + (lit 2) * d^3
  + (lit 20) * d^2 * e^2 + (lit 12) * d^2 * e - (lit 2) * d^2
  + (lit 8) * d * e^3 + (lit 18) * d * e^2 - (lit 4) * d * e
  + (lit 8) * e^3 - (lit 2) * e^2

def denominatorExprBP : ConeExpr (Fin 3) :=
  let p : ConeExpr (Fin 3) := .var 0
  let d : ConeExpr (Fin 3) := .var 1
  let e : ConeExpr (Fin 3) := .var 2
  (lit 8) * p^4 - (lit 8) * p^3 * d + (lit 2) * p^3
  - (lit 48) * p^2 * d^2 - (lit 72) * p^2 * d * e + (lit 22) * p^2 * d
  - (lit 32) * p^2 * e^2 + (lit 12) * p^2 * e - (lit 3) * p^2
  - (lit 8) * p * d^3 - (lit 56) * p * d^2 * e + (lit 22) * p * d^2
  - (lit 72) * p * d * e^2 + (lit 44) * p * d * e - (lit 6) * p * d
  - (lit 24) * p * e^3 + (lit 22) * p * e^2 - (lit 6) * p * e
  + (lit 8) * d^4 + (lit 32) * d^3 * e + (lit 2) * d^3
  + (lit 40) * d^2 * e^2 + (lit 16) * d^2 * e - (lit 3) * d^2
  + (lit 16) * d * e^3 + (lit 26) * d * e^2 - (lit 6) * d * e
  + (lit 12) * e^3 - (lit 3) * e^2

def exprBP : ConeExpr (Fin 3) := numeratorExprBP / denominatorExprBP

@[simp] theorem eval_exprBP (x : Fin 3 → ℝ) :
    ConeExpr.eval x exprBP = (branch0B (x 0, x 1, x 2)).1 := by
  simp [exprBP, numeratorExprBP, denominatorExprBP, branch0B, numeratorBP, denominatorBP]

def numeratorExprBD : ConeExpr (Fin 3) :=
  let p : ConeExpr (Fin 3) := .var 0
  let d : ConeExpr (Fin 3) := .var 1
  let e : ConeExpr (Fin 3) := .var 2
  (lit 2) * p^3 * d - (lit 6) * p^2 * d^2 - (lit 4) * p^2 * d * e
  + p^2 * d + (lit 2) * p * d^3 - (lit 2) * p * d * e^2
  + (lit 2) * d^4 + (lit 8) * d^3 * e - d^3
  + (lit 10) * d^2 * e^2 - (lit 2) * d^2 * e + (lit 4) * d * e^3
  - d * e^2

def denominatorExprBD : ConeExpr (Fin 3) :=
  let p : ConeExpr (Fin 3) := .var 0
  let d : ConeExpr (Fin 3) := .var 1
  let e : ConeExpr (Fin 3) := .var 2
  (lit 2) * p^3 - (lit 24) * p^2 * d^2 - (lit 24) * p^2 * d * e
  + (lit 10) * p^2 * d - (lit 8) * p^2 * e^2 + (lit 4) * p^2 * e
  - p^2 - (lit 24) * p * d^2 * e + (lit 6) * p * d^2
  - (lit 32) * p * d * e^2 + (lit 12) * p * d * e - (lit 2) * p * d
  - (lit 8) * p * e^3 + (lit 6) * p * e^2 - (lit 2) * p * e
  + (lit 8) * d^4 + (lit 32) * d^3 * e - (lit 2) * d^3
  + (lit 40) * d^2 * e^2 - d^2 + (lit 16) * d * e^3
  + (lit 6) * d * e^2 - (lit 2) * d * e + (lit 4) * e^3
  - e^2

def exprBD : ConeExpr (Fin 3) := numeratorExprBD / denominatorExprBD

@[simp] theorem eval_exprBD (x : Fin 3 → ℝ) :
    ConeExpr.eval x exprBD = (branch0B (x 0, x 1, x 2)).2.1 := by
  simp [exprBD, numeratorExprBD, denominatorExprBD, branch0B, numeratorBD, denominatorBD]

def numeratorExprBE : ConeExpr (Fin 3) :=
  let p : ConeExpr (Fin 3) := .var 0
  let d : ConeExpr (Fin 3) := .var 1
  let e : ConeExpr (Fin 3) := .var 2
  (lit 2) * p^3 * e + (lit 2) * p^2 * d * e - p^2 * e
  - (lit 6) * p * d^2 * e - (lit 8) * p * d * e^2 - (lit 2) * p * e^3
  + (lit 2) * d^3 * e + (lit 4) * d^2 * e^2 + d^2 * e
  + (lit 2) * d * e^3 + (lit 2) * d * e^2 + e^3

def denominatorExprBE : ConeExpr (Fin 3) :=
  let p : ConeExpr (Fin 3) := .var 0
  let d : ConeExpr (Fin 3) := .var 1
  let e : ConeExpr (Fin 3) := .var 2
  (lit 2) * p^3 - (lit 24) * p^2 * d^2 - (lit 24) * p^2 * d * e
  + (lit 10) * p^2 * d - (lit 8) * p^2 * e^2 + (lit 4) * p^2 * e
  - p^2 - (lit 24) * p * d^2 * e + (lit 6) * p * d^2
  - (lit 32) * p * d * e^2 + (lit 12) * p * d * e - (lit 2) * p * d
  - (lit 8) * p * e^3 + (lit 6) * p * e^2 - (lit 2) * p * e
  + (lit 8) * d^4 + (lit 32) * d^3 * e - (lit 2) * d^3
  + (lit 40) * d^2 * e^2 - d^2 + (lit 16) * d * e^3
  + (lit 6) * d * e^2 - (lit 2) * d * e + (lit 4) * e^3
  - e^2

def exprBE : ConeExpr (Fin 3) := numeratorExprBE / denominatorExprBE

@[simp] theorem eval_exprBE (x : Fin 3 → ℝ) :
    ConeExpr.eval x exprBE = (branch0B (x 0, x 1, x 2)).2.2 := by
  simp [exprBE, numeratorExprBE, denominatorExprBE, branch0B, numeratorBE, denominatorBE]

end AdaBoost.Algebra
