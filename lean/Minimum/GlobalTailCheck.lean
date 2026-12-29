import Minimum.GlobalCases
namespace AdaBoost.Grid
def hints : List String :=
  ((include_str "data/tail-data.txt").splitOn "\n").filter (!·.isEmpty)

set_option maxRecDepth 500000 in
theorem verified : verify cases56 hints = true := by native_decide

end AdaBoost.Grid
