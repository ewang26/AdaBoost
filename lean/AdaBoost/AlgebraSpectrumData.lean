import AdaBoost.AlgebraSpectrum

namespace AdaBoost.Algebra

noncomputable section

set_option maxRecDepth 8000
set_option maxHeartbeats 8000000



/-! The exact coefficients can also be evaluated as polynomials in the cycle
root. These reductions are checked after multiplying by the nonzero
denominators, with the cycle polynomial providing the remainder relation. -/

private theorem denominatorAP_ne_cycle : denominatorAP cycleP cycleD ≠ 0 := by
  linarith only [denominatorAP_bounds.1]

private theorem denominatorAD_ne_cycle : denominatorAD cycleP cycleD ≠ 0 := by
  linarith only [denominatorAD_bounds.1]

private def numeratorDerivativeA00 (p d : ℝ) : ℝ :=
  4 * p^6 - 96 * p^5 * d^2 + 40 * p^5 * d
  - 4 * p^5 + 48 * p^4 * d^3 + 28 * p^4 * d^2
  - 16 * p^4 * d + p^4 + 64 * p^3 * d^4
  - 32 * p^3 * d^3 - 16 * p^3 * d^2 + 4 * p^3 * d
  - 96 * p^2 * d^5 + 92 * p^2 * d^4 - 36 * p^2 * d^3
  + 8 * p^2 * d^2 - 96 * p * d^6 + 120 * p * d^5
  - 52 * p * d^4 + 8 * p * d^3 - 16 * d^7
  + 36 * d^6 - 20 * d^5 + 3 * d^4

def reducedA00 (p : ℝ) : ℝ :=
  - 896 * p^6 + 2112 * p^5 - 1360 * p^4
  - 192 * p^3 + 458 * p^2 - 136 * p
  + 13

theorem coeffA00_reduced : coeffA 0 0 = reducedA00 cycleP := by
  have hBasis : (fun k => (basisA 0 k : ℝ)) = ![1,0] := by
    funext k
    fin_cases k <;> norm_num [basisA]
  have heN : ConeExpr.eval baseA numeratorExprAP = numeratorAP cycleP cycleD := by
    simp [baseA, numeratorExprAP, numeratorAP]
  have heD : ConeExpr.eval baseA denominatorExprAP = denominatorAP cycleP cycleD := by
    simp [baseA, denominatorExprAP, denominatorAP]
  have hN : ConeExpr.linearPart baseA numeratorExprAP ![1,0] =
      24 * cycleP^3 - 18 * cycleP^2 * cycleD + 3 * cycleP^2
    - 60 * cycleP * cycleD^2 + 28 * cycleP * cycleD - 4 * cycleP
    - 6 * cycleD^3 + 15 * cycleD^2 - 4 * cycleD := by
    simp [baseA, numeratorExprAP, lp_lit, lp_var, lp_add, lp_sub, lp_mul, lp_power]
    ring
  have hD : ConeExpr.linearPart baseA denominatorExprAP ![1,0] =
      32 * cycleP^3 - 24 * cycleP^2 * cycleD + 6 * cycleP^2
    - 96 * cycleP * cycleD^2 + 44 * cycleP * cycleD - 6 * cycleP
    - 8 * cycleD^3 + 22 * cycleD^2 - 6 * cycleD := by
    simp [baseA, denominatorExprAP, lp_lit, lp_var, lp_add, lp_sub, lp_mul, lp_power]
    ring
  have hQ : denominatorAP cycleP cycleD ≠ 0 := denominatorAP_ne_cycle
  have hr : coeffA 0 0 =
      numeratorDerivativeA00 cycleP cycleD / (denominatorAP cycleP cycleD)^2 := by
    rw [coeffA, hBasis]
    change ConeExpr.linearPart baseA exprAP _ = _
    rw [exprAP, lp_div, heN, heD, hN, hD]
    field_simp [hQ]
    unfold numeratorDerivativeA00 denominatorAP numeratorAP
    ring
  rw [hr, div_eq_iff (pow_ne_zero _ hQ)]
  have hp := cycleP_root
  unfold numeratorDerivativeA00 reducedA00 cycleD cycleDFromP denominatorAP
  unfold cyclePolynomial at hp
  linear_combination (264452523040700131966976 * cycleP^47 - 4590140221349295147712512 * cycleP^46 + 37552258271779418739310592 * cycleP^45
      - 192084617873964253889691648 * cycleP^44 + 686638875011065539186393088 * cycleP^43 - 1814035103334286544747888640 * cycleP^42
      + 3645562257949491876977442816 * cycleP^41 - 5629171463481455094051897344 * cycleP^40 + 6610961758353080253067296768 * cycleP^39
      - 5631209822648762100319518720 * cycleP^38 + 2917537213330285365399912448 * cycleP^37 + 64789977080763659315052544 * cycleP^36
      - 1770272083191190267428339712 * cycleP^35 + 1784477025738949651005964288 * cycleP^34 - 873778922164675258909458432 * cycleP^33
      + 41725856146124932214947840 * cycleP^32 + 272128396132867934422827008 * cycleP^31 - 209775285360074635914248192 * cycleP^30
      + 65629121054119697512923136 * cycleP^29 + 10846840258000217719177216 * cycleP^28 - 21077363404814684174417920 * cycleP^27
      + 9602059424495533293568000 * cycleP^26 - 1258652011101836267225088 * cycleP^25 - 952962142130026663903232 * cycleP^24
      + 654654535098199040851968 * cycleP^23 - 175357076255021656440832 * cycleP^22 - 3620870454321965170688 * cycleP^21
      + 22075472829577009561600 * cycleP^20 - 9022368944974051934208 * cycleP^19 + 1546259361781243707392 * cycleP^18
      + 204746456769306165248 * cycleP^17 - 212096003086123597824 * cycleP^16 + 65430591662100840448 * cycleP^15
      - 9141261266578415616 * cycleP^14 - 1043155364849049600 * cycleP^13 + 941123446623518720 * cycleP^12
      - 270521441540931072 * cycleP^11 + 43420564951746816 * cycleP^10 - 1578211974232704 * cycleP^9
      - 1379814093538976 * cycleP^8 + 503904194063872 * cycleP^7 - 108405784999288 * cycleP^6
      + 17126413908592 * cycleP^5 - 2086771291410 * cycleP^4 + 196134803856 * cycleP^3
      - 13742971272 * cycleP^2 + (2631699477 / 4) * cycleP - (68004765 / 4)) * hp

private def numeratorDerivativeA01 (p d : ℝ) : ℝ :=
  96 * p^6 * d - 24 * p^6 - 48 * p^5 * d^2
  - 48 * p^5 * d + 12 * p^5 - 64 * p^4 * d^3
  + 24 * p^4 * d^2 + 8 * p^4 * d + 96 * p^3 * d^4
  - 48 * p^3 * d^3 + 20 * p^3 * d^2 - 4 * p^3 * d
  + 96 * p^2 * d^5 - 120 * p^2 * d^4 + 56 * p^2 * d^3
  - 10 * p^2 * d^2 + 16 * p * d^6 - 64 * p * d^5
  + 40 * p * d^4 - 8 * p * d^3 - 8 * d^6
  + 8 * d^5 - 2 * d^4

def reducedA01 (p : ℝ) : ℝ :=
  1152 * p^6 - 2496 * p^5 + 1712 * p^4
  - 384 * p^3 + 26 * p^2 + 12 * p
  - 16

theorem coeffA01_reduced : coeffA 0 1 = reducedA01 cycleP := by
  have hBasis : (fun k => (basisA 1 k : ℝ)) = ![0,1] := by
    funext k
    fin_cases k <;> norm_num [basisA]
  have heN : ConeExpr.eval baseA numeratorExprAP = numeratorAP cycleP cycleD := by
    simp [baseA, numeratorExprAP, numeratorAP]
  have heD : ConeExpr.eval baseA denominatorExprAP = denominatorAP cycleP cycleD := by
    simp [baseA, denominatorExprAP, denominatorAP]
  have hN : ConeExpr.linearPart baseA numeratorExprAP ![0,1] =
      - 6 * cycleP^3 - 60 * cycleP^2 * cycleD + 14 * cycleP^2
    - 18 * cycleP * cycleD^2 + 30 * cycleP * cycleD - 4 * cycleP
    + 16 * cycleD^3 + 6 * cycleD^2 - 4 * cycleD := by
    simp [baseA, numeratorExprAP, lp_lit, lp_var, lp_add, lp_sub, lp_mul, lp_power]
    ring
  have hD : ConeExpr.linearPart baseA denominatorExprAP ![0,1] =
      - 8 * cycleP^3 - 96 * cycleP^2 * cycleD + 22 * cycleP^2
    - 24 * cycleP * cycleD^2 + 44 * cycleP * cycleD - 6 * cycleP
    + 32 * cycleD^3 + 6 * cycleD^2 - 6 * cycleD := by
    simp [baseA, denominatorExprAP, lp_lit, lp_var, lp_add, lp_sub, lp_mul, lp_power]
    ring
  have hQ : denominatorAP cycleP cycleD ≠ 0 := denominatorAP_ne_cycle
  have hr : coeffA 0 1 =
      numeratorDerivativeA01 cycleP cycleD / (denominatorAP cycleP cycleD)^2 := by
    rw [coeffA, hBasis]
    change ConeExpr.linearPart baseA exprAP _ = _
    rw [exprAP, lp_div, heN, heD, hN, hD]
    field_simp [hQ]
    unfold numeratorDerivativeA01 denominatorAP numeratorAP
    ring
  rw [hr, div_eq_iff (pow_ne_zero _ hQ)]
  have hp := cycleP_root
  unfold numeratorDerivativeA01 reducedA01 cycleD cycleDFromP denominatorAP
  unfold cyclePolynomial at hp
  linear_combination (- 340010386766614455386112 * cycleP^47 + 5836844972826881484128256 * cycleP^46 - 47299222692422366460379136 * cycleP^45
      + 240181920501991590391185408 * cycleP^44 - 855128779049181969471504384 * cycleP^43 + 2261301058251457099638767616 * cycleP^42
      - 4584214131028639659417665536 * cycleP^41 + 7233664522199484950256812032 * cycleP^40 - 8890676862671454749534978048 * cycleP^39
      + 8349749109346609743337095168 * cycleP^38 - 5624104420738489690473103360 * cycleP^37 + 2119948137082320638978293760 * cycleP^36
      + 452580888636899767084908544 * cycleP^35 - 1348198021704119503961456640 * cycleP^34 + 1023223524425800524012453888 * cycleP^33
      - 377857972555570615787978752 * cycleP^32 - 23633689060067271749140480 * cycleP^31 + 118146242081510965605564416 * cycleP^30
      - 71423339690889396294254592 * cycleP^29 + 18045975057264524180586496 * cycleP^28 + 3702850321152558233550848 * cycleP^27
      - 5332451374058525444538368 * cycleP^26 + 2211270249703547579924480 * cycleP^25 - 308423829833376033931264 * cycleP^24
      - 161192901793312868925440 * cycleP^23 + 116193385433385194749952 * cycleP^22 - 33465839199956399816704 * cycleP^21
      + 1768070397203073466368 * cycleP^20 + 2707391798763440832512 * cycleP^19 - 1289704855772797599744 * cycleP^18
      + 277246258505025716224 * cycleP^17 - 1866459448729206784 * cycleP^16 - 20477057314802368512 * cycleP^15
      + 7692775033192701952 * cycleP^14 - 1424032188136562688 * cycleP^13 + 33373337606422528 * cycleP^12
      + 67819383264612864 * cycleP^11 - 24148315237539584 * cycleP^10 + 4602609287958912 * cycleP^9
      - 413054534769440 * cycleP^8 - 51408282337344 * cycleP^7 + 29280011983880 * cycleP^6
      - 6722096248480 * cycleP^5 + 1054124604678 * cycleP^4 - 121878778806 * cycleP^3
      + 10429584948 * cycleP^2 - (2434048623 / 4) * cycleP + (42154425 / 2)) * hp

private def numeratorDerivativeA10 (p d : ℝ) : ℝ :=
  48 * p^4 * d^3 - 32 * p^4 * d^2 + 4 * p^4 * d
  - 16 * p^3 * d^3 + 8 * p^3 * d^2 - 96 * p^2 * d^5
  + 80 * p^2 * d^4 - 20 * p^2 * d^3 + 2 * p^2 * d^2
  + 48 * p * d^5 - 32 * p * d^4 + 4 * p * d^3
  - 16 * d^7 + 16 * d^6 - 8 * d^5
  + 2 * d^4

def reducedA10 (p : ℝ) : ℝ :=
  - 7552 * p^6 + 17344 * p^5 - 11408 * p^4
  + 528 * p^3 + 1338 * p^2 - 302 * p
  + 77

theorem coeffA10_reduced : coeffA 1 0 = reducedA10 cycleP := by
  have hBasis : (fun k => (basisA 0 k : ℝ)) = ![1,0] := by
    funext k
    fin_cases k <;> norm_num [basisA]
  have heN : ConeExpr.eval baseA numeratorExprAD = numeratorAD cycleP cycleD := by
    simp [baseA, numeratorExprAD, numeratorAD]
  have heD : ConeExpr.eval baseA denominatorExprAD = denominatorAD cycleP cycleD := by
    simp [baseA, denominatorExprAD, denominatorAD]
  have hN : ConeExpr.linearPart baseA numeratorExprAD ![1,0] =
      6 * cycleP^2 * cycleD - 12 * cycleP * cycleD^2 + 2 * cycleP * cycleD
    + 2 * cycleD^3 := by
    simp [baseA, numeratorExprAD, lp_lit, lp_var, lp_add, lp_sub, lp_mul, lp_power]
    ring
  have hD : ConeExpr.linearPart baseA denominatorExprAD ![1,0] =
      6 * cycleP^2 - 48 * cycleP * cycleD^2 + 20 * cycleP * cycleD
    - 2 * cycleP + 6 * cycleD^2 - 2 * cycleD := by
    simp [baseA, denominatorExprAD, lp_lit, lp_var, lp_add, lp_sub, lp_mul, lp_power]
    ring
  have hQ : denominatorAD cycleP cycleD ≠ 0 := denominatorAD_ne_cycle
  have hr : coeffA 1 0 =
      numeratorDerivativeA10 cycleP cycleD / (denominatorAD cycleP cycleD)^2 := by
    rw [coeffA, hBasis]
    rw [rowA1_apply]
    rw [exprAD, lp_div, heN, heD, hN, hD]
    field_simp [hQ]
    unfold numeratorDerivativeA10 denominatorAD numeratorAD
    ring
  rw [hr, div_eq_iff (pow_ne_zero _ hQ)]
  have hp := cycleP_root
  unfold numeratorDerivativeA10 reducedA10 cycleD cycleDFromP denominatorAD
  unfold cyclePolynomial at hp
  linear_combination (2228956979914472540864512 * cycleP^47 - 38553399966147783524614144 * cycleP^46 + 314471828827255414070444032 * cycleP^45
      - 1605205564207876887636082688 * cycleP^44 + 5734403562157705808566026240 * cycleP^43 - 15176067727552893914951188480 * cycleP^42
      + 30673630254549809649625858048 * cycleP^41 - 47973891834915511308858163200 * cycleP^40 + 57862035933121820930802188288 * cycleP^39
      - 52286598545296148481697644544 * cycleP^38 + 32169993420753196528584097792 * cycleP^37 - 8183489039157269633137901568 * cycleP^36
      - 7654798314770449912681201664 * cycleP^35 + 11131996283996862701604175872 * cycleP^34 - 6779052286955324505084395520 * cycleP^33
      + 1535772951605871663762112512 * cycleP^32 + 994678834480202915633954816 * cycleP^31 - 1117109628969968482446737408 * cycleP^30
      + 465540270080050504184889344 * cycleP^29 - 26294239114002204719054848 * cycleP^28 - 80638730384402328382865408 * cycleP^27
      + 48386026924529992087896064 * cycleP^26 - 11240096294069068938346496 * cycleP^25 - 1948437969372309331378176 * cycleP^24
      + 2524652305244526502477824 * cycleP^23 - 904655766308382614487040 * cycleP^22 + 97545665852662842654720 * cycleP^21
      + 58957761189816563662848 * cycleP^20 - 34881896401467311390720 * cycleP^19 + 8617184297908766244864 * cycleP^18
      - 328196614315814551552 * cycleP^17 - 586722001479307952128 * cycleP^16 + 248860875698097422336 * cycleP^15
      - 50716483686977314816 * cycleP^14 + 1949019000018821120 * cycleP^13 + 2426873412241854464 * cycleP^12
      - 957241004349926912 * cycleP^11 + 199189957855025408 * cycleP^10 - 20279479955431808 * cycleP^9
      - 2174697834660512 * cycleP^8 + 1506674607437728 * cycleP^7 - 389849625018600 * cycleP^6
      + 69418740705496 * cycleP^5 - 9373308523110 * cycleP^4 + 972908242326 * cycleP^3
      - 76099907916 * cycleP^2 + (16447739553 / 4) * cycleP - (260504505 / 2)) * hp

private def numeratorDerivativeA11 (p d : ℝ) : ℝ :=
  - 4 * p^6 - 48 * p^5 * d^2 + 24 * p^5 * d
  + 36 * p^4 * d^2 - 12 * p^4 * d + p^4
  + 96 * p^3 * d^4 - 64 * p^3 * d^3 + 4 * p^3 * d^2
  - 60 * p^2 * d^4 + 32 * p^2 * d^3 - 4 * p^2 * d^2
  + 16 * p * d^6 - 24 * p * d^5 + 20 * p * d^4
  - 4 * p * d^3 - 4 * d^6 + 4 * d^5
  - d^4

def reducedA11 (p : ℝ) : ℝ :=
  6784 * p^6 - 15424 * p^5 + 9968 * p^4
  - 304 * p^3 - 1270 * p^2 + 278 * p
  - 60

theorem coeffA11_reduced : coeffA 1 1 = reducedA11 cycleP := by
  have hBasis : (fun k => (basisA 1 k : ℝ)) = ![0,1] := by
    funext k
    fin_cases k <;> norm_num [basisA]
  have heN : ConeExpr.eval baseA numeratorExprAD = numeratorAD cycleP cycleD := by
    simp [baseA, numeratorExprAD, numeratorAD]
  have heD : ConeExpr.eval baseA denominatorExprAD = denominatorAD cycleP cycleD := by
    simp [baseA, denominatorExprAD, denominatorAD]
  have hN : ConeExpr.linearPart baseA numeratorExprAD ![0,1] =
      2 * cycleP^3 - 12 * cycleP^2 * cycleD + cycleP^2
    + 6 * cycleP * cycleD^2 + 8 * cycleD^3 - 3 * cycleD^2 := by
    simp [baseA, numeratorExprAD, lp_lit, lp_var, lp_add, lp_sub, lp_mul, lp_power]
    ring
  have hD : ConeExpr.linearPart baseA denominatorExprAD ![0,1] =
      - 48 * cycleP^2 * cycleD + 10 * cycleP^2 + 12 * cycleP * cycleD
    - 2 * cycleP + 32 * cycleD^3 - 6 * cycleD^2
    - 2 * cycleD := by
    simp [baseA, denominatorExprAD, lp_lit, lp_var, lp_add, lp_sub, lp_mul, lp_power]
    ring
  have hQ : denominatorAD cycleP cycleD ≠ 0 := denominatorAD_ne_cycle
  have hr : coeffA 1 1 =
      numeratorDerivativeA11 cycleP cycleD / (denominatorAD cycleP cycleD)^2 := by
    rw [coeffA, hBasis]
    rw [rowA1_apply]
    rw [exprAD, lp_div, heN, heD, hN, hD]
    field_simp [hQ]
    unfold numeratorDerivativeA11 denominatorAD numeratorAD
    ring
  rw [hr, div_eq_iff (pow_ne_zero _ hQ)]
  have hp := cycleP_root
  unfold numeratorDerivativeA11 reducedA11 cycleD cycleDFromP denominatorAD
  unfold cyclePolynomial at hp
  linear_combination (- 2002283388736729570607104 * cycleP^47 + 34586612120537281545109504 * cycleP^46 - 281717494902071554868248576 * cycleP^45
      + 1435828445566791322756448256 * cycleP^44 - 5120763323386744424445771776 * cycleP^43 + 13526519437218776238111326208 * cycleP^42
      - 27279086530695386333974626304 * cycleP^41 + 42547804072599526636506841088 * cycleP^40 - 51128413790017687218928222208 * cycleP^39
      + 45939668780712041508555980800 * cycleP^38 - 27940541868038927922841518080 * cycleP^37 + 6707819302049137553594908672 * cycleP^36
      + 7122201060484861125367693312 * cycleP^35 - 9953144822172888405739831296 * cycleP^34 + 5937068415028454543564210176 * cycleP^33
      - 1259811346900643718576996352 * cycleP^32 - 940411528834309694458691584 * cycleP^31 + 1002401509590837701327716352 * cycleP^30
      - 404296734206405934447591424 * cycleP^29 + 14627582985460877421969408 * cycleP^28 + 74876278718225811112984576 * cycleP^27
      - 43031247058431077968248832 * cycleP^26 + 9396194224287264324714496 * cycleP^25 + 2044551338431103654428672 * cycleP^24
      - 2305715912698377283829760 * cycleP^23 + 788748290745155727654912 * cycleP^22 - 71708703275083326554112 * cycleP^21
      - 57129222623464379121664 * cycleP^20 + 31357219542531187933184 * cycleP^19 - 7327334905527362650112 * cycleP^18
      + 127500560253068378112 * cycleP^17 + 556238825726631673856 * cycleP^16 - 221223055528892628992 * cycleP^15
      + 42564005713436237824 * cycleP^14 - 842975835395088384 * cycleP^13 - 2307792369318252544 * cycleP^12
      + 850988097514512896 * cycleP^11 - 169340225713960704 * cycleP^10 + 15597207192465536 * cycleP^9
      + 2345263597499616 * cycleP^8 - 1368084210754592 * cycleP^7 + 340782820908728 * cycleP^6
      - 59304143475448 * cycleP^5 + 7860583566586 * cycleP^4 - 802288063332 * cycleP^3
      + 61706127402 * cycleP^2 - (13112525187 / 4) * cycleP + (406289925 / 4)) * hp

def transverseNumeratorB (p d : ℝ) : ℝ :=
  2 * p^3 + 2 * p^2 * d - p^2
  - 6 * p * d^2 + 2 * d^3 + d^2

theorem multiplierB_reduced : multiplierB = 3 - 4 * cycleP := by
  have hBasis : (fun k => (basisB 2 k : ℝ)) = ![0,-1/2,1] := by
    funext k
    fin_cases k <;> norm_num [basisB]
  have hn0 : ConeExpr.eval baseB numeratorExprBE = 0 := by
    simp [baseB, numeratorExprBE]
  have hn : ConeExpr.linearPart baseB numeratorExprBE ![0,-1/2,1] =
      transverseNumeratorB cycleP cycleD := by
    simp [baseB, numeratorExprBE, transverseNumeratorB, lp_lit, lp_var,
      lp_add, lp_sub, lp_mul, lp_power]
  have hd : ConeExpr.eval baseB denominatorExprBE = denominatorAD cycleP cycleD := by
    simp [baseB, denominatorExprBE, denominatorAD]
  have hFormula : multiplierB = transverseNumeratorB cycleP cycleD / denominatorAD cycleP cycleD := by
    rw [multiplierB, coeffB, hBasis]
    change ConeExpr.linearPart baseB exprBE _ = _
    rw [exprBE, lp_div, hn0, hd, hn]
    ring
  rw [hFormula, div_eq_iff denominatorAD_ne_cycle]
  have hp := cycleP_root
  unfold transverseNumeratorB denominatorAD cycleD cycleDFromP
  unfold cyclePolynomial at hp
  linear_combination (2147483648 * cycleP^18 - 14495514624 * cycleP^17 + 41875931136 * cycleP^16
      - 66437775360 * cycleP^15 + 60456697856 * cycleP^14 - 27172798464 * cycleP^13
      - 1480589312 * cycleP^12 + 8660713472 * cycleP^11 - 4276518912 * cycleP^10
      + 552460288 * cycleP^9 + 311844864 * cycleP^8 - 181682176 * cycleP^7
      + 42905216 * cycleP^6 - 1619424 * cycleP^5 - 2175968 * cycleP^4
      + 782112 * cycleP^3 - 161124 * cycleP^2 + 18297 * cycleP
      - (2997 / 2)) * hp

def traceA (p : ℝ) : ℝ :=
  5888 * p^6 - 13312 * p^5 + 8608 * p^4
  - 496 * p^3 - 812 * p^2 + 142 * p
  - 47

def detA (p : ℝ) : ℝ :=
  - 512 * p^6 + 1664 * p^5 - 1920 * p^4
  + 784 * p^3 + 136 * p^2 - 190 * p
  + 39

theorem multiplierA_reduced_characteristic :
    multiplierA^2 - traceA cycleP*multiplierA + detA cycleP = 0 := by
  have h := multiplierA_characteristic
  rw [coeffA00_reduced, coeffA01_reduced, coeffA10_reduced, coeffA11_reduced] at h
  unfold reducedA00 reducedA01 reducedA10 reducedA11 at h
  have hp := cycleP_root
  unfold traceA detA
  unfold cyclePolynomial at hp
  linear_combination h - (2560 * cycleP^5 - 2752 * cycleP^4 + 1936 * cycleP^3
      - 2904 * cycleP^2 + 1224 * cycleP + 59) * hp


end

end AdaBoost.Algebra
