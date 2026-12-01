import AdaBoost.AlgebraSpectrumData
import AdaBoost.AlgebraModFive

/-!
# Algebraic certificates for the actual half-step multipliers

The normalized B multiplier is linear in the cycle root. The A multiplier
satisfies a quadratic whose coefficients are polynomials in the same root.
The A certificate evaluates the integer polynomial by Horner's rule,
reducing each linear remainder using these two exact polynomial relations.
-/

namespace AdaBoost.Algebra

open Polynomial

noncomputable section

set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

/-- The B polynomial annihilates the actual transverse multiplier. -/
theorem multiplierB_root : halfMultiplierB.aeval multiplierB = 0 := by
  rw [multiplierB_reduced]
  have hf := cycleP_root
  unfold cyclePolynomial at hf
  simp [halfMultiplierB, map_ofNat]
  linear_combination (-16) * hf

private def horner0 (_p _x : ℝ) : ℝ := 0

private def horner1 (_p _x : ℝ) : ℝ :=
  (4)

private theorem reduce1 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner0 p x * x + 4 = horner1 p x := by
  unfold horner0 horner1
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (0) * hc + ((0) + x*(0)) * hf

private def horner2 (p x : ℝ) : ℝ :=
  (- 268) + (4)*x

private theorem reduce2 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner1 p x * x + (-268) = horner2 p x := by
  unfold horner1 horner2
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (0) * hc + ((0) + x*(0)) * hf

private def horner3 (p x : ℝ) : ℝ :=
  (2048 * p^6 - 6656 * p^5 + 7680 * p^4
      - 3136 * p^3 - 544 * p^2 + 760 * p
      - 5832) + (23552 * p^6 - 53248 * p^5 + 34432 * p^4
      - 1984 * p^3 - 3248 * p^2 + 568 * p
      - 456)*x

private theorem reduce3 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner2 p x * x + (-5676) = horner3 p x := by
  unfold horner2 horner3
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (4) * hc + ((0) + x*(0)) * hf

private def horner4 (p x : ℝ) : ℝ :=
  (- 135168 * p^6 + 464384 * p^5 - 585088 * p^4
      + 295680 * p^3 - 6000 * p^2 - 44648 * p
      - 65453) + (- 1388544 * p^6 + 3049216 * p^5 - 1801344 * p^4
      - 78432 * p^3 + 254976 * p^2 - 40148 * p
      + 6192)*x

private theorem reduce4 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner3 p x * x + (-76559) = horner4 p x := by
  unfold horner3 horner4
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (23552 * p^6 - 53248 * p^5 + 34432 * p^4
      - 1984 * p^3 - 3248 * p^2 + 568 * p
      - 456) * hc + ((11776 * p^5 - 29568 * p^4 + 22400 * p^3
      - 1968 * p^2 - 3712 * p + 954) + x*(135424 * p^5 - 206080 * p^4 + 46752 * p^3
      + 18560 * p^2 + 460 * p + 1344)) * hf

private def horner5 (p x : ℝ) : ℝ :=
  (- 6583808 * p^6 + 19706112 * p^5 - 20184768 * p^4
      + 6541248 * p^3 + 1655576 * p^2 - 1266576 * p
      + 201746) + (- 39111168 * p^6 + 87974144 * p^5 - 55615616 * p^4
      + 1152480 * p^3 + 6839120 * p^2 - 1489688 * p
      + 341122)*x

private theorem reduce5 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner4 p x * x + 61076 = horner5 p x := by
  unfold horner4 horner5
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (- 1388544 * p^6 + 3049216 * p^5 - 1801344 * p^4
      - 78432 * p^3 + 254976 * p^2 - 40148 * p
      + 6192) * hc + ((- 694272 * p^5 + 1698176 * p^4 - 1195040 * p^3
      - 4624 * p^2 + 260724 * p - 54594) + x*(- 7984128 * p^5 + 11631680 * p^4 - 1824544 * p^3
      - 1533240 * p^2 + 32140 * p - 99657)) * hf

private def horner6 (p x : ℝ) : ℝ :=
  (- 18244096 * p^6 + 51239168 * p^5 - 46479616 * p^4
      + 9614752 * p^3 + 6441760 * p^2 - 2517332 * p
      + 5404408) + (- 696404992 * p^6 + 1594350848 * p^5 - 1047340544 * p^4
      + 48977632 * p^3 + 126112048 * p^2 - 29806816 * p
      + 6948930)*x

private theorem reduce6 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner5 p x * x + 5403070 = horner6 p x := by
  unfold horner5 horner6
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (- 39111168 * p^6 + 87974144 * p^5 - 55615616 * p^4
      + 1152480 * p^3 + 6839120 * p^2 - 1489688 * p
      + 341122) * hc + ((- 19555584 * p^5 + 48875968 * p^4 - 36360128 * p^3
      + 2029808 * p^2 + 7057032 * p - 1900728) + x*(- 224889216 * p^5 + 339628864 * p^4 - 70566528 * p^3
      - 37933264 * p^2 + 2403420 * p - 3254274)) * hf

private def horner7 (p x : ℝ) : ℝ :=
  (387352576 * p^6 - 1143483648 * p^5 + 1135532800 * p^4
      - 330645472 * p^3 - 111588928 * p^2 + 66994208 * p
      - 1129928) + (- 3739453952 * p^6 + 8660296192 * p^5 - 5789807360 * p^4
      + 296909248 * p^3 + 708185024 * p^2 - 160860144 * p
      + 38602262)*x

private theorem reduce7 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner6 p x * x + 3714640 = horner7 p x := by
  unfold horner6 horner7
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (- 696404992 * p^6 + 1594350848 * p^5 - 1047340544 * p^4
      + 48977632 * p^3 + 126112048 * p^2 - 29806816 * p
      + 6948930) * hc + ((- 348202496 * p^5 + 884226048 * p^4 - 679438816 * p^3
      + 55759456 * p^2 + 127833268 * p - 38023386) + x*(- 4004328704 * p^5 + 6207796160 * p^4 - 1466007936 * p^3
      - 665375160 * p^2 + 70003592 * p - 51399652)) * hf

private def horner8 (p x : ℝ) : ℝ :=
  (996236800 * p^6 - 2968292608 * p^5 + 3048724608 * p^4
      - 1020802336 * p^3 - 229634736 * p^2 + 197706656 * p
      - 70767290) + (3938312192 * p^6 - 8487544320 * p^5 + 5145667584 * p^4
      - 143993856 * p^3 - 608750432 * p^2 + 158824248 * p
      - 31905808)*x

private theorem reduce8 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner7 p x * x + (-44707134) = horner8 p x := by
  unfold horner7 horner8
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (- 3739453952 * p^6 + 8660296192 * p^5 - 5789807360 * p^4
      + 296909248 * p^3 + 708185024 * p^2 - 160860144 * p
      + 38602262) * hc + ((- 1869726976 * p^5 + 4797579840 * p^4 - 3743724832 * p^3
      + 330912032 * p^2 + 708056300 * p - 211346866) + x*(- 21501860224 * p^5 + 33904023808 * p^4 - 8404642976 * p^3
      - 3766959352 * p^2 + 394073636 * p - 254790062)) * hf

private def horner9 (p x : ℝ) : ℝ :=
  (- 3971365888 * p^6 + 10759238656 * p^5 - 9104971904 * p^4
      + 1275533312 * p^3 + 1499689680 * p^2 - 398515768 * p
      + 111378794) + (- 2957601280 * p^6 + 4321012992 * p^5 - 552588032 * p^4
      - 734322848 * p^3 + 21768576 * p^2 - 33122072 * p
      - 5800732)*x

private theorem reduce9 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner8 p x * x + 159688998 = horner9 p x := by
  unfold horner8 horner9
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (3938312192 * p^6 - 8487544320 * p^5 + 5145667584 * p^4
      - 143993856 * p^3 - 608750432 * p^2 + 158824248 * p
      - 31905808) * hc + ((1969156096 * p^5 - 4736061184 * p^4 + 3387632320 * p^3
      - 184733856 * p^2 - 638748272 * p + 184662388) + x*(22645295104 * p^5 - 32065553024 * p^4 + 6068895360 * p^3
      + 2909813600 * p^2 - 509540672 * p + 204943774)) * hf

private def horner10 (p x : ℝ) : ℝ :=
  (2724231680 * p^6 - 7109944832 * p^5 + 5702212096 * p^4
      - 731872000 * p^3 - 806063824 * p^2 + 167979976 * p
      - 46777482) + (- 62257015808 * p^6 + 148460518656 * p^5 - 103005761152 * p^4
      + 6342253024 * p^3 + 12736542336 * p^2 - 2822694480 * p
      + 687226094)*x

private theorem reduce10 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner9 p x * x + (-80404208) = horner10 p x := by
  unfold horner9 horner10
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (- 2957601280 * p^6 + 4321012992 * p^5 - 552588032 * p^4
      - 734322848 * p^3 + 21768576 * p^2 - 33122072 * p
      - 5800732) * hc + ((- 1478800640 * p^5 + 2530206656 * p^4 - 631570560 * p^3
      - 568151232 * p^2 + 160317656 * p + 27514546) + x*(- 17006207360 * p^5 + 12276019264 * p^4 + 5759569952 * p^3
      + 501558000 * p^2 + 203509576 * p - 43316128)) * hf

private def horner11 (p x : ℝ) : ℝ :=
  (- 1084921856 * p^6 + 2584880896 * p^5 - 1781514752 * p^4
      + 120270944 * p^3 + 206948096 * p^2 - 43255016 * p
      + 10543788) + (20129717760 * p^6 - 47603452416 * p^5 + 32668073856 * p^4
      - 1893650240 * p^3 - 4033718640 * p^2 + 897037608 * p
      - 216565810)*x

private theorem reduce11 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner10 p x * x + 1806746 = horner11 p x := by
  unfold horner10 horner11
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (- 62257015808 * p^6 + 148460518656 * p^5 - 103005761152 * p^4
      + 6342253024 * p^3 + 12736542336 * p^2 - 2822694480 * p
      + 687226094) * hc + ((- 31128507904 * p^5 + 82012386304 * p^4 - 66169381920 * p^3
      + 6768064240 * p^2 + 12499732548 * p - 3830079244) + x*(- 357977840896 * p^5 + 589055665088 * p^4 - 159770160224 * p^3
      - 69139678232 * p^2 + 6560659068 * p - 4589976870)) * hf

private def horner12 (p x : ℝ) : ℝ :=
  (147120640 * p^6 - 334693632 * p^5 + 205580544 * p^4
      + 2617312 * p^3 - 24366784 * p^2 + 5971560 * p
      - 1233629) + (3541542912 * p^6 - 8407952640 * p^5 + 5799189120 * p^4
      - 345733984 * p^3 - 716505920 * p^2 + 159084796 * p
      - 38556268)*x

private theorem reduce12 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner11 p x * x + 2355093 = horner12 p x := by
  unfold horner11 horner12
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (20129717760 * p^6 - 47603452416 * p^5 + 32668073856 * p^4
      - 1893650240 * p^3 - 4033718640 * p^2 + 897037608 * p
      - 216565810) * hc + ((10064858880 * p^5 - 26317940928 * p^4 + 21026361120 * p^3
      - 2055118576 * p^2 - 3979171076 * p + 1207093616) + x*(115745877120 * p^5 - 188168550912 * p^4 + 49690227264 * p^3
      + 21821212232 * p^2 - 2095927384 * p + 1461099018)) * hf

private def horner13 (p x : ℝ) : ℝ :=
  (48404992 * p^6 - 111500544 * p^5 + 73236544 * p^4
      - 2870784 * p^3 - 8947464 * p^2 + 2026328 * p
      - 469244) + (70419456 * p^6 - 168041984 * p^5 + 116699264 * p^4
      - 7232000 * p^3 - 14431728 * p^2 + 3197824 * p
      - 779074)*x

private theorem reduce13 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner12 p x * x + 127106 = horner13 p x := by
  unfold horner12 horner13
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (3541542912 * p^6 - 8407952640 * p^5 + 5799189120 * p^4
      - 345733984 * p^3 - 716505920 * p^2 + 159084796 * p
      - 38556268) * hc + ((1770771456 * p^5 - 4646669184 * p^4 + 3729242208 * p^3
      - 372268592 * p^2 - 705153836 * p + 214898686) + x*(20363871744 * p^5 - 33294170304 * p^4 + 8900206752 * p^3
      + 3882042472 * p^2 - 370955316 * p + 258812863)) * hf

private def horner14 (p x : ℝ) : ℝ :=
  (1202176 * p^6 - 2756352 * p^5 + 1807104 * p^4
      - 73824 * p^3 - 221424 * p^2 + 49964 * p
      - 11614) + (- 90112 * p^6 + 199168 * p^5 - 123264 * p^4
      + 2304 * p^3 + 14960 * p^2 - 3440 * p
      + 760)*x

private theorem reduce14 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner13 p x * x + 1846 = horner14 p x := by
  unfold horner13 horner14
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (70419456 * p^6 - 168041984 * p^5 + 116699264 * p^4
      - 7232000 * p^3 - 14431728 * p^2 + 3197824 * p
      - 779074) * hc + ((35209728 * p^5 - 92823424 * p^4 + 74953664 * p^3
      - 7700784 * p^2 - 14155720 * p + 4342478) + x*(404911872 * p^5 - 666958720 * p^4 + 181304352 * p^3
      + 78298128 * p^2 - 7477884 * p + 5163782)) * hf

private def horner15 (_p _x : ℝ) : ℝ :=
  (0)

private theorem reduce15 (p x : ℝ) (hf : cyclePolynomial p = 0)
    (hc : x^2 - traceA p*x + detA p = 0) :
    horner14 p x * x + 2 = horner15 p x := by
  unfold horner14 horner15
  unfold cyclePolynomial at hf
  unfold traceA detA at hc
  linear_combination (- 90112 * p^6 + 199168 * p^5 - 123264 * p^4
      + 2304 * p^3 + 14960 * p^2 - 3440 * p
      + 760) * hc + ((- 45056 * p^5 + 110848 * p^4 - 80896 * p^3
      + 4112 * p^2 + 15600 * p - 4234) + x*(- 518144 * p^5 + 762240 * p^4 - 149536 * p^3
      - 79936 * p^2 + 7012 * p - 6762)) * hf

theorem multiplierA_root : halfMultiplierA.aeval multiplierA = 0 := by
  have hEval : halfMultiplierA.aeval multiplierA =
      (((((((((((((((horner0 cycleP multiplierA * multiplierA + 4) * multiplierA + (-268)) * multiplierA + (-5676)) * multiplierA + (-76559)) * multiplierA + 61076) * multiplierA + 5403070) * multiplierA + 3714640) * multiplierA + (-44707134)) * multiplierA + 159688998) * multiplierA + (-80404208)) * multiplierA + 1806746) * multiplierA + 2355093) * multiplierA + 127106) * multiplierA + 1846) * multiplierA + 2) := by
    simp [halfMultiplierA, horner0, map_ofNat]
    ring
  rw [hEval,
    reduce1 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce2 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce3 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce4 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce5 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce6 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce7 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce8 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce9 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce10 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce11 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce12 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce13 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce14 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    reduce15 cycleP multiplierA cycleP_root multiplierA_reduced_characteristic,
    horner15]

/-- The irrationality input for the competition theorem, with no algebraic
hypotheses beyond the definitions of the two concrete branch maps. -/
theorem multiplier_log_ratio_irrational :
    Irrational (Real.log multiplierA / Real.log multiplierB) := by
  apply irrational_log_ratio_of_halfMultiplier_roots _ _ _ _ multiplierA_root multiplierB_root
  · linarith only [multiplierA_bounds.1]
  · linarith only [multiplierA_bounds.2]
  · linarith only [multiplierB_bounds.1]
  · linarith only [multiplierB_bounds.2]

end

end AdaBoost.Algebra
