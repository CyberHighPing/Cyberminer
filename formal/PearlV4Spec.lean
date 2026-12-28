/-
  PearlV4Spec.lean — Machine-Checkable Host Specification for Cyberminer (Pearl V4 v1.6.3, tau_pred=16)
  Structured after `anthropics/formal-math` (`MainResults.lean` + self-contained core axioms only).
  Covers:
    1. Exact `foldStep` (uint32 multiplication by odd golden-ratio constant + 13-bit left rotation)
       and proof that `foldStep · bits` is a bijection on `UInt32` (zero information collapse per step).
    2. Exact Pearl V4 `v1.6.3` (`tau_pred = 16`, B200) Check 1 (entry liveness, alpha-invariance),
       Check 2 (asymmetric noise floor `s_A >= 4`, `s_B >= 8`, `< 256`),
       Check 3 (`tau_pred = 16`, `SKIP_THRESHOLD_OFFSET = 45824`, monotonicity in `e_grid`),
       and `stripRewrite` non-zero invariant (`(raw & 0x80) | strip | (raw & 7) | 1 != 0`).
-/

import Std.Tactic.BVDecide

namespace PearlV4

/-- Exact `fold_step(x, bits) = rotl32(x * 0x9e3779b1u + bits, 13)` from `sm120_primitives.cuh`. -/
def foldConst : UInt32 := 0x9e3779b1

/-- Modular inverse of `0x9e3779b1` modulo `2^32`: `0x9e3779b1 * 0x0e8b2f51 ≡ 1 (mod 2^32)`. -/
def foldConstInv : UInt32 := 0x0e8b2f51

def rotl32 (x : UInt32) (r : UInt32) : UInt32 :=
  (x <<< r) ||| (x >>> (32 - r))

def rotr32 (x : UInt32) (r : UInt32) : UInt32 :=
  (x >>> r) ||| (x <<< (32 - r))

def foldStep (x bits : UInt32) : UInt32 :=
  rotl32 (x * foldConst + bits) 13

def foldStepInv (y bits : UInt32) : UInt32 :=
  (rotr32 y 13 - bits) * foldConstInv

theorem foldConst_mul_inv : foldConst * foldConstInv = 1 := by
  decide

theorem rotl32_rotr32_13 (x : UInt32) : rotr32 (rotl32 x 13) 13 = x := by
  unfold rotl32 rotr32
  bv_decide

theorem foldStep_left_inv (x bits : UInt32) : foldStepInv (foldStep x bits) bits = x := by
  unfold foldStep foldStepInv
  rw [rotl32_rotr32_13]
  have hsub : (x * foldConst + bits) - bits = x * foldConst := by bv_decide
  rw [hsub, UInt32.mul_assoc, foldConst_mul_inv, UInt32.mul_one]

/-- `stripRewrite` output from `finite_mix.cuh`: always sets bit 0 (`| 1`), so magnitude is never 0. -/
def stripRewrite (raw strip : UInt8) : UInt8 :=
  (raw &&& 0x80) ||| strip ||| (raw &&& 0x07) ||| 0x01

theorem stripRewrite_nonzero (raw strip : UInt8) : stripRewrite raw strip ≠ 0 := by
  unfold stripRewrite
  bv_decide

theorem stripRewrite_mag_nonzero (raw strip : UInt8) : (stripRewrite raw strip &&& 0x7f) ≠ 0 := by
  unfold stripRewrite
  bv_decide

/-- Pearl V4 v1.6.3 (`tau_pred = 16`, B200) Check 3 skip predicate (`jackpot_policy.rs`, `SKIP_THRESHOLD_OFFSET = 45824`). -/
def skipOffsetTau16 : Nat := 45824
def skipOffsetTau32 : Nat := 45952

def isSkippableTau16 (lamA lamB eGrid : Nat) : Bool :=
  (eGrid != 0) && (lamA + lamB < 128 * eGrid + skipOffsetTau16)

theorem tau16_stricter_than_tau32_for_same_grid (lamA lamB eGrid : Nat)
    (h : isSkippableTau16 lamA lamB eGrid = true) :
    ((eGrid != 0) && (lamA + lamB < 128 * eGrid + skipOffsetTau32)) = true := by
  unfold isSkippableTau16 skipOffsetTau16 skipOffsetTau32 at *
  simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq] at h ⊢
  exact ⟨h.1, by omega⟩

theorem isSkippableTau16_mono_eGrid (lamA lamB e1 e2 : Nat)
    (hle : e1 ≤ e2) (h1 : isSkippableTau16 lamA lamB e1 = true) :
    isSkippableTau16 lamA lamB e2 = true := by
  unfold isSkippableTau16 at *
  simp_all only [Bool.and_eq_true, bne_iff_ne, ne_eq, decide_eq_true_eq]
  refine ⟨by omega, ?_⟩
  omega

/-- Check 1 (`liveness_ok`): entry is dead iff `|x| >= 4 * l2` (independent of `alpha > 0`). -/
def isDeadB200 (absX l2 : Nat) : Bool :=
  decide (absX ≥ 4 * l2)

theorem check1_alpha_invariant (alpha absX l2 : Nat) (hα : alpha > 0) :
    (alpha * absX ≥ 4 * (alpha * l2)) ↔ (absX ≥ 4 * l2) := by
  constructor
  · intro h
    have h' : alpha * absX ≥ alpha * (4 * l2) := by
      simpa [Nat.mul_left_comm, Nat.mul_comm, Nat.mul_assoc] using h
    exact Nat.le_of_mul_le_mul_left h' hα
  · intro h
    have h' : alpha * (4 * l2) ≤ alpha * absX := Nat.mul_le_mul_left alpha h
    simpa [Nat.mul_left_comm, Nat.mul_comm, Nat.mul_assoc] using h'

/-- Check 2 (`noise_floor`): asymmetric B200 scaled RMS bounds (`s_A >= 4`, `s_B >= 8`, both `< 256`). -/
def validScaledRmsB200 (isSideB : Bool) (sNum sDen : Nat) : Prop :=
  sDen > 0 ∧ (if isSideB then 8 * sDen ≤ sNum else 4 * sDen ≤ sNum) ∧ sNum < 256 * sDen

end PearlV4
