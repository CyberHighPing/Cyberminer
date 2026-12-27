# Cyberminer Host Formal Specification (Lean 4)

Structured after `anthropics/formal-math`'s self-contained `MainResults.lean` layout (zero non-standard axioms).

## Scope
- `PearlV4Spec.lean`: Machine-checkable definitions and proofs for host-side Pearl V4 (`v1.6.3`, `tau_pred = 16`, B200) invariants:
  1. `foldStep` exact invertibility (`foldStep_left_inv`) via `0x9e3779b1 * 0x0e8b2f51 ≡ 1 (mod 2^32)` and `rotl32`/`rotr32` by 13 bits.
  2. `stripRewrite` non-zero magnitude guarantee (`stripRewrite_nonzero`, `stripRewrite_mag_nonzero`).
  3. Check 1 (`check1_alpha_invariant`) proving entry liveness is strictly `alpha`-invariant.
  4. Check 2 (`validScaledRmsB200`) documenting the asymmetric B200 scaled-RMS bounds (`s_A >= 4`, `s_B >= 8`, `< 256`).
  5. Check 3 (`tau16_stricter_than_tau32_for_same_grid`, `isSkippableTau16_mono_eGrid`) for `tau_pred = 16` (`SKIP_THRESHOLD_OFFSET = 45824`).

## Verification (Lean 4.14+ / `bv_decide`)
```bash
lean PearlV4Spec.lean
```
(Requires Lean 4 with `bv_decide`; independent kernel checking can be performed with `nanoda` or `leanprover/comparator`.)
