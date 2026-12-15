# Rastermath proofs

With [elan](https://github.com/leanprover/elan) installed, run from this directory:

```sh
lake build
lake env lean check_axioms.lean
```

The toolchain file selects Lean 4.36.0. There are no package dependencies.
The audit checks every declaration in `RastermathProofs.Vm`, including helpers,
for transitive axiom dependencies. It permits only `propext`, `Classical.choice`
and `Quot.sound`.

These are hand-written models. Review them alongside changes to the Rust code.

- `src/vm.rs` and `src/vm/fused.rs` — The depth validator checks operand
  availability, the stack limit and a single result. The trace proof bounds
  every step, including the fused compiler's result and argument slots at
  the 32-slot limit. It does not cover band or stage lookup, register
  initialization, or equivalence of optimized instructions.
- `src/vm.rs` — Given an integer lane in −126…127, the exponent shift
  produces a positive normal binary32 power of two. This excludes the
  preceding floating-point range reduction and the accuracy of `exp`.
  The wasm32 offset proofs assume valid slice byte lengths and complete
  four-element chunks. They cover arithmetic only, leaving pointer validity
  and the transparent layout of `Band` to Rust.
- `src/wire.rs` — Constructor results preserve the input exactly for counts
  1…16 and powers of two with exponents −20…99. The model uses unsigned
  bit ordering for positive normal floats and checks the rounding interval
  for the upper bound `1.0e30f32`.
