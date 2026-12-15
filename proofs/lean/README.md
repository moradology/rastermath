# Rastermath proofs

With [elan](https://github.com/leanprover/elan) installed, run from this directory:

```sh
lake build
lake env lean check_axioms.lean
```

The toolchain file selects Lean 4.36.0. There are no package dependencies.
The audit rejects axiom declarations and checks every declaration in
`RastermathProofs.Vm`, including generated helpers, for transitive dependencies
on axioms other than `propext`, `Classical.choice` and `Quot.sound`. It also
checks the exact number of named theorems directly in the namespace.

Lean 4 verifies handwritten models of VM stack-depth transitions, selected
fused-compiler slot bounds, `BitVec 32` binary32 power-of-two encodings,
wire-constructor acceptance, and `wasm32` chunk offset arithmetic. It does
not establish Rust implementation equivalence, floating-point accuracy, or
unsafe-code soundness.

- **Stack and fused slots** (`src/vm.rs`, `src/vm/fused.rs`). The depth
  validator checks operand availability, the stack limit and a single result.
  With a 32-slot limit, the proof bounds the result slot and each argument
  slot. The opcode mapping, band and stage lookups, register initialization
  and optimized instruction semantics require separate review.
- **Power encodings** (`src/vm.rs`). For integer lanes from −126 through 127,
  32-bit addition and shifting produce sign zero, biased exponent `k + 127`
  in 1…254 and fraction zero. The proof starts after floating-point range
  reduction and conversion to an integer.
- **Wire constructors** (`src/wire.rs`). The models accept and preserve exactly
  counts 1…16 and the 120 binary32 encodings from `2^-20` through `2^99`.
  The power check uses unsigned ordering for positive normal values. The
  upper endpoint certificate places `10^30` between the rounding midpoints
  for `0x7149f2ca`.
- **Chunk offsets** (`src/vm.rs`). Given a valid slice byte length and a full
  four-float chunk, the end offset fits within the slice and in 32 bits.
  This assumes the chunk fits and leaves loop control and pointer validity
  outside the model.
