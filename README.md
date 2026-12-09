# `rastermath`

**A band-math expression compiler and chunk-vectorized bytecode VM over `&[f32]` raster planes, with a shared wire-opcode table for GPU shaders.** Written in Rust with zero dependencies. Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io; expect API cleanup before a first release.

## What it does

- **Parser & AST (`ast`)**: parses TiTiler / `numexpr`-style band-math expressions (`(b2 - b1) / (b2 + b1)`, `where(...)`, `in(...)`, math functions, comparisons, bitwise ops).
- **Bytecode VM (`vm`)**: evaluates compiled `ExprProgram`s per pixel, per row, or across a padded plane (`eval_plane_with_halo`). `NaN` is nodata and propagates through arithmetic; near-zero division yields `NaN`.
- **Focal ops (`focal`)**: `focal_max`, `focal_min`, `focal_mean`, `focal_std`, `dx`, `dy`, and `grad` (3×3 Sobel) with `O(1)` per-pixel sliding windows. Focal programs report `ExprProgram::halo_pixels` so callers know how much border padding to supply.
- **Point evaluator (`point`)**: `f64` evaluator (`point::Program`) supporting `;`-separated multi-part expressions.
- **GPU wire IR (`vm::ir`)**: `Op::wire_opcode()` assigns stable, append-only `u32` opcodes for GPU-supported instructions (`GPU_MAX_BANDS = 8`, `GPU_MAX_OPS = 256`), and `WGSL_SWITCH_CASES` emits the matching WGSL dispatch table.

## Example

```rust
use rastermath::ExprProgram;

let prog = ExprProgram::compile("(b2 - b1) / (b2 + b1)").unwrap();

let ndvi = prog.eval_by_band(&[0.1, 0.5]);
assert!((ndvi - 2.0 / 3.0).abs() < 1e-6);

let red = [0.1f32, 0.2, f32::NAN, 0.4];
let nir = [0.5f32, 0.6, 0.7, 0.8];
let planes: Vec<&[f32]> = prog
    .used_bands
    .iter()
    .map(|&b| if b == 1 { &red[..] } else { &nir[..] })
    .collect();
let mut out = [0.0f32; 4];
prog.eval_plane_with_halo(&planes, 2, 2, &mut out);
assert!(out[2].is_nan());
```

## What this is not

Not a general-purpose scripting language or scalar expression evaluator (use `evalexpr` or `fasteval` for that). It exists specifically for raster band math where `NaN` means nodata and you want the same compiled expression to run on CPU slices and a WGSL shader.

## SIMD policy and platforms

- **x86_64 / aarch64:** there are no hand-written AVX2 or NEON intrinsics. The row evaluator works on fixed-width `[f32; N]` chunks that LLVM auto-vectorizes. There is **no runtime feature detection**: by default x86_64 builds target SSE2, and you get AVX2 only by compiling for it (`RUSTFLAGS="-C target-cpu=native"` or `-C target-feature=+avx2,+fma`). NEON is part of the aarch64 baseline, so it is used by default there.
- **wasm32:** explicit `simd128` kernels (log, exp, trig, `atan2`, `pow`, …) are compiled only when the target feature is enabled at build time: `RUSTFLAGS="-C target-feature=+simd128"`. Without it, the scalar fallbacks are used.
- **`force-scalar` feature:** disables every explicit SIMD kernel so the portable scalar paths can be tested (and run under Miri).

CI runs the test suite on `x86_64` and `aarch64` (`ubuntu-24.04-arm`), under Miri with `force-scalar`, and on `wasm32-wasip1` under `wasmtime` both with and without `simd128`. It also checks the MSRV (1.88) and `wasm32-unknown-unknown`.

## Robustness

Parsing is bounded: at most `ast::MAX_EXPR_TOKENS` tokens, `ast::MAX_AST_NODES` nodes, and a tree height of `ast::MAX_AST_DEPTH`, so oversized or degenerate input (for example, a million-term `a+a+…` chain) returns an error instead of overflowing the stack. Bytecode built outside the compiler should go through `ExprProgram::try_from_pointwise_ops` or `ExprProgram::validate`. `focal::try_eval_spatial_op` checks dimensions with checked arithmetic.

## Fuzzing

`fuzz/` is a [`cargo-fuzz`](https://github.com/rust-fuzz/cargo-fuzz) crate with two targets:

- `expr_frontends`: arbitrary strings, long flat chains and deep nesting through the parser (both dialects), the VM compiler and the point evaluator. It checks that nothing panics or overflows the stack, that node and depth limits hold, that compiled bytecode validates, and that the front ends agree on equivalent expressions.
- `row_parity`: the scalar evaluator against `eval_row` at widths 1–9 (plus 16 and 64) over arbitrary `f32` bit patterns. Results must match bit-for-bit, except where a documented tolerance applies (`atan2` and wasm `simd128` kernels).

```sh
cd fuzz && cargo +nightly fuzz run row_parity seeds/row_parity
```

`tests/row_parity.rs` replays `fuzz/seeds/row_parity` (and any local corpus) as an ordinary test, which CI also runs on `wasm32-wasip1` with `simd128`.

## License

[MIT](LICENSE)
