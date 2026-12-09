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

**Platform note:** The crate contains AVX2, NEON, and `wasm32` `simd128` kernels with a scalar fallback. Tests currently run on `x86_64` and `wasm32-unknown-unknown` is type-checked in CI; the NEON and `simd128` paths have not yet been executed in this repo's CI.

## License

[MIT](LICENSE)
