# rastermath

Raster band-math for Rust: parse expressions like `(b2 - b1) / (b2 + b1)`, compile them to
bytecode, and run them over `&[f32]` bands with a chunk-vectorized VM (NEON / AVX2 /
wasm `simd128`, scalar fallback). Zero dependencies.

- **Parser / AST** (`ast`) — TiTiler / numexpr dialect, one shared front-end.
- **VM** (`vm`) — `ExprProgram`: scalar, row (`[f32; N]`) and padded-plane evaluation.
  `NaN` is nodata and propagates through arithmetic; `where`, `isnan`, `isfinite`, `isinf`
  observe it (`ExprProgram::observes_nan`).
- **Focal ops** (`focal`) — `SpatialOp`: `focal_max`, `focal_min`, `focal_mean`, `focal_std`,
  `dx`, `dy`, `grad`; O(1) per pixel regardless of radius (NaN-aware).
- **Point evaluator** (`point`) — strict `f64` numexpr-style `Program`, multi-part (`a;b`).
- **Wire-opcode IR** (`vm::ir`) — stable opcode numbers for GPU backends.

## Quickstart

```rust
use rastermath::ExprProgram;

let prog = ExprProgram::compile("(b2 - b1) / (b2 + b1)").unwrap();

// One pixel, indexed by 1-based band number: b1 = red, b2 = nir.
let ndvi = prog.eval_by_band(&[0.1, 0.5]);
assert!((ndvi - 2.0 / 3.0).abs() < 1e-6);

// A whole plane. `used_bands` lists the bands the program reads, in slot order.
let red = [0.1f32, 0.2, f32::NAN, 0.4];
let nir = [0.5f32, 0.6, 0.7, 0.8];
let planes: Vec<&[f32]> = prog
    .used_bands
    .iter()
    .map(|&b| if b == 1 { &red[..] } else { &nir[..] })
    .collect();
let mut out = [0.0f32; 4];
prog.eval_plane_with_halo(&planes, 2, 2, &mut out); // 2x2, no halo
assert!(out[2].is_nan()); // nodata propagates
```

## Expression dialect

Bands `b1..bN`; numeric literals, `nan`; `+ - * / // % **` (and `^`), comparisons,
`& | ~`; `where(cond, a, b)`; `in(x, v1, v2, …)`; math functions `sqrt abs exp expm1 log log10
log1p log2 sin cos tan arcsin arccos arctan arctan2 sinh cosh tanh floor ceil round trunc
sign minimum maximum db` (plus numexpr aliases); `isnan isfinite isinf`; statistics
`median std var`. Division by (near) zero yields `NaN` in the tile dialect. Multiple
`;`-separated parts are supported by `point::Program`.

Focal: `focal_max(expr, r)`, `focal_min`, `focal_mean`, `focal_std` over a `(2r+1)²` window and
`dx(expr)`, `dy(expr)`, `grad(expr)` (3×3 Sobel). Focal programs have a halo
(`ExprProgram::halo_pixels`, max `ExprProgram::MAX_HALO_PX`); pass planes padded by that halo to
`eval_plane_with_halo`.

## Wire-opcode IR (GPU backends)

`vm::ir::Op` is the VM instruction set. `Op::wire_opcode()` returns a dense, append-only
`u32` per GPU-capable instruction (never renumbered within a major version);
`Op::GPU_WIRE_OPCODES` lists all `(name, opcode)` pairs, and `vm::ir::WGSL_SWITCH_CASES` is
generated WGSL `switch` source for the named functions. CPU-only ops (`isnan`, `isfinite`,
`isinf`, `median`, `std`, `var`, focal stages) return `None`. Limits: `GPU_MAX_BANDS = 8`,
`GPU_MAX_OPS = 256`. Treat this table as a compatibility contract.

## WebAssembly

Builds for `wasm32-unknown-unknown` with no dependencies. Build with
`RUSTFLAGS="-C target-feature=+simd128"` to enable the wasm128 kernels; otherwise the scalar
path is used.

## License

MIT
