# `rastermath`

**A band-math expression compiler and chunk-vectorized bytecode VM over `&[f32]` raster planes, with a shared wire-opcode table for GPU shaders.** Pure Rust, no dependencies, MSRV 1.88.

Extracted from [cogzilla](https://github.com/moradology/cogzilla).

## Installation

Run `cargo add rastermath` to install from [crates.io](https://crates.io/crates/rastermath), or add the dependency to `Cargo.toml`.

```toml
[dependencies]
rastermath = "0.3"
```

## Example

```rust
use rastermath::{Band, PlaneScratch, PlaneSize, Program};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // (a) Named bands: `red` is slot/band 1, `nir` is band 2. NaN is nodata and propagates.
    let ndvi = Program::compile_named("(nir - red) / (nir + red)", ["red", "nir"])?;
    let red = [0.1f32, 0.2, f32::NAN, 0.4];
    let nir = [0.5f32, 0.6, 0.7, 0.8];
    let mut out = [0.0f32; 4];
    ndvi.eval_plane(&[&red, &nir], PlaneSize::new(2, 2), &mut out)?;
    assert!((out[0] - 2.0 / 3.0).abs() < 1e-6);
    assert!(out[2].is_nan());

    // (b) A radius-one mean needs one extra pixel on each side of the 2×2 output.
    // Supply the surrounding pixels in a 4×4 input. Only the interior is written.
    let smooth = Program::compile("focal_mean(b1, 1)")?;
    assert_eq!(smooth.halo(), 1);
    let padded = smooth.padded_size(PlaneSize::new(2, 2))?;
    let dem = [1.0f32; 16]; // 4x4 padded input
    let mut interior = [0.0f32; 4]; // 2x2 output
    let size = smooth.eval_plane_from(
        padded,
        |b: Band| (b.number() == 1).then_some(&dem[..]),
        &mut PlaneScratch::default(),
        &mut interior,
    )?;
    assert_eq!(size, PlaneSize::new(2, 2));
    assert_eq!(interior, [1.0; 4]);
    // `eval_plane_from` also lets sparse expressions (`b8 - b4`) skip unused bands.

    // (c) Errors carry a span; `display_in` renders a caret diagnostic.
    let src = "(b2 - b1) / (b2 + foo)";
    if let Err(err) = Program::compile(src) {
        println!("{}", err.display_in(src));
    }
    // error: unknown identifier 'foo'
    //  --> 1:19
    //   |
    // 1 | (b2 - b1) / (b2 + foo)
    //   |                   ^^^
    Ok(())
}
```

## What it does

- **Compiler (`Program`)**: parses TiTiler / `numexpr`-style band-math expressions (`(b2 - b1) / (b2 + b1)`, `where(...)`, `in(...)`, math functions, comparisons, bitwise ops) into a validated `Program`: either a `PointwiseProgram` or, when focal or gradient operators appear, a `SpatialProgram`. Limits are exact (`CompileOptions`) and failures are a `CompileError` with a `CompileErrorKind` and a byte span.
- **Pixels and rows** use `PointwiseProgram`. A missing slot produces `NaN` in scalar and fixed-width row evaluation. The fallible slice methods report a slot count mismatch as `EvalError::BandCount`.
- **Planes** use `Program::eval_plane` with one tightly packed input per entry in `bands()`. Pass exact input and output lengths, including for empty interiors. Use `eval_plane_with_scratch` to reuse your own buffers. For a full stack of band slices, pass `|b| stack.get(b.index0()).copied()` to `eval_plane_from`. An absent band returns `EvalError::MissingBand`.
- **Arithmetic** — `NaN` is nodata and generally propagates through arithmetic. For `/` and `%`, near-zero divisors yield `NaN`. Floor division (`//`) follows NumPy, including signed infinities for nonzero numbers divided by zero. It requires the CPU VM and is flagged by `check_gpu`. The literal exponent `** 0.5` compiles to `sqrt`, preserving negative zero and yielding `NaN` for `-inf` (matching NumPy/numexpr). Other CPU powers follow `powf` special cases, including `NaN ** 0 == 1`, `1 ** NaN == 1`, and signed infinities for signed zero raised to a negative odd integer. `Program::nan_strict` tells you whether nodata can be pre-masked.
- **Spatial ops (`SpatialOp`)**: windows (`focal_max`, `focal_min`, `focal_mean`, `focal_std`; `WindowStat` over a `Radius` of 1–32) and 3×3 Sobel gradients (`dx`, `dy`, `grad`), with `O(1)` per-pixel sliding windows. `Program::halo` says how much border padding to supply.
- **numexpr evaluator (`NumexprProgram::compile`)**: a strict `f64` evaluator for `;`-separated multi-output expressions, with numexpr's result typing (`numexpr::Kind`).
- **Fast math (`math`)**: `math::fast_db_from_power`, `math::fast_atan_f32` and `math::fast_atan2_f32` are the approximations the `f32` VM uses for `db`, `arctan` and `arctan2`. Call them to match the VM outside an expression.
- **GPU wire IR (`wire`)**: `wire::Backend` describes precision, arithmetic and instruction budgets. `Op::wire_opcode()` assigns stable `u32` opcodes for GPU-supported instructions (`wire::GPU_MAX_BANDS = 8`, `wire::GPU_MAX_OPS = 256`), `wire::OPCODES` lists them, and `wire::WGSL_SWITCH_CASES` emits the matching WGSL dispatch table. `PointwiseProgram::check_gpu` says whether a program fits.

## Wire-opcode stability

Wire opcodes are **frozen across all 0.x releases**: a `(name, opcode)` pair is never changed, reused or removed, and new opcodes are only appended, with a bump of `wire::VERSION` so a GPU backend can refuse a table newer than it knows. `tests/wire_golden.rs` pins every pair against a checked-in list.

## What this is not

Not a general-purpose scripting language or scalar expression evaluator (use `evalexpr` or `fasteval` for that). It exists specifically for raster band math where `NaN` means nodata and you want the same compiled expression to run on CPU slices and a WGSL shader.

## SIMD policy and platforms

The CPU compiles validated pointwise bytecode once into a register plan. Rows, slices, masked slices and planes use the same plan. It also evaluates the pointwise work between spatial stages. Up to four live slots use 256-pixel tiles. Deeper expressions and short tails use 32-pixel tiles. Either register file holds at most 4 KiB. Pointwise evaluation allocates no heap storage. Spatial neighbourhood stages still use plane scratch.

Adjacent arithmetic on input planes can share a vector loop. Other instructions reuse slots as operands expire. Zero mask bytes force NaN at the output, so functions such as `isnan` and `where` can still handle NaNs on valid lanes. Short final vectors are padded locally.

- **x86_64 / aarch64:** LLVM auto-vectorizes the loops. x86_64 selects AVX2 at runtime when available and otherwise uses the baseline target. NEON is part of the aarch64 baseline.
- **wasm32:** explicit `simd128` kernels (log, exp, trig, `atan2`, `pow`, …) are compiled only when the target feature is enabled at build time: `RUSTFLAGS="-C target-feature=+simd128"`. Without it, the scalar fallbacks are used.
- **`force-scalar` feature:** disables every explicit SIMD kernel so the portable scalar paths can be tested (and run under Miri).
- **`conformance` feature:** exposes `rastermath::conformance` (the declared cross-backend cases and parser probes) for differential tests and the fuzz targets. It is not part of the evaluation API.

CI runs the test suite on `x86_64` and `aarch64` (`ubuntu-24.04-arm`), under Miri with `force-scalar`, and on `wasm32-wasip1` under `wasmtime` both with and without `simd128`. It also checks the MSRV (1.88) and `wasm32-unknown-unknown`.

For release timings run `cargo bench --bench expressions`. To compare the working tree with a local Git revision, run `tools/bench-pair.sh <revision>`. This alternates the two implementations in one process and checks both against the baseline scalar evaluator.

## Unsafe code

The crate uses `unsafe` in three places.

- Two calls in `src/vm/fused.rs` enter AVX2 functions after runtime feature detection.

- 13 blocks are in the wasm32 `simd128` kernels. They do unaligned `v128_load` / `v128_store` on caller slices inside bounds-checked loops, and are compiled only for `target_arch = "wasm32"` with `target_feature = "simd128"` and without `force-scalar`. Native x86_64 and aarch64 builds contain none of them.
- 1 is `Band::as_u16_slice`, a `#[repr(transparent)]` cast of `&[Band]` to `&[u16]`.

The crate denies `unsafe_op_in_unsafe_fn` and `clippy::undocumented_unsafe_blocks`, so every block has a `SAFETY:` comment. CI runs the scalar paths under Miri, and tests (including the `row_parity` fuzz seeds) run under `wasmtime` with `simd128` enabled to check the kernels against the scalar evaluator.

## Robustness

Parsing is bounded in tokens, tree nodes and tree height, so oversized or degenerate input (for example, a million-term `a+a+…` chain) returns `CompileErrorKind::LimitExceeded` instead of overflowing the stack. Programs have private fields and are validated once on construction; hand-built bytecode enters only through `PointwiseProgram::from_ops`, which rejects stack underflow and overflow, dangling band slots and duplicate bands. Operand counts and `%` divisors are typed (`wire::Arity`, `wire::Pow2`), so an `Op` cannot carry a nonsense immediate. `Program::eval_plane` and `SpatialOp::eval` check dimensions with checked arithmetic.

## Verification

Unit tests exhaustively check `wire::Arity` (`0..=255`), `wire::Pow2` (all normal binary32 powers `2^-126..=2^127` plus boundary/special floats), and binary32 exponent bit-packing (`((k + 127) as u32) << 23`).

### Kani proves

Kani checks the Rust implementations with `cargo kani --output-format terse -j 1` (CI targets x86_64 with `RUSTFLAGS=-Ctarget-feature=+avx2`).

- `Arity` and `Pow2` accept exactly the specified encodings and preserve their values.
- `Band::as_u16_slice` preserves the address, alignment, length and numbers for slices of up to eight bands.
- Selected two- to four-op programs using band loads, negation, addition, `where`, and `clip` validate and compile with `1 <= plan.depth <= peak` and every emitted step destination strictly `< plan.depth`.
- `Map::avx2` agrees with `Map::kernel` on an eight-lane addition (with symbolic lane 0 over `{0.0, -1.5, 2.25, NaN}` and fixed edge-case lanes). This checks Rust semantics before machine-code generation.

## Fuzzing

`fuzz/` is a [`cargo-fuzz`](https://github.com/rust-fuzz/cargo-fuzz) crate with two targets:

- `expr_frontends`: arbitrary strings, long flat chains and deep nesting through the parser (both dialects), the VM compiler and the numexpr evaluator. It checks that nothing panics or overflows the stack, that node and depth limits hold, that error spans lie within the source, that point-wise bytecode round-trips through `PointwiseProgram::from_ops`, and that the front ends agree on equivalent expressions.
- `row_parity`: the scalar evaluator against `eval_row` at widths 1–9 (plus 16 and 64) over arbitrary `f32` bit patterns. Results must match bit-for-bit, except where a documented tolerance applies (`atan2` and wasm `simd128` kernels).

```sh
cd fuzz && cargo +nightly fuzz run row_parity seeds/row_parity
```

`tests/row_parity.rs` replays `fuzz/seeds/row_parity` (and any local corpus) as an ordinary test, which CI also runs on `wasm32-wasip1` with `simd128`.

## Testing

```sh
cargo test --all-features
cargo test --doc
```

The `Oracle` workflow compares `NumexprProgram` against pinned numexpr 2.14.1 / NumPy 2.5.5, and spatial programs against NumPy and SciPy (`tools/oracle/`). To regenerate the numexpr fixture locally (needs [`uv`](https://docs.astral.sh/uv/)): `tools/oracle/run.sh`. `cargo test --test spatial_oracle` replays deterministic grids; NaN masks, extrema and directional derivatives must match exactly, while mean, population standard deviation and gradient magnitude allow a relative error of 2 × f32 epsilon.

## Releasing

See [RELEASING.md](RELEASING.md).

## License

[MIT](LICENSE)
