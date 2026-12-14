//! # rastermath
//!
//! Raster band-math expressions: a parser, a chunk-vectorized bytecode VM over `&[f32]` bands
//! (auto-vectorized `[f32; N]` chunks, explicit wasm `simd128` kernels, scalar fallbacks),
//! focal (neighbourhood) operators, an `f64` numexpr evaluator, and a **stable wire-opcode
//! IR** for GPU/WGSL backends.
//!
//! - [`Program`] compiles a tile-dialect expression into a validated
//!   [`PointwiseProgram`] or [`SpatialProgram`].
//! - [`SpatialOp`] is a focal window ([`WindowStat`] over a [`Radius`]) or a Sobel
//!   [`Gradient`].
//! - [`NumexprProgram`] (in [`numexpr`]) is a strict numexpr-style `f64` evaluator.
//! - [`wire`] holds the GPU opcode contract.
//!
//! ```
//! use rastermath::{Program, PointwiseProgram};
//!
//! // Compiled programs sort `bands()` ascending (`[b1, b2]`), so `[red, nir]` matches both
//! // slot order and 1-based band order.
//! let ndvi = PointwiseProgram::compile("(b2 - b1) / (b2 + b1)").unwrap();
//! assert!((ndvi.eval(&[0.1, 0.5]) - 0.6666667).abs() < 1e-5);
//!
//! // Over planes: one plane per band in `bands()` order, or use `eval_plane_by_band_number`.
//! let prog: Program = "b1 * 2".parse().unwrap();
//! let mut out = [0.0f32; 4];
//! prog.eval_plane(&[&[1.0, 2.0, 3.0, 4.0]], 2, 2, &mut out).unwrap();
//! assert_eq!(out, [2.0, 4.0, 6.0, 8.0]);
//! ```
//!
//! # Expression language
//!
//! - **Bands & literals:** 1-based `b1`, `b2`, … (case-insensitive; compiled `bands()` are
//!   sorted ascending), decimal/scientific numbers, and `nan` (tile dialect only).
//! - **Operators (low → high precedence):** `< <= > >= == !=`, `|`, `&`, `<< >>`, `+ -`,
//!   `* / // %`, unary `- + ~` (`~` is logical NOT on booleans, bitwise NOT on numbers),
//!   right-associative `**` (and `^` alias in the tile dialect).
//! - **Math functions:** `sqrt`, `abs`, `exp`, `expm1`, `log`/`ln`, `log10`, `log2`, `log1p`,
//!   `db`, `sin`, `cos`, `tan`, `arcsin`/`asin`, `arccos`/`acos`, `arctan`/`atan`,
//!   `arctan2`/`atan2`, `sinh`, `cosh`, `tanh`, `floor`, `ceil`, `round` (ties to even),
//!   `trunc`, `sign`, `min`/`minimum`, `max`/`maximum`, `clip(x, lo, hi)` (swaps reversed bounds).
//! - **Logic, bitwise & QA:** `where(cond, a, b)`, `in(x, v1, ..., vN)`, `isfinite`, `isnan`,
//!   `isinf`, `bit(x, k)`, `bitand`, `bitor`, `xor`/`bitxor`, `bitnot`, `shl`, `shr`.
//! - **Reductions & spatial (tile dialect only):** `median`/`std`/`var` (1–16 args, ddof=0);
//!   `focal_max`/`focal_min`/`focal_mean`/`focal_std(expr, r)` (`r` in `1..=32`);
//!   `dx`/`dy`/`grad(expr)` (3×3 Sobel).
//! - **`Program` vs `NumexprProgram`:** [`Program`] runs in `f32`, maps `|denom| < 1e-12` to
//!   `NaN` for `/` and `%`, uses 32-bit shifts, and supports `^`, `nan`, reductions, and spatial ops.
//!   Its CPU-only `//` follows NumPy floor division, including IEEE division by zero.
//!   [`NumexprProgram`] runs `;`-separated outputs in `f64`, uses IEEE-754 division + NumPy
//!   `nan_to_num` (`0/0 -> 0`, `±1/0 -> ±f64::MAX`), and adds `hypot`, `fmod`, `arcsinh`,
//!   `arccosh`, `arctanh`, `real`, `ones_like`. Dynamic shifts use 64-bit integers.
//!   Integer `//` and `%` return zero for a zero divisor.
//!
//! # SIMD policy
//!
//! - `x86_64` / `aarch64`: there are no hand-written AVX2 / NEON intrinsics. Row evaluation
//!   works on fixed-width `[f32; N]` chunks that LLVM auto-vectorizes for the *compile-time*
//!   target. There is no runtime detection: build with `-C target-cpu=native` (or
//!   `-C target-feature=+avx2,+fma`) to get AVX2. NEON is the aarch64 baseline.
//! - `wasm32`: explicit `simd128` kernels are compiled only with
//!   `RUSTFLAGS="-C target-feature=+simd128"`; otherwise the scalar fallbacks are used.
//! - The `force-scalar` feature disables every explicit SIMD kernel (useful for Miri and for
//!   A/B testing kernels against the scalar reference).
//!
//! # Robustness
//!
//! Parsing is bounded in tokens, tree size and tree height, and compilation by
//! [`CompileOptions`]; every limit is reported as [`CompileErrorKind::LimitExceeded`].
//! Programs have private fields and are validated on construction, so hand-built bytecode
//! enters only through [`PointwiseProgram::from_ops`]. Plane evaluation checks every size
//! and returns [`EvalError`] instead of panicking.
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]
#![warn(missing_docs, missing_debug_implementations, unreachable_pub)]
#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]

mod ast;
mod error;
mod focal;
pub mod math_fast;
pub mod numexpr;
mod ops;
mod vm;
pub mod wire;

#[cfg(feature = "conformance")]
#[cfg_attr(docsrs, doc(cfg(feature = "conformance")))]
pub mod conformance;

pub use ast::{ExprDialect, MAX_EXPR_BANDS};
pub use error::{BufferRole, CompileError, CompileErrorKind, EvalError, GpuUnsupported, Limit};
pub use focal::{Gradient, PlaneSize, Radius, SpatialOp, WindowStat};
pub use numexpr::NumexprProgram;
pub use vm::{
    Arithmetic, Backend, Band, CompileOptions, OpBudget, PlaneScratch, PointwiseProgram, Precision,
    Program, RowScratch, SpatialProgram,
};

/// Compiles and runs the README examples as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
