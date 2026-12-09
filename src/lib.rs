//! # rastermath
//!
//! Raster band-math expressions: a parser, a chunk-vectorized bytecode VM over `&[f32]` bands
//! (NEON / AVX2 / wasm `simd128` with scalar fallbacks), focal (neighborhood) operators, an
//! `f64` point evaluator, and a **stable wire-opcode IR** for GPU/WGSL backends.
//!
//! Modules:
//!
//! - [`ast`] — tokenizer, recursive-descent parser and the shared [`ast::Expr`] tree.
//! - [`vm`] — [`vm::ExprProgram`] compiler/evaluator; [`vm::ir`] holds the stable opcode contract.
//! - [`focal`] — [`focal::SpatialOp`] separable focal / morphological kernels.
//! - [`point`] — [`point::Program`], a strict numexpr-style `f64` evaluator.
//!
//! ```
//! use rastermath::ExprProgram;
//!
//! let prog = ExprProgram::compile("(b2 - b1) / (b2 + b1)").unwrap();
//! let ndvi = prog.eval_by_band(&[0.1, 0.5]); // b1 = red, b2 = nir
//! assert!((ndvi - 0.6666667).abs() < 1e-5);
//! ```
#![warn(unreachable_pub)]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod ast;
pub mod focal;
pub mod math_fast;
pub mod ops;
pub mod point;
pub mod vm;

pub use ast::{Expr, ExprDialect, ParseOptions, ResolvedCall, parse_expr};
pub use focal::SpatialOp;
pub use vm::ir::{GPU_MAX_BANDS, GPU_MAX_OPS, Op};
pub use vm::{ExprProgram, ExprStage};
