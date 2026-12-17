//! The stable bytecode IR shared with GPU backends.
//!
//! [`Op`] is the VM instruction set. [`Op::wire_opcode`] maps each GPU-capable instruction to
//! a dense wire number that WGSL/GPU backends switch on; [`OPCODES`] lists every
//! `(name, opcode)` pair in ascending order and [`WGSL_SWITCH_CASES`] is the generated WGSL
//! dispatch for the declared math operations.
//!
//! # Stability
//!
//! Wire opcodes are **append-only and frozen across every 0.x release**: a number, once
//! assigned, is never reused or renumbered, and new opcodes only take the next free number.
//! [`VERSION`] is bumped whenever the table grows, so a GPU backend built against an older
//! table can refuse a newer program instead of misreading it. CPU-only ops (`FloorDiv`, `IsFinite`,
//! `IsNan`, `IsInf`, `Median`, `Std`, `Var`, `LoadStage`) have no wire opcode.

pub use crate::vm::{Arithmetic, Backend, OpBudget, Precision};
use std::fmt;
use std::num::NonZeroU8;

use crate::ast::MAX_EXPR_BANDS;
use crate::error::{CompileError, CompileErrorKind};

/// Version of the wire-opcode table. Bumped whenever an opcode is appended.
pub const VERSION: u32 = 1;

/// Maximum distinct band slots supported by the GPU WGSL expression VM.
pub const GPU_MAX_BANDS: usize = 8;

/// Hard instruction budget supported by the GPU WGSL expression VM (single or packed RGB).
pub const GPU_MAX_OPS: usize = 256;

/// Every `(name, wire_opcode)` pair for GPU-supported opcodes, in ascending wire-number order
/// (dense: entry `i` has opcode `i`).
pub const OPCODES: &[(&str, u32)] = crate::vm::GPU_WIRE_OPCODES;

/// Generated WGSL `switch` cases for the declared math operations, spliced into a WGSL GPU
/// shader backend.
pub const WGSL_SWITCH_CASES: &str = crate::ops::PILOT_WGSL_SWITCH_CASES;

/// The divisor of [`Op::ModPow2`]: a normal, positive power of two in `[2^-20, 1e30]`.
///
/// The lower bound keeps `a / c` finite for raster magnitudes up to `±3e32`; the upper bound
/// keeps `c * floor(a / c)` from overflowing.
///
/// ```
/// use rastermath::wire::Pow2;
///
/// assert_eq!(Pow2::new(8.0).map(Pow2::get), Some(8.0));
/// assert_eq!(Pow2::new(0.25).map(Pow2::get), Some(0.25));
/// assert!(Pow2::new(3.0).is_none());
/// assert!(Pow2::new(-2.0).is_none());
/// assert!(Pow2::new(f32::INFINITY).is_none());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pow2(f32);

impl Pow2 {
    const MIN: f32 = 1.0 / 1_048_576.0; // 2^-20
    const MAX: f32 = 1.0e30;

    /// `c` if it is a normal power of two in `[2^-20, 1e30]`.
    #[inline]
    pub const fn new(c: f32) -> Option<Self> {
        if c.is_normal() && c >= Self::MIN && c <= Self::MAX && c.to_bits() & 0x007f_ffff == 0 {
            Some(Self(c))
        } else {
            None
        }
    }

    /// The divisor.
    #[inline]
    pub const fn get(self) -> f32 {
        self.0
    }
}

impl fmt::Display for Pow2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<Pow2> for f32 {
    #[inline]
    fn from(p: Pow2) -> Self {
        p.0
    }
}

impl TryFrom<f32> for Pow2 {
    type Error = CompileError;

    #[inline]
    fn try_from(c: f32) -> Result<Self, Self::Error> {
        Self::new(c).ok_or_else(|| {
            CompileError::new(
                CompileErrorKind::InvalidArgument,
                format!("{c} is not a normal power-of-two divisor in [2^-20, 1e30]"),
            )
        })
    }
}

/// The operand count of a variadic op ([`Op::In`] candidates, [`Op::Median`], [`Op::Std`],
/// [`Op::Var`] operands): `1..=16`.
///
/// ```
/// use rastermath::wire::Arity;
///
/// assert_eq!(Arity::new(3).map(Arity::get), Some(3));
/// assert!(Arity::new(0).is_none());
/// assert!(Arity::new(17).is_none());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Arity(NonZeroU8);

impl Arity {
    /// The largest operand count.
    pub const MAX: u8 = MAX_EXPR_BANDS as u8;

    /// `n` if it is in `1..=16`.
    #[inline]
    pub const fn new(n: u8) -> Option<Self> {
        match NonZeroU8::new(n) {
            Some(nz) if n <= Self::MAX => Some(Self(nz)),
            _ => None,
        }
    }

    /// The operand count.
    #[inline]
    pub const fn get(self) -> u8 {
        self.0.get()
    }

    #[inline(always)]
    pub(crate) const fn usize(self) -> usize {
        self.0.get() as usize
    }
}

impl fmt::Display for Arity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<Arity> for u8 {
    #[inline]
    fn from(a: Arity) -> Self {
        a.0.get()
    }
}

impl TryFrom<u8> for Arity {
    type Error = CompileError;

    #[inline]
    fn try_from(n: u8) -> Result<Self, Self::Error> {
        Self::new(n).ok_or_else(|| {
            CompileError::new(
                CompileErrorKind::InvalidArgument,
                format!("arity {n} out of range (expected 1..={})", Self::MAX),
            )
        })
    }
}

/// One stack-VM instruction.
///
/// Operands are popped from and results pushed to an `f32` stack of at most 32 slots. `NaN`
/// is nodata and generally propagates through arithmetic. Every GPU-supported opcode has a stable wire
/// number ([`Op::wire_opcode`]). Immediates that need validating are typed ([`Pow2`],
/// [`Arity`]), so an `Op` is always eight bytes and never carries a nonsense operand count.
///
/// Bytecode built by hand enters a program only through
/// [`PointwiseProgram::from_ops`](crate::PointwiseProgram::from_ops), which checks the stack
/// discipline and band slots.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    /// Push a constant.
    PushConst(f32),
    /// Push band slot `n` (an index into the program's [`bands`](crate::Program::bands)).
    LoadBand(u8),
    /// Load the precomputed output pixel of spatial stage `n`. Only the compiler emits this;
    /// [`PointwiseProgram::from_ops`](crate::PointwiseProgram::from_ops) rejects it.
    LoadStage(u8),
    /// Pop 2, push `a + b`.
    Add,
    /// Pop 2, push `a - b`.
    Sub,
    /// Pop 2, push `a * b`.
    Mul,
    /// Pop 2, push `a / b` (`NaN` for near-zero `b`).
    Div,
    /// Pop 2, push NumPy-style `a // b` (CPU only). Zero divisors use IEEE division.
    FloorDiv,
    /// Pop 2, push the floored remainder `a % b`.
    Mod,
    /// `% c` by a constant positive power of two `c`, the floored remainder worked as
    /// `a - c * floor(a / c)`: exact for such `c`, and free of a `fmod` call per pixel. Only
    /// `c` is held, not its reciprocal too, so that an op stays eight bytes:
    /// `a / c` and `a * (1 / c)` are the same number when `c` is a power of two.
    ModPow2(Pow2),
    /// Pop 2, push `a ** b`. CPU evaluation follows `powf` for special values,
    /// including `NaN ** 0 == 1` and `1 ** NaN == 1`.
    Pow,
    /// Pop 2, push bitwise / logical AND.
    BitAnd,
    /// Pop 2, push bitwise / logical OR.
    BitOr,
    /// Logical NOT: `1` if zero, `0` otherwise (`NaN` stays `NaN`).
    BitNot,
    /// Pop 2, push bitwise XOR.
    BitXor,
    /// Bitwise two's-complement NOT of a whole number.
    BitNotInt,
    /// Pop 2, push `a << b`.
    Shl,
    /// Pop 2, push `a >> b`.
    Shr,
    /// Pop 2, push bit `b` of `a`.
    Bit,
    /// Pop `n + 1`, push `1` if the first equals any of the `n` candidates.
    In(Arity),
    /// Negate the top of stack.
    Neg,
    /// Base-10 logarithm.
    Log10,
    /// Natural logarithm (`log` / `ln`).
    Ln,
    /// Base-2 logarithm.
    Log2,
    /// `ln(1 + x)`, accurate near zero.
    Log1p,
    /// Decibels from power: `10 * log10(x)`.
    Db,
    /// Natural exponential `e^x`.
    Exp,
    /// `e^x - 1`, accurate near zero.
    Expm1,
    /// Square root.
    Sqrt,
    /// Absolute value.
    Abs,
    /// Sign: `-1`, `0` or `1` (`NaN` stays `NaN`).
    Sign,
    /// Sine (radians).
    Sin,
    /// Cosine (radians).
    Cos,
    /// Tangent (radians).
    Tan,
    /// Inverse sine.
    Arcsin,
    /// Inverse cosine.
    Arccos,
    /// Inverse tangent.
    Arctan,
    /// Pop 2, push `arctan2(a, b)`.
    Arctan2,
    /// Hyperbolic sine.
    Sinh,
    /// Hyperbolic cosine.
    Cosh,
    /// Hyperbolic tangent.
    Tanh,
    /// Pop 2, push the minimum (`NaN` if either is `NaN`).
    Min,
    /// Pop 2, push the maximum (`NaN` if either is `NaN`).
    Max,
    /// Pop 3 (`x, lo, hi`), push `x` clamped.
    Clip,
    /// Pop 2, push `a < b`.
    Lt,
    /// Pop 2, push `a <= b`.
    Le,
    /// Pop 2, push `a > b`.
    Gt,
    /// Pop 2, push `a >= b`.
    Ge,
    /// Pop 2, push `a == b`.
    Eq,
    /// Pop 2, push `a != b`.
    Ne,
    /// Pop 3 (`cond, a, b`), push `a` where `cond` is non-zero else `b`.
    Where,
    /// Round toward positive infinity.
    Ceil,
    /// Round toward negative infinity.
    Floor,
    /// Round to nearest, ties to even.
    Round,
    /// Round toward zero.
    Trunc,
    /// `1` if finite, else `0`.
    IsFinite,
    /// `1` if `NaN`, else `0`.
    IsNan,
    /// `1` if infinite, else `0`.
    IsInf,
    /// Pop `n`, push their median.
    Median(Arity),
    /// Pop `n`, push their population standard deviation.
    Std(Arity),
    /// Pop `n`, push their population variance.
    Var(Arity),
}
