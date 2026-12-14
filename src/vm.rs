//! Chunk-vectorized stack-VM compiler and evaluator for band-math expressions.
//!
//! [`Program::compile`] lowers the shared expression tree to flat [`Op`] bytecode. A
//! point-wise expression becomes a [`PointwiseProgram`], evaluated per pixel
//! ([`PointwiseProgram::eval`]), per row ([`PointwiseProgram::eval_row`]) or over a plane;
//! an expression with focal or gradient operators becomes a [`SpatialProgram`], a DAG of
//! spatial stages evaluated over a padded plane ([`Program::eval_plane`]).
//!
//! Every program is validated on construction and its fields are private, so evaluation never
//! meets malformed bytecode.

use std::cell::RefCell;
use std::collections::HashMap;
use std::num::NonZeroU16;
use std::ops::Range;
use std::str::FromStr;

use crate::ast::{
    BinaryOp, CmpOp, Expr, ExprDialect, MAX_EXPR_BANDS, ResolvedCall, UnaryOp, parse_expr,
    push_unique, subspan,
};
use crate::error::{BufferRole, CompileError, CompileErrorKind, EvalError, GpuUnsupported, Limit};
use crate::focal::{Gradient, PlaneSize, Radius, SpatialOp, WindowStat};
use crate::wire::{GPU_MAX_BANDS, GPU_MAX_OPS, Op, Pow2};

/// Floating-point evaluation precision of a [`Backend`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// 32-bit IEEE-754 floating point.
    F32,
    /// 64-bit IEEE-754 floating point.
    F64,
}

/// Division and non-finite arithmetic policy of a [`Backend`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Arithmetic {
    /// Tile-rendering policy for `/` and `%`: near-zero denominators (`|d| < div_epsilon`) yield `NaN`
    /// (transparent/nodata pixel).
    Tile {
        /// Denominators with `|d| <` this yield `NaN`.
        div_epsilon: f32,
    },
    /// numexpr policy: IEEE-754 division with NumPy `nan_to_num` applied when every
    /// referenced band is non-NaN (`0/0 -> 0.0`, `±1/0 -> f64::MAX / f64::MIN`).
    IeeeNanToNum,
}

/// Bytecode instruction-count budget of a [`Backend`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpBudget {
    /// Tree-walking evaluator with no bytecode (bounded by parser size limits).
    NoBytecode,
    /// Default bytecode ceiling, adjustable with [`CompileOptions::max_ops`].
    Default(usize),
    /// Hard bytecode ceiling enforced by the backend buffer and shader dispatch.
    Hard(usize),
}

/// An expression evaluator and what it can do.
///
/// ```
/// use rastermath::{Backend, wire};
///
/// assert_eq!(Backend::GpuWgsl.max_bands(), Some(wire::GPU_MAX_BANDS));
/// assert!(Backend::CpuF32.spatial_ops());
/// assert!(!Backend::CpuF64.caret_pow());
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    /// The CPU `f32` tile VM ([`Program`]).
    CpuF32,
    /// The CPU `f64` numexpr evaluator ([`NumexprProgram`](crate::NumexprProgram)).
    CpuF64,
    /// The GPU WGSL `f32` stack VM, fed by
    /// [`PointwiseProgram::check_gpu`] programs.
    GpuWgsl,
}

impl Backend {
    /// Front-end syntax and function-resolution dialect.
    #[inline]
    pub const fn dialect(self) -> ExprDialect {
        match self {
            Self::CpuF32 | Self::GpuWgsl => ExprDialect::TileF32,
            Self::CpuF64 => ExprDialect::PointF64,
        }
    }

    /// Native scalar evaluation precision.
    #[inline]
    pub const fn precision(self) -> Precision {
        match self {
            Self::CpuF32 | Self::GpuWgsl => Precision::F32,
            Self::CpuF64 => Precision::F64,
        }
    }

    /// Division-by-zero and non-finite result policy.
    #[inline]
    pub const fn arithmetic(self) -> Arithmetic {
        match self {
            Self::CpuF32 | Self::GpuWgsl => Arithmetic::Tile {
                div_epsilon: Program::DIV_EPSILON,
            },
            Self::CpuF64 => Arithmetic::IeeeNanToNum,
        }
    }

    /// Integer bit width of bitwise and shift operators (`bit(x, k)` takes `0..32` everywhere).
    #[inline]
    pub const fn bitwise_width(self) -> u8 {
        match self {
            Self::CpuF32 | Self::GpuWgsl => 32,
            Self::CpuF64 => 64,
        }
    }

    /// Maximum distinct input bands (`None`: bounded by the caller's band count).
    #[inline]
    pub const fn max_bands(self) -> Option<usize> {
        match self {
            Self::CpuF32 => Some(MAX_EXPR_BANDS),
            Self::GpuWgsl => Some(GPU_MAX_BANDS),
            Self::CpuF64 => None,
        }
    }

    /// Bytecode instruction budget.
    #[inline]
    pub const fn max_ops(self) -> OpBudget {
        match self {
            Self::CpuF32 => OpBudget::Default(CompileOptions::DEFAULT_MAX_OPS),
            Self::GpuWgsl => OpBudget::Hard(GPU_MAX_OPS),
            Self::CpuF64 => OpBudget::NoBytecode,
        }
    }

    /// Whether spatial neighbourhood operators (`focal_*`, `dx`, `dy`, `grad`) are supported.
    #[inline]
    pub const fn spatial_ops(self) -> bool {
        matches!(self, Self::CpuF32)
    }

    /// Whether `^` is accepted as an exponentiation alias for `**`.
    #[inline]
    pub const fn caret_pow(self) -> bool {
        self.dialect().parse_options().allow_caret_pow
    }

    /// Whether the bare `nan` identifier literal is accepted.
    #[inline]
    pub const fn nan_literal(self) -> bool {
        self.dialect().allows_nan_literal()
    }
}

/// Whether `call` lowers to a GPU-supported WGSL VM opcode.
#[cfg(test)]
pub(crate) const fn gpu_supports_call(call: ResolvedCall) -> bool {
    match pointwise_op(call) {
        Some(op) => op.gpu_supported(),
        None => false,
    }
}

use crate::math_fast::{DIV_EPSILON, fast_db_from_power};
use crate::math_fast::{fast_atan_f32, fast_atan2_f32};

macro_rules! pilot_scalar_arm_body {
    (Unary, $vm_scalar:path, $stack:ident, $sp:ident) => {{
        $stack[$sp - 1] = $vm_scalar($stack[$sp - 1]);
    }};
    (Binary, $vm_scalar:path, $stack:ident, $sp:ident) => {{
        $sp -= 1;
        let a = $stack[$sp - 1];
        let b = $stack[$sp];
        $stack[$sp - 1] = $vm_scalar(a, b);
    }};
}

macro_rules! dispatch_vm_scalar_inner {
    (
        [ $op:expr, $stack:ident, $sp:ident, { $($rest:tt)* } ]
        $($variant:ident $(as $call:ident)?: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        match $op {
            $(
                Op::$variant => pilot_scalar_arm_body!($arity, $vm_scalar, $stack, $sp),
            )*
            $($rest)*
        }
    };
}

macro_rules! dispatch_vm_scalar {
    ($op:expr, $stack:ident, $sp:ident, { $($rest:tt)* }) => {
        crate::ops::with_pilot_expr_ops!(
            dispatch_vm_scalar_inner,
            $op, $stack, $sp, { $($rest)* }
        )
    };
}

mod fused;

// Keep scalar raster expressions on the same opcodes and nodata rules at both precisions.
mod scalar32 {
    use super::{
        CmpOp, DIV_EPSILON, MAX_EXPR_BANDS, MAX_VM_STACK, Op, fast_acos_f32 as eval_arccos_scalar,
        fast_asin_f32 as eval_arcsin_scalar, fast_atan_f32 as eval_arctan_scalar, fast_atan2_f32,
        fast_cosh_f32 as eval_cosh_scalar, fast_db_from_power as db_from_power,
        fast_sinh_f32 as eval_sinh_scalar, fast_tan_f32 as eval_tan_scalar,
        fast_tanh_f32 as eval_tanh_scalar,
    };
    type Scalar = f32;
    #[inline(always)]
    pub(super) fn eval_pow(a: f32, b: f32) -> f32 {
        if b.abs() <= 16.0 && b.trunc() == b {
            super::small_pow(a, b as i32)
        } else {
            a.powf(b)
        }
    }
    #[inline(always)]
    pub(super) fn eval_arctan2_scalar(a: f32, b: f32) -> f32 {
        if a.is_nan() || b.is_nan() {
            f32::NAN
        } else {
            fast_atan2_f32(a, b)
        }
    }
    include!("vm/scalar.rs");
}

#[allow(
    clippy::useless_conversion,
    reason = "shared scalar VM widens f32 or retains f64 for variance"
)]
mod scalar64 {
    use super::{CmpOp, DIV_EPSILON, MAX_EXPR_BANDS, MAX_VM_STACK, Op};
    type Scalar = f64;
    fn eval_pow(a: f64, b: f64) -> f64 {
        a.powf(b)
    }
    fn db_from_power(x: f64) -> f64 {
        if x > 0.0 { 10.0 * x.log10() } else { f64::NAN }
    }
    fn eval_tan_scalar(x: f64) -> f64 {
        x.tan()
    }
    fn eval_arcsin_scalar(x: f64) -> f64 {
        if (-1.0..=1.0).contains(&x) {
            x.asin()
        } else {
            f64::NAN
        }
    }
    fn eval_arccos_scalar(x: f64) -> f64 {
        if (-1.0..=1.0).contains(&x) {
            x.acos()
        } else {
            f64::NAN
        }
    }
    fn eval_arctan_scalar(x: f64) -> f64 {
        x.atan()
    }
    fn eval_sinh_scalar(x: f64) -> f64 {
        x.sinh()
    }
    fn eval_cosh_scalar(x: f64) -> f64 {
        x.cosh()
    }
    fn eval_tanh_scalar(x: f64) -> f64 {
        x.tanh()
    }
    #[inline(always)]
    fn eval_arctan2_scalar(a: f64, b: f64) -> f64 {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.atan2(b)
        }
    }
    include!("vm/scalar.rs");
}

pub(crate) use scalar64::{eval_sign, maximum, minimum};

use scalar32::{
    eval_bit, eval_bit_not_int, eval_bitand_scalar as eval_bitand_f32,
    eval_bitor_scalar as eval_bitor_f32, eval_bitxor_scalar as eval_bitxor_f32,
    eval_log1p_scalar as eval_log1p_f32, eval_ops_scalar, eval_pow as eval_pow_f32, eval_shl,
    eval_shr, eval_sqrt_scalar as eval_sqrt_f32, mod_pow2_finish,
};
#[cfg(not(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
)))]
use scalar32::{eval_ln_scalar as eval_ln_f32, eval_log10_scalar as eval_log10_f32};

/// 4-wide `wasm32` `simd128` vectorization of [`fast_db_from_power`] (bit-identical to scalar).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_db_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_zero = f32x4_splat(0.0);
    let v_one = f32x4_splat(1.0);
    let v_inf = f32x4_splat(f32::INFINITY);
    let v_nan = f32x4_splat(f32::NAN);
    let v_min_norm = f32x4_splat(f32::MIN_POSITIVE);
    let v_sub_scale = f32x4_splat(16_777_216.0);
    let v_sub_bias = f32x4_splat(-24.0);
    let v_bias = i32x4_splat(127);
    let v_mant_mask = i32x4_splat(0x007F_FFFF);
    let v_exp_one = i32x4_splat(0x3F80_0000);
    let c4 = f32x4_splat(-0.081_615_807);
    let c3 = f32x4_splat(0.345_287_06);
    let c2 = f32x4_splat(-0.706_980_2);
    #[allow(clippy::approx_constant)]
    let c1 = f32x4_splat(1.442_695);
    let v_scale = f32x4_splat(3.010_3);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `len == s.len()` and `i + 4 <= len`, so the 16-byte load and store at
        // `ptr.add(i)` stay within `s`. `v128_load` / `v128_store` are unaligned, `s` is
        // uniquely borrowed (`&mut`), and `simd128` is enabled at compile time by the
        // enclosing `cfg`.
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let is_pos = f32x4_gt(x, v_zero);
            let is_inf = f32x4_eq(x, v_inf);
            let is_sub = v128_and(is_pos, f32x4_lt(x, v_min_norm));
            let x_norm = v128_bitselect(f32x4_mul(x, v_sub_scale), x, is_sub);
            let exp_adj = v128_bitselect(v_sub_bias, v_zero, is_sub);
            let exp = f32x4_add(
                f32x4_convert_i32x4(i32x4_sub(u32x4_shr(x_norm, 23), v_bias)),
                exp_adj,
            );
            let m = v128_or(v128_and(x_norm, v_mant_mask), v_exp_one);
            let t = f32x4_sub(m, v_one);
            let p = f32x4_add(f32x4_mul(c4, t), c3);
            let p = f32x4_add(f32x4_mul(p, t), c2);
            let p = f32x4_add(f32x4_mul(p, t), c1);
            let log2_m = f32x4_mul(p, t);
            let val = f32x4_mul(v_scale, f32x4_add(exp, log2_m));
            let res = v128_bitselect(v_inf, val, is_inf);
            let res = v128_bitselect(res, v_nan, is_pos);
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_db_from_power(s[i]);
        i += 1;
    }
}

/// Shared by logarithms and pow. Keep the division and base conversion wide
/// so that rounding errors near one are not amplified by subsequent products.
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn log2_pair<const FOR_POW: bool>(
    m: core::arch::wasm32::v128,
    exp: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let m = f64x2_promote_low_f32x4(m);
    let one = f64x2_splat(1.0);
    let u = f64x2_div(f64x2_sub(m, one), f64x2_add(m, one));
    let u2 = f64x2_mul(u, u);
    // log(m) = 2 atanh(u). For |u| <= 0.172 the relative tail after u^9
    // is below 2.2e-9. Pow multiplies by an exponent before rounding, so
    // retain two more terms there (relative tail below 1.5e-12).
    let mut p = f64x2_splat(1.0 / 9.0);
    if FOR_POW {
        let tail = f64x2_add(
            f64x2_mul(f64x2_splat(1.0 / 13.0), u2),
            f64x2_splat(1.0 / 11.0),
        );
        p = f64x2_add(f64x2_mul(tail, u2), p);
    }
    for d in [7.0, 5.0, 3.0, 1.0] {
        p = f64x2_add(f64x2_mul(p, u2), f64x2_splat(1.0 / d));
    }
    let log_m = f64x2_mul(
        f64x2_splat(2.0 * core::f64::consts::LOG2_E),
        f64x2_mul(u, p),
    );
    f64x2_add(f64x2_promote_low_f32x4(exp), log_m)
}

/// 4-wide `wasm32` `simd128` vectorized `scale * log2(x)` (`scale = 1.0`, `LN_2`, or `LOG10_2`).
/// Uses range reduction to `m ∈ [sqrt(0.5), sqrt(2))` and the odd-series `2*u*(1 + u^2/3 + ...)`
/// in `u = (m - 1) / (m + 1)` (max error <= 2 ULP across all normal and subnormal positive `f32`).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_log_row_wasm(s: &mut [f32], scale: f64) {
    use core::arch::wasm32::*;
    let v_zero = f32x4_splat(0.0);
    let v_inf = f32x4_splat(f32::INFINITY);
    let v_nan = f32x4_splat(f32::NAN);
    let v_min_norm = f32x4_splat(f32::MIN_POSITIVE);
    let v_sub_scale = f32x4_splat(16_777_216.0); // 2^24
    let v_sub_bias = f32x4_splat(24.0);
    // Offset so mantissa lands in [sqrt(0.5), sqrt(2)): 0x3F80_0000 - 0x3F35_04F3 = 0x004A_FB0D.
    let v_sqrt_off = i32x4_splat(0x004A_FB0D);
    let v_sqrt_half = i32x4_splat(0x3F35_04F3);
    let v_mant_mask = i32x4_splat(0x007F_FFFF);
    let v_bias = i32x4_splat(127);
    let v_scale = f64x2_splat(scale);
    let scaled = |m, exp| f32x4_demote_f64x2_zero(f64x2_mul(v_scale, log2_pair::<false>(m, exp)));
    let high = |v| i32x4_shuffle::<2, 3, 2, 3>(v, v);
    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `len == s.len()` and `i + 4 <= len`, so the 16-byte load and store at
        // `ptr.add(i)` stay within `s`. `v128_load` / `v128_store` are unaligned, `s` is
        // uniquely borrowed (`&mut`), and `simd128` is enabled at compile time by the
        // enclosing `cfg`.
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let is_pos = f32x4_gt(x, v_zero);
            let is_inf = f32x4_eq(x, v_inf);
            let is_sub = f32x4_lt(x, v_min_norm);
            let xn = v128_bitselect(f32x4_mul(x, v_sub_scale), x, is_sub);
            let sub_adj = v128_bitselect(v_sub_bias, v_zero, is_sub);

            let adj = i32x4_add(xn, v_sqrt_off);
            let exp = f32x4_sub(
                f32x4_convert_i32x4(i32x4_sub(u32x4_shr(adj, 23), v_bias)),
                sub_adj,
            );
            let m = i32x4_add(v128_and(adj, v_mant_mask), v_sqrt_half);
            let val = i32x4_shuffle::<0, 1, 4, 5>(scaled(m, exp), scaled(high(m), high(exp)));
            let res = v128_bitselect(v_inf, val, is_inf);
            let res = v128_bitselect(res, v_nan, is_pos);
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        let x = s[i];
        s[i] = if x > 0.0 {
            (f64::from(x).log2() * scale) as f32
        } else {
            f32::NAN
        };
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `exp(x)` via Cody-Waite range reduction `x = k*ln(2) + r`
/// (`|r| <= ln(2)/2`) and degree-7 Taylor polynomial (<= 2 ULP across normal `f32` outputs).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_exp_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_one = f32x4_splat(1.0);
    let v_log2_e = f32x4_splat(core::f32::consts::LOG2_E);
    // Cody-Waite split of ln(2): LN2_HI + LN2_LO = ln(2) to 40+ bits.
    let v_ln2_hi = f32x4_splat(0.693_145_75);
    let v_ln2_lo = f32x4_splat(1.428_606_8e-6);
    let v_bias = i32x4_splat(127);
    let c2 = f32x4_splat(0.5);
    let c3 = f32x4_splat(1.0 / 6.0);
    let c4 = f32x4_splat(1.0 / 24.0);
    let c5 = f32x4_splat(1.0 / 120.0);
    let c7 = f32x4_splat(1.0 / 5040.0);
    let c6 = f32x4_splat(1.0 / 720.0);

    let mut chunks = s.chunks_exact_mut(4);
    for chunk in &mut chunks {
        // SAFETY: `chunk` has length 4 (16 bytes), so the unaligned 16-byte load and store
        // stay within `chunk`. Pointers are derived fresh from `chunk` and never reused
        // across any scalar fallback access to `chunk`. `simd128` is enabled at compile
        // time by the enclosing `cfg`.
        unsafe {
            let x = v128_load(chunk.as_ptr() as *const v128);
            let kf = f32x4_nearest(f32x4_mul(x, v_log2_e));
            // Constructing 2^k from exponent bits requires a normal finite power of two.
            if v128_any_true(v128_or(
                f32x4_lt(kf, f32x4_splat(-126.0)),
                f32x4_gt(kf, f32x4_splat(127.0)),
            )) {
                for v in chunk.iter_mut() {
                    *v = v.exp();
                }
                continue;
            }
            let r = f32x4_sub(
                f32x4_sub(x, f32x4_mul(kf, v_ln2_hi)),
                f32x4_mul(kf, v_ln2_lo),
            );
            let p = f32x4_add(f32x4_mul(c7, r), c6);
            let p = f32x4_add(f32x4_mul(p, r), c5);
            let p = f32x4_add(f32x4_mul(p, r), c4);
            let p = f32x4_add(f32x4_mul(p, r), c3);
            let p = f32x4_add(f32x4_mul(p, r), c2);
            let p = f32x4_add(f32x4_mul(p, r), v_one);
            let p = f32x4_add(f32x4_mul(p, r), v_one);
            let ki = i32x4_trunc_sat_f32x4(kf);
            let pow2k = i32x4_shl(i32x4_add(ki, v_bias), 23);
            let val = f32x4_mul(p, pow2k);
            v128_store(chunk.as_mut_ptr() as *mut v128, val);
        }
    }
    for v in chunks.into_remainder() {
        *v = v.exp();
    }
}

// Cephes sinf on [-pi/4, pi/4], shared by sin, cos and both tan paths.
const SIN_C3: f32 = -1.666_665_5e-1;
const SIN_C5: f32 = 8.332_161e-3;
const SIN_C7: f32 = -1.951_529_6e-4;

/// 4-wide `wasm32` `simd128` vectorized `sin(x)` / `cos(x)` via Cody-Waite `pi/2` range reduction
/// and minimax polynomials on `[-pi/4, pi/4]` (max error <= 2 ULP for `|x| <= 6400`; scalar
/// fallback for non-finite or huge arguments).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_sin_cos_row_wasm(s: &mut [f32], is_cos: bool) {
    use core::arch::wasm32::*;
    let v_two_over_pi = f32x4_splat(core::f32::consts::FRAC_2_PI);
    // Split pi/2 so the first three products are exact for |kf| <= 4096.
    // A single rounded low product can miss by 3.62e-11 near either function's
    // zeros. Splitting it keeps the tail error below 8e-16 without a lane check.
    let v_pio2_hi = f32x4_splat(f32::from_bits(0x3fc9_0000));
    let v_pio2_mid = f32x4_splat(f32::from_bits(0x39fd_a000));
    let v_pio2_lo = f32x4_splat(f32::from_bits(0x33a2_2000));
    let v_pio2_tail = f32x4_splat(f32::from_bits(0x2c34_611a));
    let v_max_x = f32x4_splat(6_400.0_f32);
    let v_one = f32x4_splat(1.0);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let v_i1 = i32x4_splat(1);
    let v_i0 = i32x4_splat(0);
    let s3 = f32x4_splat(SIN_C3);
    let s5 = f32x4_splat(SIN_C5);
    let s7 = f32x4_splat(SIN_C7);
    let c2 = f32x4_splat(-0.5_f32);
    let c4 = f32x4_splat(4.166_664_6e-2_f32);
    let c6 = f32x4_splat(-1.388_731_6e-3_f32);
    let c8 = f32x4_splat(2.443_315_7e-5_f32);
    let q_off = i32x4_splat(if is_cos { 1 } else { 0 });

    let mut chunks = s.chunks_exact_mut(4);
    for chunk in &mut chunks {
        // SAFETY: `chunk` has length 4 (16 bytes), so the unaligned 16-byte load and store
        // stay within `chunk`. Pointers are derived fresh from `chunk` and never reused
        // across any scalar fallback access to `chunk`. `simd128` is enabled at compile
        // time by the enclosing `cfg`.
        unsafe {
            let x = v128_load(chunk.as_ptr() as *const v128);
            // Absolute f32 bit patterns sort NaNs and infinity above all finite values.
            let bad = i32x4_gt(f32x4_abs(x), v_max_x);
            if v128_any_true(bad) {
                for v in chunk.iter_mut() {
                    *v = if is_cos { v.cos() } else { v.sin() };
                }
                continue;
            }
            let kf = f32x4_nearest(f32x4_mul(x, v_two_over_pi));
            let r = f32x4_sub(x, f32x4_mul(kf, v_pio2_hi));
            let r = f32x4_sub(r, f32x4_mul(kf, v_pio2_mid));
            let r = f32x4_sub(r, f32x4_mul(kf, v_pio2_lo));
            let r = f32x4_sub(r, f32x4_mul(kf, v_pio2_tail));
            let r2 = f32x4_mul(r, r);

            // sin(r) = r * (1 + r^2 * (s3 + r^2 * (s5 + r^2 * s7)))
            let sp = f32x4_add(f32x4_mul(s7, r2), s5);
            let sp = f32x4_add(f32x4_mul(sp, r2), s3);
            let sin_r = f32x4_add(r, f32x4_mul(r, f32x4_mul(r2, sp)));

            // cos(r) = 1 + r^2 * (c2 + r^2 * (c4 + r^2 * (c6 + r^2 * c8)))
            let cp = f32x4_add(f32x4_mul(c8, r2), c6);
            let cp = f32x4_add(f32x4_mul(cp, r2), c4);
            let cp = f32x4_add(f32x4_mul(cp, r2), c2);
            let cos_r = f32x4_add(v_one, f32x4_mul(r2, cp));

            let q = i32x4_add(i32x4_trunc_sat_f32x4(kf), q_off);
            let use_cos = i32x4_ne(v128_and(q, v_i1), v_i0);
            let sign = v128_and(i32x4_shl(q, 30), v_sign_bit); // quadrant bit 1
            let val = v128_bitselect(cos_r, sin_r, use_cos);
            let res = v128_xor(val, sign);
            // `sin(±0) == ±0`: Cody-Waite reduction turns `-0 - (-0 * hi)` into `+0`, so pass
            // exact zeros through unchanged to keep the sign (scalar parity).
            let res = if is_cos {
                res
            } else {
                v128_bitselect(x, res, f32x4_eq(x, f32x4_splat(0.0)))
            };
            v128_store(chunk.as_mut_ptr() as *mut v128, res);
        }
    }
    for v in chunks.into_remainder() {
        *v = if is_cos { v.cos() } else { v.sin() };
    }
}

/// 4-wide `wasm32` `simd128` vectorized `atan2(y, x)` using A&S 4.4.49 minimax polynomial on
/// `[0, 1]` (exact scalar fallback for non-finite or `(0, 0)` lanes).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_atan2_row_wasm(lhs: &mut [f32], rhs: &[f32]) {
    use core::arch::wasm32::*;
    let v_zero = f32x4_splat(0.0);
    let v_one = f32x4_splat(1.0);
    let v_inf = f32x4_splat(f32::INFINITY);
    let v_pi = f32x4_splat(core::f32::consts::PI);
    let v_pio2 = f32x4_splat(core::f32::consts::FRAC_PI_2);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let a17 = f32x4_splat(0.002_866_225_7_f32);
    let a15 = f32x4_splat(-0.016_165_737_f32);
    let a13 = f32x4_splat(0.042_909_614_f32);
    let a11 = f32x4_splat(-0.075_289_64_f32);
    let a9 = f32x4_splat(0.106_562_64_f32);
    let a7 = f32x4_splat(-0.142_089_f32);
    let a5 = f32x4_splat(0.199_935_5_f32);
    let a3 = f32x4_splat(-0.333_331_46_f32);

    let len = lhs.len();
    assert!(rhs.len() >= len, "rhs row shorter than lhs row");
    let rhs = &rhs[..len];
    let mut lchunks = lhs.chunks_exact_mut(4);
    let mut rchunks = rhs.chunks_exact(4);
    for (lc, rc) in (&mut lchunks).zip(&mut rchunks) {
        // SAFETY: `lc` and `rc` each have length 4 (16 bytes), so the unaligned 16-byte
        // loads and store stay in bounds. Pointers are derived fresh from `lc`/`rc` and
        // never reused across any scalar fallback access to `lc`. `simd128` is enabled at
        // compile time by the enclosing `cfg`.
        unsafe {
            let y = v128_load(lc.as_ptr() as *const v128);
            let x = v128_load(rc.as_ptr() as *const v128);
            let ax = f32x4_abs(x);
            let ay = f32x4_abs(y);
            let max_v = f32x4_pmax(ax, ay);
            let bad = v128_or(
                v128_or(f32x4_ne(x, x), f32x4_ne(y, y)),
                v128_or(f32x4_eq(max_v, v_zero), f32x4_eq(max_v, v_inf)),
            );
            if v128_any_true(bad) {
                for (l, &b) in lc.iter_mut().zip(rc.iter()) {
                    let a = *l;
                    *l = if a.is_nan() || b.is_nan() {
                        f32::NAN
                    } else {
                        fast_atan2_f32(a, b)
                    };
                }
                continue;
            }
            let z = f32x4_div(f32x4_pmin(ax, ay), max_v);
            let z2 = f32x4_mul(z, z);
            let p = f32x4_add(f32x4_mul(a17, z2), a15);
            let p = f32x4_add(f32x4_mul(p, z2), a13);
            let p = f32x4_add(f32x4_mul(p, z2), a11);
            let p = f32x4_add(f32x4_mul(p, z2), a9);
            let p = f32x4_add(f32x4_mul(p, z2), a7);
            let p = f32x4_add(f32x4_mul(p, z2), a5);
            let p = f32x4_add(f32x4_mul(p, z2), a3);
            let p = f32x4_add(f32x4_mul(p, z2), v_one);
            let r = f32x4_mul(z, p);
            let r = v128_bitselect(f32x4_sub(v_pio2, r), r, f32x4_gt(ay, ax));
            let r = v128_bitselect(f32x4_sub(v_pi, r), r, f32x4_lt(x, v_zero));
            let res = v128_or(r, v128_and(y, v_sign_bit));
            v128_store(lc.as_mut_ptr() as *mut v128, res);
        }
    }
    for (l, &b) in lchunks.into_remainder().iter_mut().zip(rchunks.remainder()) {
        let a = *l;
        *l = if a.is_nan() || b.is_nan() {
            f32::NAN
        } else {
            fast_atan2_f32(a, b)
        };
    }
}

/// A binary32 square is rounded just once. For larger powers accumulate in
/// binary64 and take the reciprocal before narrowing, preserving subnormals
/// even when the positive power would overflow binary32.
#[inline(always)]
fn small_pow(x: f32, n: i32) -> f32 {
    if n == 0 {
        return 1.0;
    }
    if x.is_nan() {
        return f32::NAN;
    }
    if n == 2 {
        return x * x;
    }
    f64::from(x).powi(n) as f32
}

#[inline]
fn pow_row_integer(row: &mut [f32], n: i32) {
    match n {
        0 => row.fill(1.0),
        2 => row.iter_mut().for_each(|x| *x = small_pow(*x, 2)),
        _ => row.iter_mut().for_each(|x| *x = small_pow(*x, n)),
    }
}

/// Match scalar squaring for small integer powers. Other powers can use
/// `exp2(b * log2(a))` for positive normal bases and finite exponents.
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_pow_row_wasm(lhs: &mut [f32], rhs: &[f32]) {
    use core::arch::wasm32::*;
    let v_one = f32x4_splat(1.0);
    let v_inf = f32x4_splat(f32::INFINITY);
    let v_min_norm = f32x4_splat(f32::MIN_POSITIVE);
    let v_sqrt_off = i32x4_splat(0x004A_FB0D);
    let v_sqrt_half = i32x4_splat(0x3F35_04F3);
    let v_mant_mask = i32x4_splat(0x007F_FFFF);
    let v_bias = i32x4_splat(127);
    // Reduce two lanes at a time. Rounding either log2(a) or its product
    // with b to f32 can lose many ULPs in the result. Narrow only after
    // removing the integer exponent, when the remainder is in [-0.5, 0.5].
    let reduce = |m, exp, b| {
        let log_a = log2_pair::<true>(m, exp);
        let t = f64x2_mul(f64x2_promote_low_f32x4(b), log_a);
        let k = f64x2_nearest(t);
        (k, f64x2_sub(t, k))
    };
    let high = |v| i32x4_shuffle::<2, 3, 2, 3>(v, v);
    let pack = |lo, hi| {
        i32x4_shuffle::<0, 1, 4, 5>(f32x4_demote_f64x2_zero(lo), f32x4_demote_f64x2_zero(hi))
    };
    let v_ln2 = f32x4_splat(core::f32::consts::LN_2);
    let e2 = f32x4_splat(0.5);
    let e3 = f32x4_splat(1.0 / 6.0);
    let e4 = f32x4_splat(1.0 / 24.0);
    let e5 = f32x4_splat(1.0 / 120.0);
    let e6 = f32x4_splat(1.0 / 720.0);

    let len = lhs.len();
    assert!(rhs.len() >= len, "rhs row shorter than lhs row");
    let rhs = &rhs[..len];
    let mut lchunks = lhs.chunks_exact_mut(4);
    let mut rchunks = rhs.chunks_exact(4);
    for (lc, rc) in (&mut lchunks).zip(&mut rchunks) {
        // SAFETY: `lc` and `rc` each have length 4 (16 bytes), so the unaligned 16-byte
        // loads and store stay in bounds. Pointers are derived fresh from `lc`/`rc` and
        // never reused across any scalar fallback access to `lc`. `simd128` is enabled at
        // compile time by the enclosing `cfg`.
        unsafe {
            let a = v128_load(lc.as_ptr() as *const v128);
            let b = v128_load(rc.as_ptr() as *const v128);
            let small_integer = v128_and(
                f32x4_eq(b, f32x4_trunc(b)),
                f32x4_le(f32x4_abs(b), f32x4_splat(16.0)),
            );
            if v128_any_true(small_integer) && i32x4_all_true(f32x4_eq(b, f32x4_splat(rc[0]))) {
                pow_row_integer(lc, rc[0] as i32);
                continue;
            }
            // Mixed small integers and exceptional bases/exponents bypass the
            // approximation per lane so neighboring lanes never change a lane's result.
            let bad = v128_or(
                v128_or(f32x4_lt(a, v_min_norm), f32x4_eq(a, v_inf)),
                v128_or(
                    f32x4_ne(a, a),
                    v128_or(f32x4_ne(b, b), f32x4_eq(f32x4_abs(b), v_inf)),
                ),
            );
            let fallback_pre = v128_or(small_integer, bad);
            if i32x4_all_true(fallback_pre) {
                for (l, &r) in lc.iter_mut().zip(rc.iter()) {
                    *l = eval_pow_f32(*l, r);
                }
                continue;
            }
            let a_safe = v128_bitselect(v_one, a, fallback_pre);
            let b_safe = v128_bitselect(v_one, b, fallback_pre);
            let adj = i32x4_add(a_safe, v_sqrt_off);
            let exp_a = f32x4_convert_i32x4(i32x4_sub(u32x4_shr(adj, 23), v_bias));
            let m = i32x4_add(v128_and(adj, v_mant_mask), v_sqrt_half);
            let (k_lo, r_lo) = reduce(m, exp_a, b_safe);
            let (k_hi, r_hi) = reduce(high(m), high(exp_a), high(b_safe));
            let kf = pack(k_lo, k_hi);
            // Constructing 2^k from exponent bits requires a normal finite power of two.
            let oob = v128_or(
                f32x4_gt(kf, f32x4_splat(127.0)),
                f32x4_lt(kf, f32x4_splat(-126.0)),
            );
            let fallback = v128_or(fallback_pre, oob);
            if i32x4_all_true(fallback) {
                for (l, &r) in lc.iter_mut().zip(rc.iter()) {
                    *l = eval_pow_f32(*l, r);
                }
                continue;
            }
            let kf_safe = v128_bitselect(f32x4_splat(0.0), kf, oob);
            let r = f32x4_mul(pack(r_lo, r_hi), v_ln2);
            let ep = f32x4_add(f32x4_mul(f32x4_splat(1.0 / 5040.0), r), e6);
            let ep = f32x4_add(f32x4_mul(ep, r), e5);
            let ep = f32x4_add(f32x4_mul(ep, r), e4);
            let ep = f32x4_add(f32x4_mul(ep, r), e3);
            let ep = f32x4_add(f32x4_mul(ep, r), e2);
            let ep = f32x4_add(f32x4_mul(ep, r), v_one);
            let ep = f32x4_add(f32x4_mul(ep, r), v_one);
            let ki = i32x4_trunc_sat_f32x4(kf_safe);
            let pow2k = i32x4_shl(i32x4_add(ki, v_bias), 23);
            let val = f32x4_mul(ep, pow2k);
            if v128_any_true(fallback) {
                let orig = [lc[0], lc[1], lc[2], lc[3]];
                v128_store(lc.as_mut_ptr() as *mut v128, val);
                let mask = i32x4_bitmask(fallback);
                for i in 0..4 {
                    if (mask & (1 << i)) != 0 {
                        lc[i] = eval_pow_f32(orig[i], rc[i]);
                    }
                }
            } else {
                v128_store(lc.as_mut_ptr() as *mut v128, val);
            }
        }
    }
    for (l, &r) in lchunks.into_remainder().iter_mut().zip(rchunks.remainder()) {
        *l = eval_pow_f32(*l, r);
    }
}

/// Fast scalar `exp(x)` for `f32` via Cody-Waite `ln(2)` range reduction and degree-6 Taylor
/// polynomial (`<= 2 ULP` across normal outputs; exact `0.0` / `+inf` / `NaN` handling).
#[inline(always)]
fn fast_exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x > 88.722_84 {
        return f32::INFINITY;
    }
    if x < -103.972_08 {
        return 0.0;
    }
    let kf = (x * core::f32::consts::LOG2_E).round_ties_even();
    // Cody-Waite split of ln(2): LN2_HI + LN2_LO = ln(2) to 40+ bits.
    let r = (x - kf * 0.693_145_75_f32) - kf * 1.428_606_8e-6_f32;
    let p = (((((1.0 / 720.0) * r + (1.0 / 120.0)) * r + (1.0 / 24.0)) * r + (1.0 / 6.0)) * r
        + 0.5)
        * r
        + 1.0;
    let p = p * r + 1.0;
    let ki = kf as i32;
    if ki > 127 {
        // ki == 128 (x in [88.376, 88.723]): split 2^128 = 2^127 * 2.0.
        let pow2_127 = f32::from_bits(254u32 << 23);
        (p * pow2_127) * 2.0
    } else if ki < -126 {
        // Subnormal result: split 2^ki = 2^(ki + 64) * 2^-64.
        let pow2_hi = f32::from_bits(((ki + 191) as u32) << 23);
        let pow2_lo = f32::from_bits(63u32 << 23);
        (p * pow2_hi) * pow2_lo
    } else {
        let pow2k = f32::from_bits(((ki + 127) as u32) << 23);
        p * pow2k
    }
}

/// `f32::floor` without a libm call on baseline SSE2 targets: for `|x| < 2^23` truncate through
/// `i32`, subtract one when truncation rounded up, and restore the sign (so `-0.0` stays `-0.0`).
/// NaN, `±Inf`, and `|x| >= 2^23` (already integral) pass through unchanged.
#[inline(always)]
pub(crate) fn floor_f32(x: f32) -> f32 {
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "sse4.1"))))]
    {
        x.floor()
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "sse4.1")))]
    {
        let t = x as i32 as f32;
        let r = (t - f32::from(u8::from(x < t))).copysign(x);
        if x.abs() < 8_388_608.0 { r } else { x }
    }
}

/// Fast scalar `tan(x)` for `f32` via 3-part Cody-Waite `pi/2` range reduction and minimax
/// `sin(r)` / `cos(r)` polynomials on `[-pi/4, pi/4]` (`|x| <= 6400`; `NaN` for non-finite,
/// `x.tan()` fallback for huge finite angles).
#[inline(always)]
pub(crate) fn fast_tan_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if x.abs() > 6_400.0_f32 {
        return x.tan();
    }
    let kf = (x * core::f32::consts::FRAC_2_PI).round_ties_even();
    let pio2_hi = f32::from_bits(0x3fc9_0000);
    let pio2_mid = f32::from_bits(0x39fd_a000);
    let pio2_lo = f32::from_bits(0x33a2_2168);
    let mut r = ((x - kf * pio2_hi) - kf * pio2_mid) - kf * pio2_lo;
    // Near poles or non-zero multiples of pi/2, f32 Cody-Waite reduction loses relative
    // precision when |r| is tiny; refine with a 2-part exact-product f64 split of pi/2 (~90 bits).
    if kf != 0.0_f32 && r.abs() < 1e-4_f32 {
        let kf64 = f64::from(kf);
        // 37-bit mantissa (16 trailing zero bits) => `kf64 * pio2_64_hi` is exact for |kf| <= 4096.
        let pio2_64_hi = f64::from_bits(0x3ff9_21fb_5444_0000);
        let pio2_64_lo = 2.563_344_144_979_565_5e-12_f64;
        r = ((f64::from(x) - kf64 * pio2_64_hi) - kf64 * pio2_64_lo) as f32;
    }
    let r2 = r * r;

    let sp = (SIN_C7 * r2 + SIN_C5) * r2 + SIN_C3;
    let sin_r = r + r * (r2 * sp);

    let cp =
        ((2.443_315_7e-5_f32 * r2 - 1.388_731_6e-3_f32) * r2 + 4.166_664_6e-2_f32) * r2 - 0.5_f32;
    let cos_r = 1.0_f32 + r2 * cp;

    let q = kf as i32;
    if (q & 1) != 0 {
        -cos_r / sin_r
    } else {
        sin_r / cos_r
    }
}

/// Cephes degree-4 minimax polynomial `P(z)` for `(asin(sqrt(z)) - sqrt(z)) / (z * sqrt(z))`
/// on `z ∈ [0, 0.25]` (`|err| <= 2e-8` rad).
#[inline(always)]
fn fast_asin_poly_f32(z: f32) -> f32 {
    let p = 4.216_32e-2_f32;
    let p = p * z + 2.418_131e-2_f32;
    let p = p * z + 4.547_002_6e-2_f32;
    let p = p * z + 7.495_300_3e-2_f32;
    p * z + 1.666_675_2e-1_f32
}

/// Fast scalar `asin(x)` for `f32` using half-angle reduction at `|x| = 0.5` and Cephes minimax
/// polynomial (`< 5e-7` rad across `[-1, 1]`; `NaN` for `|x| > 1` or `NaN`).
#[inline(always)]
pub(crate) fn fast_asin_f32(x: f32) -> f32 {
    let a = x.abs();
    if a.is_nan() || a > 1.0_f32 {
        return f32::NAN;
    }
    let r = if a <= 0.5_f32 {
        let z = a * a;
        a + a * z * fast_asin_poly_f32(z)
    } else {
        let z = 0.5_f32 * (1.0_f32 - a);
        let s = z.sqrt();
        let y = s + s * z * fast_asin_poly_f32(z);
        core::f32::consts::FRAC_PI_2 - 2.0_f32 * y
    };
    r.copysign(x)
}

/// Fast scalar `acos(x)` for `f32` using half-angle reduction at `|x| = 0.5` and Cephes minimax
/// polynomial (`< 5e-7` rad across `[-1, 1]`, cancellation-free near `x = 1.0`; `NaN` for
/// `|x| > 1` or `NaN`).
#[inline(always)]
pub(crate) fn fast_acos_f32(x: f32) -> f32 {
    let a = x.abs();
    if a.is_nan() || a > 1.0_f32 {
        return f32::NAN;
    }
    if a <= 0.5_f32 {
        let z = a * a;
        let y = a + a * z * fast_asin_poly_f32(z);
        core::f32::consts::FRAC_PI_2 - y.copysign(x)
    } else {
        let z = 0.5_f32 * (1.0_f32 - a);
        let s = z.sqrt();
        let y = 2.0_f32 * (s + s * z * fast_asin_poly_f32(z));
        if x < 0.0_f32 {
            core::f32::consts::PI - y
        } else {
            y
        }
    }
}

/// Fast scalar `sinh(x)` for `f32`: odd Taylor polynomial on `|x| < 1`, `0.5 * (e^|x| - e^-|x|)`
/// via `fast_exp_f32` on `[1, 88]`, and half-argument squaring on `(88, 90]` so finite outputs up
/// to `~89.416` do not overflow prematurely (`±inf` beyond, `NaN` propagated).
#[inline(always)]
pub(crate) fn fast_sinh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let a = x.abs();
    let r = if a < 1.0_f32 {
        let x2 = a * a;
        let p = (((1.0 / 362_880.0_f32) * x2 + (1.0 / 5_040.0_f32)) * x2 + (1.0 / 120.0_f32)) * x2
            + (1.0 / 6.0_f32);
        a + a * (x2 * p)
    } else if a <= 88.0_f32 {
        let e = fast_exp_f32(a);
        0.5_f32 * (e - e.recip())
    } else if a <= 90.0_f32 {
        let t = fast_exp_f32(0.5_f32 * a);
        (0.5_f32 * t) * t
    } else {
        f32::INFINITY
    };
    r.copysign(x)
}

/// Fast scalar `cosh(x)` for `f32`: `0.5 * (e^|x| + e^-|x|)` via `fast_exp_f32` on `|x| <= 88`,
/// half-argument squaring on `(88, 90]`, `+inf` beyond, `NaN` propagated.
#[inline(always)]
pub(crate) fn fast_cosh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let a = x.abs();
    if a <= 88.0_f32 {
        let e = fast_exp_f32(a);
        0.5_f32 * (e + e.recip())
    } else if a <= 90.0_f32 {
        let t = fast_exp_f32(0.5_f32 * a);
        (0.5_f32 * t) * t
    } else {
        f32::INFINITY
    }
}

/// Fast scalar `tanh(x)` for `f32`: Padé [5/4] rational on `|x| < 0.5` (`< 1e-10` error, zero
/// cancellation), `1 - 2 / (e^(2|x|) + 1)` on `[0.5, 9.02)` (monotonic up to saturation), and
/// exact `±1.0` for `|x| >= 9.02` (including `±inf`; `NaN` propagated).
#[inline(always)]
pub(crate) fn fast_tanh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let a = x.abs();
    let r = if a < 0.5_f32 {
        let u = a * a;
        let num = (u + 105.0_f32) * u + 945.0_f32;
        let den = (15.0_f32 * u + 420.0_f32) * u + 945.0_f32;
        a * (num / den)
    } else if a < 9.02_f32 {
        let e2 = fast_exp_f32(2.0_f32 * a);
        1.0_f32 - 2.0_f32 / (e2 + 1.0_f32)
    } else {
        1.0_f32
    };
    r.copysign(x)
}

/// Internal 4-wide `wasm32` `simd128` `exp(x)` for finite lanes in the normal-output range
/// (`x ∈ [-87.3, 88.0]`, so `round(x * log2(e)) ∈ [-126, 127]` and `2^k` is a normal `f32`).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline(always)]
fn fast_exp_f32x4(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let v_one = f32x4_splat(1.0);
    let v_log2_e = f32x4_splat(core::f32::consts::LOG2_E);
    let v_ln2_hi = f32x4_splat(0.693_145_75);
    let v_ln2_lo = f32x4_splat(1.428_606_8e-6);
    let v_bias = i32x4_splat(127);
    let c2 = f32x4_splat(0.5);
    let c3 = f32x4_splat(1.0 / 6.0);
    let c4 = f32x4_splat(1.0 / 24.0);
    let c5 = f32x4_splat(1.0 / 120.0);
    let c6 = f32x4_splat(1.0 / 720.0);

    let kf = f32x4_nearest(f32x4_mul(x, v_log2_e));
    let r = f32x4_sub(
        f32x4_sub(x, f32x4_mul(kf, v_ln2_hi)),
        f32x4_mul(kf, v_ln2_lo),
    );
    let p = f32x4_add(f32x4_mul(c6, r), c5);
    let p = f32x4_add(f32x4_mul(p, r), c4);
    let p = f32x4_add(f32x4_mul(p, r), c3);
    let p = f32x4_add(f32x4_mul(p, r), c2);
    let p = f32x4_add(f32x4_mul(p, r), v_one);
    let p = f32x4_add(f32x4_mul(p, r), v_one);
    let ki = i32x4_trunc_sat_f32x4(kf);
    let pow2k = i32x4_shl(i32x4_add(ki, v_bias), 23);
    f32x4_mul(p, pow2k)
}

/// 4-wide `wasm32` `simd128` vectorized `tan(x)` via Cody-Waite `pi/2` range reduction and
/// minimax `sin(r)` / `cos(r)` on `[-pi/4, pi/4]` (scalar `fast_tan_f32` fallback for non-finite
/// or `|x| > 6400`).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_tan_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_two_over_pi = f32x4_splat(core::f32::consts::FRAC_2_PI);
    let v_pio2_hi = f32x4_splat(f32::from_bits(0x3fc9_0000));
    let v_pio2_mid = f32x4_splat(f32::from_bits(0x39fd_a000));
    let v_pio2_lo = f32x4_splat(f32::from_bits(0x33a2_2168));
    let v_max_x = f32x4_splat(6_400.0_f32);
    let v_pole_eps = f32x4_splat(1e-4_f32);
    let v_zero = f32x4_splat(0.0);
    let v_one = f32x4_splat(1.0);
    let v_i1 = i32x4_splat(1);
    let v_i0 = i32x4_splat(0);
    let s3 = f32x4_splat(SIN_C3);
    let s5 = f32x4_splat(SIN_C5);
    let s7 = f32x4_splat(SIN_C7);
    let c2 = f32x4_splat(-0.5_f32);
    let c4 = f32x4_splat(4.166_664_6e-2_f32);
    let c6 = f32x4_splat(-1.388_731_6e-3_f32);
    let c8 = f32x4_splat(2.443_315_7e-5_f32);

    let mut chunks = s.chunks_exact_mut(4);
    for chunk in &mut chunks {
        // SAFETY: `chunk` has length 4 (16 bytes), so the unaligned 16-byte load and store
        // stay within `chunk`. Pointers are derived fresh from `chunk` and never reused
        // across any scalar fallback access to `chunk`. `simd128` is enabled at compile
        // time by the enclosing `cfg`.
        unsafe {
            let x = v128_load(chunk.as_ptr() as *const v128);
            let bad = v128_or(f32x4_ne(x, x), f32x4_gt(f32x4_abs(x), v_max_x));
            if v128_any_true(bad) {
                for v in chunk.iter_mut() {
                    *v = fast_tan_f32(*v);
                }
                continue;
            }
            let kf = f32x4_nearest(f32x4_mul(x, v_two_over_pi));
            let r = f32x4_sub(x, f32x4_mul(kf, v_pio2_hi));
            let r = f32x4_sub(r, f32x4_mul(kf, v_pio2_mid));
            let r = f32x4_sub(r, f32x4_mul(kf, v_pio2_lo));
            let near_axis = v128_and(f32x4_ne(kf, v_zero), f32x4_lt(f32x4_abs(r), v_pole_eps));
            if v128_any_true(near_axis) {
                for v in chunk.iter_mut() {
                    *v = fast_tan_f32(*v);
                }
                continue;
            }
            let r2 = f32x4_mul(r, r);

            let sp = f32x4_add(f32x4_mul(s7, r2), s5);
            let sp = f32x4_add(f32x4_mul(sp, r2), s3);
            let sin_r = f32x4_add(r, f32x4_mul(r, f32x4_mul(r2, sp)));

            let cp = f32x4_add(f32x4_mul(c8, r2), c6);
            let cp = f32x4_add(f32x4_mul(cp, r2), c4);
            let cp = f32x4_add(f32x4_mul(cp, r2), c2);
            let cos_r = f32x4_add(v_one, f32x4_mul(r2, cp));

            let q = i32x4_trunc_sat_f32x4(kf);
            let odd = i32x4_ne(v128_and(q, v_i1), v_i0);
            let num = v128_bitselect(f32x4_neg(cos_r), sin_r, odd);
            let den = v128_bitselect(sin_r, cos_r, odd);
            let res = v128_bitselect(x, f32x4_div(num, den), f32x4_eq(x, v_zero));
            v128_store(chunk.as_mut_ptr() as *mut v128, res);
        }
    }
    for v in chunks.into_remainder() {
        *v = fast_tan_f32(*v);
    }
}

/// 4-wide `wasm32` `simd128` vectorized `asin(x)` (branchless, domain-safe).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_asin_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_half = f32x4_splat(0.5);
    let v_one = f32x4_splat(1.0);
    let v_two = f32x4_splat(2.0);
    let v_pio2 = f32x4_splat(core::f32::consts::FRAC_PI_2);
    let v_nan = f32x4_splat(f32::NAN);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let p4 = f32x4_splat(4.216_32e-2_f32);
    let p3 = f32x4_splat(2.418_131e-2_f32);
    let p2 = f32x4_splat(4.547_002_6e-2_f32);
    let p1 = f32x4_splat(7.495_300_3e-2_f32);
    let p0 = f32x4_splat(1.666_675_2e-1_f32);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `len == s.len()` and `i + 4 <= len`, so the 16-byte load and store at
        // `ptr.add(i)` stay within `s`. `v128_load` / `v128_store` are unaligned, `s` is
        // uniquely borrowed (`&mut`), and `simd128` is enabled at compile time by the
        // enclosing `cfg`.
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let a = f32x4_abs(x);
            let valid = f32x4_le(a, v_one);
            let hi = f32x4_gt(a, v_half);
            let z_lo = f32x4_mul(a, a);
            let z_hi = f32x4_mul(v_half, f32x4_sub(v_one, a));
            let z = v128_bitselect(z_hi, z_lo, hi);
            let s_val = v128_bitselect(f32x4_sqrt(z_hi), a, hi);
            let p = f32x4_add(f32x4_mul(p4, z), p3);
            let p = f32x4_add(f32x4_mul(p, z), p2);
            let p = f32x4_add(f32x4_mul(p, z), p1);
            let p = f32x4_add(f32x4_mul(p, z), p0);
            let y = f32x4_add(s_val, f32x4_mul(f32x4_mul(s_val, z), p));
            let r_hi = f32x4_sub(v_pio2, f32x4_mul(v_two, y));
            let r = v128_bitselect(r_hi, y, hi);
            let signed = v128_or(r, v128_and(x, v_sign_bit));
            let res = v128_bitselect(signed, v_nan, valid);
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_asin_f32(s[i]);
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `acos(x)` (branchless, domain-safe).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_acos_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_zero = f32x4_splat(0.0);
    let v_half = f32x4_splat(0.5);
    let v_one = f32x4_splat(1.0);
    let v_two = f32x4_splat(2.0);
    let v_pi = f32x4_splat(core::f32::consts::PI);
    let v_pio2 = f32x4_splat(core::f32::consts::FRAC_PI_2);
    let v_nan = f32x4_splat(f32::NAN);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let p4 = f32x4_splat(4.216_32e-2_f32);
    let p3 = f32x4_splat(2.418_131e-2_f32);
    let p2 = f32x4_splat(4.547_002_6e-2_f32);
    let p1 = f32x4_splat(7.495_300_3e-2_f32);
    let p0 = f32x4_splat(1.666_675_2e-1_f32);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `len == s.len()` and `i + 4 <= len`, so the 16-byte load and store at
        // `ptr.add(i)` stay within `s`. `v128_load` / `v128_store` are unaligned, `s` is
        // uniquely borrowed (`&mut`), and `simd128` is enabled at compile time by the
        // enclosing `cfg`.
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let a = f32x4_abs(x);
            let valid = f32x4_le(a, v_one);
            let hi = f32x4_gt(a, v_half);
            let z_lo = f32x4_mul(a, a);
            let z_hi = f32x4_mul(v_half, f32x4_sub(v_one, a));
            let z = v128_bitselect(z_hi, z_lo, hi);
            let s_val = v128_bitselect(f32x4_sqrt(z_hi), a, hi);
            let p = f32x4_add(f32x4_mul(p4, z), p3);
            let p = f32x4_add(f32x4_mul(p, z), p2);
            let p = f32x4_add(f32x4_mul(p, z), p1);
            let p = f32x4_add(f32x4_mul(p, z), p0);
            let y = f32x4_add(s_val, f32x4_mul(f32x4_mul(s_val, z), p));

            let r_lo = f32x4_sub(v_pio2, v128_or(y, v128_and(x, v_sign_bit)));
            let y2 = f32x4_mul(v_two, y);
            let r_hi = v128_bitselect(f32x4_sub(v_pi, y2), y2, f32x4_lt(x, v_zero));
            let r = v128_bitselect(r_hi, r_lo, hi);
            let res = v128_bitselect(r, v_nan, valid);
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_acos_f32(s[i]);
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `atan(x)` using A&S 4.4.49 minimax polynomial on `[0, 1]`
/// (branchless; handles `±0.0`, `±inf`, and `NaN` in SIMD).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_atan_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_one = f32x4_splat(1.0);
    let v_pio2 = f32x4_splat(core::f32::consts::FRAC_PI_2);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let a17 = f32x4_splat(0.002_866_225_7_f32);
    let a15 = f32x4_splat(-0.016_165_737_f32);
    let a13 = f32x4_splat(0.042_909_614_f32);
    let a11 = f32x4_splat(-0.075_289_64_f32);
    let a9 = f32x4_splat(0.106_562_64_f32);
    let a7 = f32x4_splat(-0.142_089_f32);
    let a5 = f32x4_splat(0.199_935_5_f32);
    let a3 = f32x4_splat(-0.333_331_46_f32);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `len == s.len()` and `i + 4 <= len`, so the 16-byte load and store at
        // `ptr.add(i)` stay within `s`. `v128_load` / `v128_store` are unaligned, `s` is
        // uniquely borrowed (`&mut`), and `simd128` is enabled at compile time by the
        // enclosing `cfg`.
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let ax = f32x4_abs(x);
            let gt1 = f32x4_gt(ax, v_one);
            let z = v128_bitselect(f32x4_div(v_one, ax), ax, gt1);
            let z2 = f32x4_mul(z, z);
            let p = f32x4_add(f32x4_mul(a17, z2), a15);
            let p = f32x4_add(f32x4_mul(p, z2), a13);
            let p = f32x4_add(f32x4_mul(p, z2), a11);
            let p = f32x4_add(f32x4_mul(p, z2), a9);
            let p = f32x4_add(f32x4_mul(p, z2), a7);
            let p = f32x4_add(f32x4_mul(p, z2), a5);
            let p = f32x4_add(f32x4_mul(p, z2), a3);
            let p = f32x4_add(f32x4_mul(p, z2), v_one);
            let r = f32x4_mul(z, p);
            let r = v128_bitselect(f32x4_sub(v_pio2, r), r, gt1);
            let res = v128_or(r, v128_and(x, v_sign_bit));
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_atan_f32(s[i]);
        i += 1;
    }
}

/// 4-wide `wasm32` `simd128` vectorized `sinh(x)` (scalar `fast_sinh_f32` fallback for `|x| > 88`
/// or `NaN`).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_sinh_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_half = f32x4_splat(0.5);
    let v_one = f32x4_splat(1.0);
    let v_max_x = f32x4_splat(88.0);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let c3 = f32x4_splat(1.0 / 6.0_f32);
    let c5 = f32x4_splat(1.0 / 120.0_f32);
    let c7 = f32x4_splat(1.0 / 5_040.0_f32);
    let c9 = f32x4_splat(1.0 / 362_880.0_f32);

    let mut chunks = s.chunks_exact_mut(4);
    for chunk in &mut chunks {
        // SAFETY: `chunk` has length 4 (16 bytes), so the unaligned 16-byte load and store
        // stay within `chunk`. Pointers are derived fresh from `chunk` and never reused
        // across any scalar fallback access to `chunk`. `simd128` is enabled at compile
        // time by the enclosing `cfg`.
        unsafe {
            let x = v128_load(chunk.as_ptr() as *const v128);
            let a = f32x4_abs(x);
            let bad = v128_or(f32x4_ne(x, x), f32x4_gt(a, v_max_x));
            if v128_any_true(bad) {
                for v in chunk.iter_mut() {
                    *v = fast_sinh_f32(*v);
                }
                continue;
            }
            let x2 = f32x4_mul(a, a);
            let p = f32x4_add(f32x4_mul(c9, x2), c7);
            let p = f32x4_add(f32x4_mul(p, x2), c5);
            let p = f32x4_add(f32x4_mul(p, x2), c3);
            let r_small = f32x4_add(a, f32x4_mul(a, f32x4_mul(x2, p)));

            let e = fast_exp_f32x4(a);
            let r_large = f32x4_mul(v_half, f32x4_sub(e, f32x4_div(v_one, e)));
            let r = v128_bitselect(r_small, r_large, f32x4_lt(a, v_one));
            let res = v128_or(r, v128_and(x, v_sign_bit));
            v128_store(chunk.as_mut_ptr() as *mut v128, res);
        }
    }
    for v in chunks.into_remainder() {
        *v = fast_sinh_f32(*v);
    }
}

/// 4-wide `wasm32` `simd128` vectorized `cosh(x)` (scalar `fast_cosh_f32` fallback for `|x| > 88`
/// or `NaN`).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_cosh_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_half = f32x4_splat(0.5);
    let v_one = f32x4_splat(1.0);
    let v_max_x = f32x4_splat(88.0);

    let mut chunks = s.chunks_exact_mut(4);
    for chunk in &mut chunks {
        // SAFETY: `chunk` has length 4 (16 bytes), so the unaligned 16-byte load and store
        // stay within `chunk`. Pointers are derived fresh from `chunk` and never reused
        // across any scalar fallback access to `chunk`. `simd128` is enabled at compile
        // time by the enclosing `cfg`.
        unsafe {
            let x = v128_load(chunk.as_ptr() as *const v128);
            let a = f32x4_abs(x);
            let bad = v128_or(f32x4_ne(x, x), f32x4_gt(a, v_max_x));
            if v128_any_true(bad) {
                for v in chunk.iter_mut() {
                    *v = fast_cosh_f32(*v);
                }
                continue;
            }
            let e = fast_exp_f32x4(a);
            let res = f32x4_mul(v_half, f32x4_add(e, f32x4_div(v_one, e)));
            v128_store(chunk.as_mut_ptr() as *mut v128, res);
        }
    }
    for v in chunks.into_remainder() {
        *v = fast_cosh_f32(*v);
    }
}

/// 4-wide `wasm32` `simd128` vectorized `tanh(x)` (100% branchless; Padé [5/4] for `|x| < 0.5`,
/// `1 - 2 / (e^(2|x|) + 1)` on `[0.5, 9.02)`, exact `±1.0` beyond, `NaN` propagated).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline]
fn eval_tanh_row_wasm(s: &mut [f32]) {
    use core::arch::wasm32::*;
    let v_half = f32x4_splat(0.5);
    let v_one = f32x4_splat(1.0);
    let v_two = f32x4_splat(2.0);
    let v_sat = f32x4_splat(9.02);
    let v_nan = f32x4_splat(f32::NAN);
    let v_sign_bit = i32x4_splat(i32::MIN);
    let v_15 = f32x4_splat(15.0);
    let v_105 = f32x4_splat(105.0);
    let v_420 = f32x4_splat(420.0);
    let v_945 = f32x4_splat(945.0);

    let len = s.len();
    let ptr = s.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `len == s.len()` and `i + 4 <= len`, so the 16-byte load and store at
        // `ptr.add(i)` stay within `s`. `v128_load` / `v128_store` are unaligned, `s` is
        // uniquely borrowed (`&mut`), and `simd128` is enabled at compile time by the
        // enclosing `cfg`.
        unsafe {
            let x = v128_load(ptr.add(i) as *const v128);
            let a = f32x4_abs(x);
            let is_nan = f32x4_ne(x, x);
            let is_sat = f32x4_ge(a, v_sat);
            let is_small = f32x4_lt(a, v_half);

            let u = f32x4_mul(a, a);
            let num = f32x4_add(f32x4_mul(f32x4_add(u, v_105), u), v_945);
            let den = f32x4_add(f32x4_mul(f32x4_add(f32x4_mul(v_15, u), v_420), u), v_945);
            let r_small = f32x4_mul(a, f32x4_div(num, den));

            let a_clamped = f32x4_pmin(a, v_sat);
            let e2 = fast_exp_f32x4(f32x4_mul(v_two, a_clamped));
            let r_mid = f32x4_sub(v_one, f32x4_div(v_two, f32x4_add(e2, v_one)));

            let r = v128_bitselect(r_small, r_mid, is_small);
            let r = v128_bitselect(v_one, r, is_sat);
            let signed = v128_or(r, v128_and(x, v_sign_bit));
            let res = v128_bitselect(v_nan, signed, is_nan);
            v128_store(ptr.add(i) as *mut v128, res);
        }
        i += 4;
    }
    while i < len {
        s[i] = fast_tanh_f32(s[i]);
        i += 1;
    }
}

macro_rules! gpu_wire_ops_with_pilots {
    (
        [ $( $variant:ident $( ( $($pat:tt)* ) )? => $id:expr ),* $(,)? ]
        $($p_variant:ident $(as $p_call:ident)?: $p_name:literal, [$($p_alias:literal),*], $p_arity:ident, $p_result_kind:ident, $p_point_plain:literal,
            $p_point_kind:ident($($p_point_arg:tt)*), $p_vm_scalar:path, $p_vm_row_kind:ident($($p_vm_row_arg:tt)*), $p_wire:literal, $p_wgsl_fn:literal, cases $p_cases:tt;)*
    ) => {
        const GPU_WIRE_OPCODE_COUNT: usize =
            0usize $( + { let _ = $id; 1usize } )* $( + { let _ = $p_wire; 1usize } )*;

        const GPU_WIRE_OPCODES_SORTED: [(&str, u32); GPU_WIRE_OPCODE_COUNT] = {
            let unsorted: [(&str, u32); GPU_WIRE_OPCODE_COUNT] = [
                $( (stringify!($variant), $id), )*
                $( (stringify!($p_variant), $p_wire), )*
            ];
            let mut out: [(&str, u32); GPU_WIRE_OPCODE_COUNT] = [("", 0); GPU_WIRE_OPCODE_COUNT];
            let mut seen: [bool; GPU_WIRE_OPCODE_COUNT] = [false; GPU_WIRE_OPCODE_COUNT];
            let mut i = 0;
            while i < GPU_WIRE_OPCODE_COUNT {
                let (name, id) = unsorted[i];
                let slot = id as usize;
                assert!(slot < GPU_WIRE_OPCODE_COUNT, "GPU wire opcode out of dense range");
                assert!(!seen[slot], "duplicate GPU wire opcode");
                seen[slot] = true;
                out[slot] = (name, id);
                i += 1;
            }
            let mut j = 0;
            while j < GPU_WIRE_OPCODE_COUNT {
                assert!(seen[j], "gap in dense GPU wire opcode table");
                j += 1;
            }
            out
        };

        impl Op {
            /// Single authoritative wire opcode number shared with GPU WGSL expression evaluators.
            ///
            /// Returns `None` only for CPU-only ops (`FloorDiv`, `IsFinite`, `IsNan`, `IsInf`, `Median`,
            /// `Std`, `Var`, `LoadStage`). Every other [`Op`] has a dense, stable wire opcode
            /// (see [`crate::wire`]).
            #[inline]
            pub const fn wire_opcode(self) -> Option<u32> {
                Some(match self {
                    $( Self::$variant $( ( $($pat)* ) )? => $id, )*
                    $( Self::$p_variant => $p_wire, )*
                    Self::FloorDiv
                    | Self::IsFinite
                    | Self::IsNan
                    | Self::IsInf
                    | Self::Median(_)
                    | Self::Std(_)
                    | Self::Var(_)
                    | Self::LoadStage(_) => return None,
                })
            }

            /// True when this opcode is supported by the GPU WGSL expression evaluator.
            #[inline]
            pub const fn gpu_supported(self) -> bool {
                self.wire_opcode().is_some()
            }
        }

        /// Every `(name, wire_opcode)` pair, in ascending wire-number order.
        pub(crate) const GPU_WIRE_OPCODES: &[(&str, u32)] = &GPU_WIRE_OPCODES_SORTED;
    };
}

macro_rules! gpu_wire_ops {
    ($( $variant:ident $( ( $($pat:tt)* ) )? => $id:expr ),* $(,)?) => {
        crate::ops::with_pilot_expr_ops!(
            gpu_wire_ops_with_pilots,
            $( $variant $( ( $($pat)* ) )? => $id, )*
        );
    };
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline(always)]
fn eval_log2_row_wasm(s: &mut [f32]) {
    eval_log_row_wasm(s, 1.0);
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline(always)]
fn eval_ln_row_wasm(s: &mut [f32]) {
    eval_log_row_wasm(s, core::f64::consts::LN_2);
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline(always)]
fn eval_log10_row_wasm(s: &mut [f32]) {
    eval_log_row_wasm(s, core::f64::consts::LOG10_2);
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline(always)]
fn eval_sin_row_wasm(s: &mut [f32]) {
    eval_sin_cos_row_wasm(s, false);
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
))]
#[inline(always)]
fn eval_cos_row_wasm(s: &mut [f32]) {
    eval_sin_cos_row_wasm(s, true);
}

gpu_wire_ops! {
    PushConst(_) => 0,
    LoadBand(_) => 1,
    Add => 2,
    Sub => 3,
    Mul => 4,
    Div => 5,
    Pow => 6,
    Neg => 7,
    Clip => 20,
    Lt => 21,
    Le => 22,
    Gt => 23,
    Ge => 24,
    Eq => 25,
    Ne => 26,
    Where => 27,
    Mod => 31,
    ModPow2(_) => 32,
    BitNot => 35,
    In(_) => 52,
}

#[cfg(not(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
)))]
use scalar32::eval_arctan2_scalar as eval_arctan2_row_scalar_f32;

macro_rules! pilot_row_arm_body {
    (Unary, Elementwise($func:path), $stack:ident, $sp:ident, $n:ident) => {{
        let s = &mut $stack[$sp - 1];
        for i in 0..$n {
            s[i] = $func(s[i]);
        }
    }};
    (Binary, Elementwise($func:path), $stack:ident, $sp:ident, $n:ident) => {{
        $sp -= 1;
        let (lo, hi) = $stack.split_at_mut($sp);
        let lhs = &mut lo[$sp - 1];
        let rhs = &hi[0];
        for i in 0..$n {
            lhs[i] = $func(lhs[i], rhs[i]);
        }
    }};
    (
        Unary,
        Specialized(wasm_simd = $wasm_fn:ident, fallback = $fallback_fn:path $(,)?),
        $stack:ident,
        $sp:ident,
        $n:ident
    ) => {{
        let s = &mut $stack[$sp - 1];
        #[cfg(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(feature = "force-scalar")
        ))]
        $wasm_fn(s);
        #[cfg(not(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(feature = "force-scalar")
        )))]
        for i in 0..$n {
            s[i] = $fallback_fn(s[i]);
        }
    }};
    (
        Binary,
        Specialized(wasm_simd = $wasm_fn:ident, fallback = $fallback_fn:path $(,)?),
        $stack:ident,
        $sp:ident,
        $n:ident
    ) => {{
        $sp -= 1;
        let (lo, hi) = $stack.split_at_mut($sp);
        let lhs = &mut lo[$sp - 1];
        let rhs = &hi[0];
        #[cfg(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(feature = "force-scalar")
        ))]
        $wasm_fn(lhs, rhs);
        #[cfg(not(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(feature = "force-scalar")
        )))]
        for i in 0..$n {
            lhs[i] = $fallback_fn(lhs[i], rhs[i]);
        }
    }};
}

macro_rules! dispatch_vm_row_inner {
    (
        [ $op:expr, $stack:ident, $sp:ident, $n:ident, { $($rest:tt)* } ]
        $($variant:ident $(as $call:ident)?: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        match $op {
            $(
                Op::$variant => pilot_row_arm_body!(
                    $arity,
                    $vm_row_kind($($vm_row_arg)*),
                    $stack,
                    $sp,
                    $n
                ),
            )*
            $($rest)*
        }
    };
}

macro_rules! dispatch_vm_row {
    ($op:expr, $stack:ident, $sp:ident, $n:ident, { $($rest:tt)* }) => {
        crate::ops::with_pilot_expr_ops!(
            dispatch_vm_row_inner,
            $op, $stack, $sp, $n, { $($rest)* }
        )
    };
}

macro_rules! define_pilot_vm_lowering {
    (
        $($variant:ident $(as $call:ident)?: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        /// Map a resolved pointwise `TileF32` function call to its VM [`Op`].
        /// Returns `None` for spatial neighborhood operators and `PointF64`-only calls.
        pub(crate) const fn pointwise_op(call: ResolvedCall) -> Option<Op> {
            Some(match call {
                ResolvedCall::IsFinite => Op::IsFinite,
                ResolvedCall::IsNan => Op::IsNan,
                ResolvedCall::IsInf => Op::IsInf,
                ResolvedCall::Clip => Op::Clip,
                ResolvedCall::Where => Op::Where,
                ResolvedCall::In(n) => Op::In(n),
                ResolvedCall::Median(n) => Op::Median(n),
                ResolvedCall::Std(n) => Op::Std(n),
                ResolvedCall::Var(n) => Op::Var(n),
                ResolvedCall::FocalMax
                | ResolvedCall::FocalMin
                | ResolvedCall::FocalMean
                | ResolvedCall::FocalStd
                | ResolvedCall::Dx
                | ResolvedCall::Dy
                | ResolvedCall::Grad
                | ResolvedCall::Hypot
                | ResolvedCall::Fmod
                | ResolvedCall::Arcsinh
                | ResolvedCall::Arccosh
                | ResolvedCall::Arctanh
                | ResolvedCall::Real
                | ResolvedCall::OnesLike => return None,
                $( crate::ast::resolved_call!($variant $(as $call)?) => Op::$variant, )*
            })
        }

        const fn pilot_stack_pop_delta(op: Op) -> Option<usize> {
            match op {
                $( Op::$variant => Some(crate::ops::pilot_arity_count!($arity) - 1), )*
                _ => None,
            }
        }
    };
}

crate::ops::with_pilot_expr_ops!(define_pilot_vm_lowering);

/// Maximum operand stack depth enforced by both the CPU and GPU WGSL VMs.
pub(crate) const MAX_VM_STACK: usize = 32;
const MAX_STAGES: usize = 64;

/// `(pops, pushes)` stack effect of one opcode.
fn op_stack_effect(op: Op) -> (usize, usize) {
    if let Some(pop_delta) = pilot_stack_pop_delta(op) {
        return (pop_delta + 1, 1);
    }
    match op {
        Op::PushConst(_) | Op::LoadBand(_) | Op::LoadStage(_) => (0, 1),
        Op::Add
        | Op::Sub
        | Op::Mul
        | Op::Div
        | Op::FloorDiv
        | Op::Mod
        | Op::Pow
        | Op::Lt
        | Op::Le
        | Op::Gt
        | Op::Ge
        | Op::Eq
        | Op::Ne => (2, 1),
        Op::Clip | Op::Where => (3, 1),
        Op::In(n) => (n.usize() + 1, 1),
        Op::Median(n) | Op::Std(n) | Op::Var(n) => (n.usize(), 1),
        // Remaining ops are unary (in-place on the stack top).
        _ => (1, 1),
    }
}

/// Validate VM bytecode and return its peak stack depth.
///
/// Checks that every opcode has enough operands (no stack underflow), that the stack never
/// exceeds [`MAX_VM_STACK`], that `LoadBand` slots are `< n_bands` and `LoadStage` indices are
/// `< n_stages`, and that exactly one value remains.
fn validate_ops(ops: &[Op], n_bands: usize, n_stages: usize) -> Result<u8, CompileError> {
    let mut max_depth = 0usize;
    let mut depth = 0usize;
    for (pc, &op) in ops.iter().enumerate() {
        match op {
            Op::LoadBand(slot) if usize::from(slot) >= n_bands => {
                return Err(CompileError::bytecode(format!(
                    "op {pc}: LoadBand({slot}) out of range ({n_bands} bands)"
                )));
            }
            Op::LoadStage(idx) if usize::from(idx) >= n_stages => {
                return Err(CompileError::bytecode(format!(
                    "op {pc}: LoadStage({idx}) out of range ({n_stages} available stages)"
                )));
            }
            _ => {}
        }
        let (pops, pushes) = op_stack_effect(op);
        depth = depth
            .checked_sub(pops)
            .ok_or_else(|| CompileError::bytecode(format!("op {pc}: stack underflow at {op:?}")))?
            + pushes;
        max_depth = max_depth.max(depth);
        if max_depth > MAX_VM_STACK {
            return Err(CompileError::limit(
                Limit::StackDepth,
                max_depth,
                MAX_VM_STACK,
            ));
        }
    }
    if depth != 1 {
        return Err(CompileError::bytecode(format!(
            "bytecode must leave exactly one value on the stack (leaves {depth})"
        )));
    }
    Ok(max_depth as u8)
}

/// Maximum aggregate retained byte capacity for thread-local `STAGE_SCRATCH` across all stage
/// planes, `in_buf`, `row_stack`, and the outer `stage_planes` vector (8 MiB). Keeps typical
/// `256×256` and `512×512` multi-stage focal evaluations zero-allocation while releasing
/// oversized buffers from large focal requests on exit.
const MAX_STAGE_SCRATCH_BYTES: usize = 8 * 1024 * 1024;

struct StageEvalScratch {
    stage_planes: Vec<Vec<f32>>,
    in_buf: Vec<f32>,
    row_stack: Vec<[f32; 64]>,
}

impl Default for StageEvalScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl StageEvalScratch {
    fn new() -> Self {
        Self {
            stage_planes: Vec::new(),
            in_buf: Vec::new(),
            row_stack: Vec::new(),
        }
    }

    fn retained_bytes(&self) -> usize {
        let planes_bytes: usize = self
            .stage_planes
            .iter()
            .map(|p| p.capacity() * std::mem::size_of::<f32>())
            .sum();
        planes_bytes
            + self.stage_planes.capacity() * std::mem::size_of::<Vec<f32>>()
            + self.in_buf.capacity() * std::mem::size_of::<f32>()
            + self.row_stack.capacity() * std::mem::size_of::<[f32; 64]>()
    }

    fn release(&mut self) {
        self.stage_planes = Vec::new();
        self.in_buf = Vec::new();
        self.row_stack = Vec::new();
    }

    fn trim_to_budget(&mut self) {
        if self.retained_bytes() > MAX_STAGE_SCRATCH_BYTES {
            self.release();
        }
    }
}

/// Caller-owned reusable scratch buffers for plane evaluation.
///
/// Pass a `&mut PlaneScratch` to [`Program::eval_plane_with_scratch`],
/// [`PointwiseProgram::eval_plane_with_scratch`], [`SpatialProgram::eval_plane_with_scratch`],
/// or [`SpatialOp::eval_with_scratch`] to avoid thread-local scratch pools, keep deterministic
/// memory ownership across worker pools, and allow reentrant evaluation.
///
/// ```
/// use rastermath::{PlaneScratch, Program};
///
/// let prog = Program::compile("focal_mean(b1, 1)").unwrap();
/// let mut scratch = PlaneScratch::new();
/// let padded = [2.0f32; 16];
/// let mut out = [0.0f32; 4];
/// prog.eval_plane_with_scratch(&[&padded], 4, 4, &mut scratch, &mut out).unwrap();
/// assert_eq!(out, [2.0; 4]);
/// assert!(scratch.retained_bytes() > 0);
/// scratch.clear();
/// assert_eq!(scratch.retained_bytes(), 0);
/// ```
#[derive(Default)]
pub struct PlaneScratch {
    stage: StageEvalScratch,
    pub(crate) focal: crate::focal::FocalScratch,
}

impl std::fmt::Debug for PlaneScratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlaneScratch")
            .field("retained_bytes", &self.retained_bytes())
            .finish()
    }
}

impl PlaneScratch {
    /// An empty scratch; buffers grow on demand to the largest plane evaluated with it.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Total heap bytes currently retained across all internal stage and focal scratch buffers.
    #[inline]
    pub fn retained_bytes(&self) -> usize {
        self.stage.retained_bytes() + self.focal.retained_bytes()
    }

    /// Release all retained scratch allocations back to the allocator.
    #[inline]
    pub fn clear(&mut self) {
        self.stage.release();
        self.focal.release();
    }
}

struct StageScratchGuard<'a>(std::cell::RefMut<'a, StageEvalScratch>);

impl Drop for StageScratchGuard<'_> {
    fn drop(&mut self) {
        self.0.trim_to_budget();
    }
}

thread_local! {
    static STAGE_SCRATCH: RefCell<StageEvalScratch> = RefCell::new(StageEvalScratch::new());
}

/// A 1-based input band number (`b1` is `Band::new(1)`).
///
/// ```
/// use rastermath::Band;
///
/// let b3 = Band::new(3).unwrap();
/// assert_eq!((b3.number(), b3.index0()), (3, 2));
/// assert_eq!(b3.to_string(), "b3");
/// assert!(Band::new(0).is_none());
/// ```
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Band(NonZeroU16);

impl Band {
    /// Band `n`, or `None` for `0` (bands are 1-based).
    #[inline]
    pub const fn new(n: u16) -> Option<Self> {
        match NonZeroU16::new(n) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// The 1-based band number.
    #[inline]
    pub const fn number(self) -> u16 {
        self.0.get()
    }

    /// The 0-based index (`number() - 1`).
    #[inline]
    pub const fn index0(self) -> usize {
        self.0.get() as usize - 1
    }

    /// Zero-cost view of a slice of [`Band`]s as 1-based `u16` band numbers.
    ///
    /// Both `Band` and `NonZeroU16` are `#[repr(transparent)]` over `u16`, so this
    /// reinterprets the slice in place without allocating or copying.
    ///
    /// ```
    /// use rastermath::{Band, PointwiseProgram};
    ///
    /// let prog = PointwiseProgram::compile("b1 + b3").unwrap();
    /// assert_eq!(Band::as_u16_slice(prog.bands()), &[1, 3]);
    /// ```
    #[inline]
    pub const fn as_u16_slice(bands: &[Self]) -> &[u16] {
        // SAFETY: `Band` is `#[repr(transparent)]` over `NonZeroU16`, which is
        // `#[repr(transparent)]` over `u16` with identical size, alignment, and value
        // representation for every valid `Band`. The returned slice borrows `bands` with
        // the same lifetime and length.
        unsafe { std::slice::from_raw_parts(bands.as_ptr().cast::<u16>(), bands.len()) }
    }
}

impl std::fmt::Display for Band {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "b{}", self.0)
    }
}

impl From<Band> for u16 {
    #[inline]
    fn from(b: Band) -> Self {
        b.number()
    }
}

impl TryFrom<u16> for Band {
    type Error = CompileError;

    #[inline]
    fn try_from(n: u16) -> Result<Self, Self::Error> {
        Self::new(n).ok_or_else(|| {
            CompileError::new(
                CompileErrorKind::InvalidArgument,
                "band number must be >= 1 (bands are 1-based)",
            )
        })
    }
}

impl FromStr for Band {
    type Err = CompileError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let invalid = || {
            CompileError::new(
                CompileErrorKind::UnknownIdentifier,
                format!("invalid band identifier '{s}' (expected b1, b2, ...)"),
            )
        };
        let rest = s.strip_prefix(['b', 'B']).ok_or_else(invalid)?;
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid());
        }
        let n = rest.parse::<u16>().map_err(|_| invalid())?;
        Self::new(n).ok_or_else(|| {
            CompileError::new(
                CompileErrorKind::UnknownIdentifier,
                format!("invalid band identifier '{s}': bands are 1-based (b1, b2, ...)"),
            )
        })
    }
}

/// Exact compile limits for [`Program::compile_with`].
///
/// Both limits are enforced as given; neither is raised to a floor.
///
/// ```
/// use rastermath::{CompileErrorKind, CompileOptions, Limit, Program};
///
/// let opts = CompileOptions::default().max_ops(2);
/// let err = Program::compile_with("b1 + b2", &opts).unwrap_err();
/// assert!(matches!(
///     err.kind(),
///     CompileErrorKind::LimitExceeded { what: Limit::Ops, got: 3, max: 2 }
/// ));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileOptions {
    max_ops: usize,
    max_source_bytes: usize,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl CompileOptions {
    /// Default op budget across the root expression and every spatial stage.
    pub const DEFAULT_MAX_OPS: usize = 256;
    /// Default source length in bytes.
    pub const DEFAULT_MAX_SOURCE_BYTES: usize = 4096;

    /// The defaults: [`Self::DEFAULT_MAX_OPS`] ops and [`Self::DEFAULT_MAX_SOURCE_BYTES`] bytes.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_ops: Self::DEFAULT_MAX_OPS,
            max_source_bytes: Self::DEFAULT_MAX_SOURCE_BYTES,
        }
    }

    /// The most ops a program may compile to, counting the root and every spatial stage.
    #[inline]
    #[must_use]
    pub const fn max_ops(mut self, n: usize) -> Self {
        self.max_ops = n;
        self
    }

    /// The longest source accepted, in bytes.
    #[inline]
    #[must_use]
    pub const fn max_source_bytes(mut self, n: usize) -> Self {
        self.max_source_bytes = n;
        self
    }

    /// The configured op limit across the root expression and every spatial stage.
    #[inline]
    pub const fn max_ops_limit(&self) -> usize {
        self.max_ops
    }

    /// The configured source length limit, in bytes.
    #[inline]
    pub const fn max_source_bytes_limit(&self) -> usize {
        self.max_source_bytes
    }
}

/// One spatial stage of a [`SpatialProgram`]: a spatial operator over the plane produced by
/// `input_ops`.
#[derive(Debug, Clone, PartialEq)]
struct Stage {
    op: SpatialOp,
    /// Bytecode producing the stage input plane.
    input_ops: Vec<Op>,
    /// Peak VM stack depth of `input_ops`.
    input_depth: u8,
    /// Halo (pixels) this stage must produce around the output domain for downstream stages.
    out_halo: u8,
}

/// A compiled band-math expression.
///
/// A point-wise expression (`(b2 - b1) / (b2 + b1)`) compiles to [`Program::Pointwise`]; one
/// with focal or gradient operators (`focal_mean(b1, 2) - b1`) to [`Program::Spatial`].
///
/// ```
/// use rastermath::Program;
///
/// let prog: Program = "(b2 - b1) / (b2 + b1)".parse().unwrap();
/// assert_eq!(prog.halo(), 0);
/// let ndvi = prog.as_pointwise().unwrap();
/// assert!((ndvi.eval(&[0.1, 0.5]) - 2.0 / 3.0).abs() < 1e-6);
///
/// let smooth = Program::compile("focal_mean(b1, 2)").unwrap();
/// assert!(smooth.is_spatial());
/// assert_eq!(smooth.halo(), 2);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum Program {
    /// No spatial operators: evaluable per pixel and per row.
    Pointwise(PointwiseProgram),
    /// At least one spatial operator: evaluable over padded planes only.
    Spatial(SpatialProgram),
}

impl From<PointwiseProgram> for Program {
    #[inline]
    fn from(p: PointwiseProgram) -> Self {
        Self::Pointwise(p)
    }
}

impl From<SpatialProgram> for Program {
    #[inline]
    fn from(s: SpatialProgram) -> Self {
        Self::Spatial(s)
    }
}

impl FromStr for Program {
    type Err = CompileError;

    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::compile(s)
    }
}

impl FromStr for PointwiseProgram {
    type Err = CompileError;

    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::compile(s)
    }
}

/// A validated point-wise program: flat bytecode over a list of bands.
///
/// Built by [`PointwiseProgram::compile`], [`Program::into_pointwise`] or, for hand-built
/// bytecode, [`PointwiseProgram::from_ops`].
#[derive(Debug, Clone, PartialEq)]
pub struct PointwiseProgram {
    plan: Option<fused::Plan>,
    ops: Vec<Op>,
    bands: Vec<Band>,
    depth: u8,
}

/// A validated spatial program: a DAG of spatial stages feeding root bytecode.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialProgram {
    ops: Vec<Op>,
    bands: Vec<Band>,
    depth: u8,
    /// Topological order; never empty.
    stages: Vec<Stage>,
    /// Total halo, `1..=Program::MAX_HALO`.
    halo: u8,
}

/// Reusable stack for [`PointwiseProgram::eval_row`], so rows don't re-zero a stack each call.
#[derive(Debug, Clone, Default)]
pub struct RowScratch<const N: usize>(Vec<[f32; N]>);

impl<const N: usize> RowScratch<N> {
    /// An empty scratch; it grows to the deepest program it is used with.
    #[inline]
    pub const fn new() -> Self {
        Self(Vec::new())
    }
}

/// Whether `op` maps every `NaN` input to a `NaN` output.
fn ops_nan_strict(ops: &[Op]) -> bool {
    ops.iter().enumerate().all(|(i, op)| match op {
        Op::Where | Op::IsNan | Op::IsFinite | Op::IsInf | Op::In(_) => false,
        // A dynamic exponent can be zero even when its base is nodata.
        Op::Pow => matches!(&ops[..i],
            [.., Op::PushConst(c)] | [.., Op::PushConst(c), Op::Neg] if *c != 0.0),
        _ => true,
    })
}

impl Program {
    /// Near-zero denominator guard for `/` and `%`: tile rendering (CPU and WGSL) maps `|d| < DIV_EPSILON`
    /// to `NaN` (a transparent / nodata pixel).
    pub const DIV_EPSILON: f32 = DIV_EPSILON;

    /// Maximum total spatial halo (and focal radius), in pixels.
    pub const MAX_HALO: usize = 32;

    /// Parse and compile a tile-dialect expression with [`CompileOptions::default`].
    pub fn compile(src: &str) -> Result<Self, CompileError> {
        Self::compile_with(src, &CompileOptions::default())
    }

    /// Parse and compile a tile-dialect expression with exact limits.
    pub fn compile_with(src: &str, opts: &CompileOptions) -> Result<Self, CompileError> {
        compile_impl(src, opts, true, &HashMap::new())
    }

    /// Compile an expression whose bands are written by name.
    ///
    /// Names bind **by declaration order**: `names[i]` is an alias for `b(i + 1)`, so
    /// `["red", "nir"]` makes `red` mean `b1` and `nir` mean `b2`. Order matters; the
    /// literal `bN` spelling still works alongside the names (`b2` is `nir` above).
    ///
    /// Aliases are resolved while lowering, so the result is identical (bytecode,
    /// [`bands`](Self::bands), wire IR) to compiling the same expression written with `bN`.
    /// Names are ASCII case-insensitive like `bN`, and the literal `bN` spelling stays valid
    /// alongside them. Declared names that the expression never mentions are fine.
    ///
    /// Each name must be an identifier (`[A-Za-z_][A-Za-z0-9_]*`), unique, and not `nan`,
    /// a function name, or band-shaped (`b` followed by digits); otherwise the error is
    /// [`CompileErrorKind::InvalidBandName`] with no span (the name is not in `src`).
    ///
    /// ```
    /// use rastermath::Program;
    ///
    /// let named = Program::compile_named("(nir - red) / (nir + red)", ["red", "nir"]).unwrap();
    /// let plain = Program::compile("(b2 - b1) / (b2 + b1)").unwrap();
    /// assert_eq!(named, plain);
    /// ```
    pub fn compile_named<S: AsRef<str>>(
        src: &str,
        names: impl IntoIterator<Item = S>,
    ) -> Result<Self, CompileError> {
        Self::compile_named_with(src, names, &CompileOptions::default())
    }

    /// [`compile_named`](Self::compile_named) with exact limits.
    pub fn compile_named_with<S: AsRef<str>>(
        src: &str,
        names: impl IntoIterator<Item = S>,
        opts: &CompileOptions,
    ) -> Result<Self, CompileError> {
        let aliases = validate_aliases(names.into_iter().map(|n| n.as_ref().to_owned()))?;
        compile_impl(src, opts, true, &aliases)
    }

    /// Unique input bands in slot order: `LoadBand(i)` reads `bands()[i]`.
    ///
    /// Programs produced by [`compile`](Self::compile) / [`compile_with`](Self::compile_with)
    /// sort `bands()` ascending by band number, so contiguous `b1..=bN` expressions match
    /// `[b1, b2, ...]` directly.
    #[inline]
    pub fn bands(&self) -> &[Band] {
        match self {
            Self::Pointwise(p) => &p.bands,
            Self::Spatial(s) => &s.bands,
        }
    }

    /// Borrow the underlying [`PointwiseProgram`], if this program is point-wise.
    #[inline]
    pub const fn as_pointwise(&self) -> Option<&PointwiseProgram> {
        match self {
            Self::Pointwise(p) => Some(p),
            Self::Spatial(_) => None,
        }
    }

    /// Borrow the underlying [`SpatialProgram`], if this program uses spatial operators.
    #[inline]
    pub const fn as_spatial(&self) -> Option<&SpatialProgram> {
        match self {
            Self::Pointwise(_) => None,
            Self::Spatial(s) => Some(s),
        }
    }

    /// Whether this program uses any spatial (neighbourhood) operators.
    #[inline]
    pub const fn is_spatial(&self) -> bool {
        matches!(self, Self::Spatial(_))
    }

    /// Border (pixels) the input planes need on every side of the output; `0` for point-wise.
    #[inline]
    pub fn halo(&self) -> usize {
        match self {
            Self::Pointwise(_) => 0,
            Self::Spatial(s) => s.halo(),
        }
    }

    /// Output interior size for a `padded` input plane, or [`EvalError::PlaneTooSmall`].
    #[inline]
    pub fn output_size(&self, padded: PlaneSize) -> Result<PlaneSize, EvalError> {
        let halo = self.halo();
        padded.unpad(halo).ok_or(EvalError::PlaneTooSmall {
            width: padded.width,
            height: padded.height,
            halo,
        })
    }

    /// Required padded input size for an `output` interior plane, or
    /// [`EvalError::DimensionOverflow`].
    #[inline]
    pub fn padded_size(&self, output: PlaneSize) -> Result<PlaneSize, EvalError> {
        output.pad(self.halo()).ok_or(EvalError::DimensionOverflow)
    }

    /// Compiled op count across the root expression and every spatial stage.
    #[inline]
    pub fn op_count(&self) -> usize {
        match self {
            Self::Pointwise(p) => p.ops.len(),
            Self::Spatial(s) => s.op_count(),
        }
    }

    /// Whether any `NaN` input pixel gives a `NaN` output pixel.
    ///
    /// Conservatively false for powers without a known nonzero literal exponent
    /// (`NaN ** 0` is one), and for `where`, `in`, `isnan`, `isfinite`,
    /// `isinf`, or a NaN-ignoring window (`focal_max`, `focal_min`, `focal_mean`,
    /// `focal_std`), or when a declared band is never loaded. A program with no bands
    /// (a constant) is vacuously NaN-strict. Callers may pre-mask nodata only for NaN-strict
    /// programs.
    ///
    /// ```
    /// use rastermath::Program;
    ///
    /// assert!(Program::compile("b1 * 2").unwrap().nan_strict());
    /// assert!(!Program::compile("where(isnan(b1), 0, b1)").unwrap().nan_strict());
    /// assert!(!Program::compile("focal_max(b1, 1)").unwrap().nan_strict());
    /// assert!(Program::compile("grad(b1)").unwrap().nan_strict());
    /// ```
    pub fn nan_strict(&self) -> bool {
        if self.bands().is_empty() {
            return true;
        }
        // A declared band the bytecode never loads cannot propagate its NaN.
        // Sized by `bands()` (not a fixed-width bitmask); slots are range-checked by
        // `validate_ops`.
        let mut loaded = vec![false; self.bands().len()];
        let stage_ops: &[Stage] = match self {
            Self::Pointwise(_) => &[],
            Self::Spatial(s) => &s.stages,
        };
        let root_ops = match self {
            Self::Pointwise(p) => &p.ops,
            Self::Spatial(s) => &s.ops,
        };
        for op in root_ops
            .iter()
            .chain(stage_ops.iter().flat_map(|st| st.input_ops.iter()))
        {
            if let Op::LoadBand(slot) = *op {
                loaded[usize::from(slot)] = true;
            }
        }
        if !loaded.iter().all(|&l| l) {
            return false;
        }
        match self {
            Self::Pointwise(p) => ops_nan_strict(&p.ops),
            Self::Spatial(s) => {
                ops_nan_strict(&s.ops)
                    && s.stages.iter().all(|st| {
                        matches!(st.op, SpatialOp::Gradient(_)) && ops_nan_strict(&st.input_ops)
                    })
            }
        }
    }

    /// Whether `f` holds for any op of the root expression or of any spatial stage.
    pub fn any_op(&self, f: impl Fn(&Op) -> bool) -> bool {
        match self {
            Self::Pointwise(p) => p.ops.iter().any(f),
            Self::Spatial(s) => {
                s.ops.iter().any(&f) || s.stages.iter().any(|st| st.input_ops.iter().any(&f))
            }
        }
    }

    /// Evaluate over padded `padded_w x padded_h` band planes (one per [`bands`](Self::bands)
    /// entry, in slot order), writing the `(padded_w - 2*halo) x (padded_h - 2*halo)`
    /// interior into `out`.
    ///
    /// Every size is checked before any data is touched.
    pub fn eval_plane(
        &self,
        bands: &[&[f32]],
        padded_w: usize,
        padded_h: usize,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        match self {
            Self::Pointwise(p) => p.eval_plane(bands, padded_w, padded_h, out),
            Self::Spatial(s) => s.eval_plane(bands, padded_w, padded_h, out),
        }
    }

    /// Like [`Self::eval_plane`], using caller-owned [`PlaneScratch`] instead of thread-local
    /// scratch buffers.
    pub fn eval_plane_with_scratch(
        &self,
        bands: &[&[f32]],
        padded_w: usize,
        padded_h: usize,
        scratch: &mut PlaneScratch,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        match self {
            Self::Pointwise(p) => {
                p.eval_plane_with_scratch(bands, padded_w, padded_h, scratch, out)
            }
            Self::Spatial(s) => s.eval_plane_with_scratch(bands, padded_w, padded_h, scratch, out),
        }
    }

    /// Evaluate over a padded `size` plane, asking `plane` for each band the program reads
    /// (in [`bands`](Self::bands) order, once each), so callers need not build a slot-ordered
    /// slice or pad it with unused bands. Returns the interior size written to `out`
    /// (`size` shrunk by the halo on every side).
    ///
    /// A band `plane` returns `None` for is [`EvalError::MissingBand`]; every other size is
    /// checked as in [`eval_plane_with_scratch`](Self::eval_plane_with_scratch).
    ///
    /// ```
    /// use rastermath::{Band, PlaneScratch, PlaneSize, Program};
    ///
    /// let prog = Program::compile("b8 - b4").unwrap();
    /// let (b4, b8) = ([1.0f32, 2.0], [4.0f32, 8.0]);
    /// let mut out = [0.0f32; 2];
    /// let size = prog
    ///     .eval_plane_from(
    ///         PlaneSize::new(2, 1),
    ///         |b: Band| match b.number() {
    ///             4 => Some(&b4[..]),
    ///             8 => Some(&b8[..]),
    ///             _ => None,
    ///         },
    ///         &mut PlaneScratch::default(),
    ///         &mut out,
    ///     )
    ///     .unwrap();
    /// assert_eq!(size, PlaneSize::new(2, 1));
    /// assert_eq!(out, [3.0, 6.0]);
    /// ```
    pub fn eval_plane_from<'a>(
        &self,
        size: PlaneSize,
        mut plane: impl FnMut(Band) -> Option<&'a [f32]>,
        scratch: &mut PlaneScratch,
        out: &mut [f32],
    ) -> Result<PlaneSize, EvalError> {
        let mut slot_planes: [&[f32]; MAX_EXPR_BANDS] = [&[]; MAX_EXPR_BANDS];
        let bands = self.bands();
        for (dst, &band) in slot_planes.iter_mut().zip(bands) {
            *dst = plane(band).ok_or(EvalError::MissingBand(band))?;
        }
        self.eval_plane_with_scratch(
            &slot_planes[..bands.len()],
            size.width,
            size.height,
            scratch,
            out,
        )?;
        self.output_size(size)
    }

    /// Evaluate over padded `padded_w x padded_h` band planes indexed by **1-based band number**
    /// (`b1 -> bands_1based[0]`), remapping onto the stack without heap allocation.
    ///
    /// Extra trailing bands in `bands_1based` are ignored; missing referenced bands return
    /// [`EvalError::BandCount`].
    pub fn eval_plane_by_band_number(
        &self,
        bands_1based: &[&[f32]],
        padded_w: usize,
        padded_h: usize,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let mut slot_planes: [&[f32]; MAX_EXPR_BANDS] = [&[]; MAX_EXPR_BANDS];
        let slots = remap_bands_1based(self.bands(), bands_1based, &mut slot_planes)?;
        self.eval_plane(slots, padded_w, padded_h, out)
    }

    /// Like [`Self::eval_plane_by_band_number`], using caller-owned [`PlaneScratch`].
    pub fn eval_plane_by_band_number_with_scratch(
        &self,
        bands_1based: &[&[f32]],
        padded_w: usize,
        padded_h: usize,
        scratch: &mut PlaneScratch,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let mut slot_planes: [&[f32]; MAX_EXPR_BANDS] = [&[]; MAX_EXPR_BANDS];
        let slots = remap_bands_1based(self.bands(), bands_1based, &mut slot_planes)?;
        self.eval_plane_with_scratch(slots, padded_w, padded_h, scratch, out)
    }

    /// The point-wise program, or [`CompileErrorKind::SpatialNotAllowed`] naming the first
    /// spatial operator.
    pub fn into_pointwise(self) -> Result<PointwiseProgram, CompileError> {
        match self {
            Self::Pointwise(p) => Ok(p),
            Self::Spatial(s) => Err(spatial_not_allowed(s.stages[0].op.name())),
        }
    }
}

fn spatial_not_allowed(op: &'static str) -> CompileError {
    CompileError::new(
        CompileErrorKind::SpatialNotAllowed { op },
        format!(
            "spatial operator '{op}' needs a 2D neighbourhood and cannot be evaluated per pixel"
        ),
    )
}

/// Remap 1-based band slices into slot order on the stack without allocating.
fn remap_bands_1based<'a, 'b>(
    program_bands: &[Band],
    bands_1based: &[&'a [f32]],
    dst: &'b mut [&'a [f32]; MAX_EXPR_BANDS],
) -> Result<&'b [&'a [f32]], EvalError> {
    let needed = program_bands
        .iter()
        .map(|b| usize::from(b.number()))
        .max()
        .unwrap_or(0);
    if bands_1based.len() < needed {
        return Err(EvalError::BandCount {
            expected: needed,
            got: bands_1based.len(),
        });
    }
    let count = program_bands.len();
    for (slot_dst, band) in dst[..count].iter_mut().zip(program_bands) {
        *slot_dst = bands_1based[band.index0()];
    }
    Ok(&dst[..count])
}

/// Check plane sizes for a program with `program_bands` and `halo`; returns the output size.
fn check_plane(
    program_bands: &[Band],
    halo: usize,
    bands: &[&[f32]],
    padded_w: usize,
    padded_h: usize,
    out: &[f32],
) -> Result<(usize, usize), EvalError> {
    let n_bands = program_bands.len();
    if bands.len() != n_bands {
        return Err(EvalError::BandCount {
            expected: n_bands,
            got: bands.len(),
        });
    }
    if padded_w < 2 * halo || padded_h < 2 * halo {
        return Err(EvalError::PlaneTooSmall {
            width: padded_w,
            height: padded_h,
            halo,
        });
    }
    let out_w = padded_w - 2 * halo;
    let out_h = padded_h - 2 * halo;
    if out_w == 0 || out_h == 0 {
        return Ok((out_w, out_h));
    }
    let out_len = out_w
        .checked_mul(out_h)
        .ok_or(EvalError::DimensionOverflow)?;
    let full_len = padded_w
        .checked_mul(padded_h)
        .ok_or(EvalError::DimensionOverflow)?;
    if out.len() < out_len {
        return Err(EvalError::BufferLen {
            role: BufferRole::Output,
            needed: out_len,
            got: out.len(),
        });
    }
    if let Some((slot, short)) = bands.iter().enumerate().find(|(_, b)| b.len() < full_len) {
        return Err(EvalError::BufferLen {
            role: BufferRole::Input {
                slot,
                band: Some(program_bands[slot]),
            },
            needed: full_len,
            got: short.len(),
        });
    }
    Ok((out_w, out_h))
}

impl PointwiseProgram {
    /// Parse and compile a point-wise tile-dialect expression with
    /// [`CompileOptions::default`]; a spatial operator is
    /// [`CompileErrorKind::SpatialNotAllowed`].
    ///
    /// ```
    /// use rastermath::{CompileErrorKind, PointwiseProgram};
    ///
    /// let err = PointwiseProgram::compile("b1 - focal_mean(b1, 3)").unwrap_err();
    /// assert!(matches!(err.kind(), CompileErrorKind::SpatialNotAllowed { op: "focal_mean" }));
    /// assert_eq!(err.span(), Some(5..15));
    /// ```
    pub fn compile(src: &str) -> Result<Self, CompileError> {
        Self::compile_with(src, &CompileOptions::default())
    }

    /// Parse and compile a point-wise tile-dialect expression with exact limits.
    pub fn compile_with(src: &str, opts: &CompileOptions) -> Result<Self, CompileError> {
        match compile_impl(src, opts, false, &HashMap::new())? {
            Program::Pointwise(p) => Ok(p),
            Program::Spatial(s) => Err(spatial_not_allowed(s.stages[0].op.name())),
        }
    }

    /// Validate hand-built bytecode over `bands` (slot `i` reads `bands[i]`).
    ///
    /// Rejects stack underflow, a peak stack depth over 32, a `LoadBand` slot past `bands`,
    /// any `LoadStage`, a final stack depth other than one, duplicate bands, and more than
    /// [`MAX_EXPR_BANDS`](crate::MAX_EXPR_BANDS) bands. The stack depth is computed.
    ///
    /// ```
    /// use rastermath::{Band, PointwiseProgram, wire::Op};
    ///
    /// let b1 = Band::new(1).unwrap();
    /// let neg = PointwiseProgram::from_ops(vec![Op::LoadBand(0), Op::Neg], vec![b1]).unwrap();
    /// assert_eq!(neg.eval(&[2.0]), -2.0);
    ///
    /// // `Add` needs two operands.
    /// assert!(PointwiseProgram::from_ops(vec![Op::LoadBand(0), Op::Add], vec![b1]).is_err());
    /// ```
    pub fn from_ops(ops: Vec<Op>, bands: Vec<Band>) -> Result<Self, CompileError> {
        if bands.len() > MAX_EXPR_BANDS {
            return Err(CompileError::limit(
                Limit::Bands,
                bands.len(),
                MAX_EXPR_BANDS,
            ));
        }
        for (i, b) in bands.iter().enumerate() {
            if bands[..i].contains(b) {
                return Err(CompileError::bytecode(format!("band {b} is listed twice")));
            }
        }
        if let Some(pc) = ops.iter().position(|op| matches!(op, Op::LoadStage(_))) {
            return Err(CompileError::bytecode(format!(
                "op {pc}: LoadStage in a point-wise program"
            )));
        }
        let depth = validate_ops(&ops, bands.len(), 0)?;
        Ok(Self {
            plan: fused::Plan::recognize(&ops),
            ops,
            bands,
            depth,
        })
    }

    /// The bytecode.
    #[inline]
    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    /// Unique input bands in slot order: `LoadBand(i)` reads `bands()[i]`.
    ///
    /// Programs compiled from source sort `bands()` ascending by band number.
    #[inline]
    pub fn bands(&self) -> &[Band] {
        &self.bands
    }

    /// Evaluate one pixel from its band values in **slot order** (`slots[i]` is the value of
    /// `bands()[i]`).
    ///
    /// Compiled programs sort `bands()` ascending, so for contiguous `b1..=bN` expressions
    /// `[b1, b2, ...]` matches slot order directly. For sparse expressions (e.g. `b4 - b1`) or
    /// when passing a full multi-band stack, use [`Self::eval_by_band_number`].
    ///
    /// # Panics
    ///
    /// If `slots.len() != self.bands().len()`.
    #[inline(always)]
    pub fn eval(&self, slots: &[f32]) -> f32 {
        assert_eq!(
            slots.len(),
            self.bands.len(),
            "PointwiseProgram::eval: one value per band slot"
        );
        eval_ops_scalar(&self.ops, |slot| slots[usize::from(slot)], |_| f32::NAN)
    }

    /// [`Self::eval`] in `f64`, for wide raster values.
    ///
    /// # Panics
    ///
    /// If `slots.len() != self.bands().len()`.
    #[inline]
    pub fn eval_f64(&self, slots: &[f64]) -> f64 {
        assert_eq!(
            slots.len(),
            self.bands.len(),
            "PointwiseProgram::eval_f64: one value per band slot"
        );
        scalar64::eval_ops_scalar(&self.ops, |slot| slots[usize::from(slot)], |_| f64::NAN)
    }

    /// Evaluate one pixel from values indexed by **1-based band number**
    /// (`b1 -> bands_1based[0]`). A band past the end of the slice is nodata (`NaN`).
    ///
    /// ```
    /// use rastermath::PointwiseProgram;
    ///
    /// let prog = PointwiseProgram::compile("(b2 - b1) / (b2 + b1)").unwrap();
    /// assert_eq!(prog.eval_by_band_number(&[10.0, 30.0]), 0.5);
    /// assert!(prog.eval_by_band_number(&[10.0]).is_nan());
    /// ```
    #[inline(always)]
    pub fn eval_by_band_number(&self, bands_1based: &[f32]) -> f32 {
        eval_ops_scalar(
            &self.ops,
            |slot| {
                bands_1based
                    .get(self.bands[usize::from(slot)].index0())
                    .copied()
                    .unwrap_or(f32::NAN)
            },
            |_| f32::NAN,
        )
    }

    /// Evaluate `N` contiguous pixels, one `[f32; N]` row per band slot.
    ///
    /// # Panics
    ///
    /// If `rows.len() != self.bands().len()`.
    pub fn eval_row<const N: usize>(
        &self,
        rows: &[[f32; N]],
        scratch: &mut RowScratch<N>,
        out: &mut [f32; N],
    ) {
        assert_eq!(
            rows.len(),
            self.bands.len(),
            "PointwiseProgram::eval_row: one row per band slot"
        );
        self.eval_row_source(RowSource::Array(rows), scratch, out);
    }

    /// Evaluate `N` contiguous pixels from borrowed `&[f32; N]` band rows without copying.
    ///
    /// # Panics
    ///
    /// If `rows.len() != self.bands().len()`.
    pub fn eval_row_slices<const N: usize>(
        &self,
        rows: &[&[f32; N]],
        scratch: &mut RowScratch<N>,
        out: &mut [f32; N],
    ) {
        assert_eq!(
            rows.len(),
            self.bands.len(),
            "PointwiseProgram::eval_row_slices: one row per band slot"
        );
        self.eval_row_source(RowSource::SliceRefs(rows), scratch, out);
    }

    #[inline(always)]
    fn eval_row_source<const N: usize>(
        &self,
        src: RowSource<'_, N>,
        scratch: &mut RowScratch<N>,
        out: &mut [f32; N],
    ) {
        if let Some(plan) = self.plan {
            let mut bands: [&[f32]; MAX_EXPR_BANDS] = [&[]; MAX_EXPR_BANDS];
            let bands = &mut bands[..self.bands.len()];
            for (slot, b) in bands.iter_mut().enumerate() {
                let Some(row) = row_source_band(&src, slot as u8) else {
                    unreachable!("validated row slot")
                };
                *b = row;
            }
            return plan.run(&self.ops, bands, None, out);
        }
        let needed = usize::from(self.depth).max(1);
        if scratch.0.len() < needed {
            scratch.0.resize(needed, [0.0f32; N]);
        }
        let stack = &mut scratch.0[..needed];
        #[cfg(target_arch = "wasm32")]
        if N == 64 {
            return eval_ops_chunk_64(&self.ops, src, stack, out);
        }
        eval_ops_row_with_slice(&self.ops, src, stack, out);
    }

    /// Evaluate arbitrary-length planar slices in slot order without copying into `[f32; N]`
    /// buffers.
    ///
    /// Each slice in `bands` must hold at least `out.len()` samples.
    /// Arithmetic programs fuse loads and evaluation over small vectors. Other programs
    /// use the 64-pixel row interpreter with a scalar remainder.
    ///
    /// ```
    /// use rastermath::{PointwiseProgram, RowScratch};
    ///
    /// let prog = PointwiseProgram::compile("b1 + b2 * 2").unwrap();
    /// let b1 = [1.0f32, 2.0, 3.0];
    /// let b2 = [10.0f32, 20.0, 30.0];
    /// let mut scratch = RowScratch::new();
    /// let mut out = [0.0f32; 3];
    /// prog.eval_slices(&[&b1, &b2], &mut scratch, &mut out).unwrap();
    /// assert_eq!(out, [21.0, 42.0, 63.0]);
    /// ```
    pub fn eval_slices(
        &self,
        bands: &[&[f32]],
        scratch: &mut RowScratch<64>,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        self.check_slices(bands, out.len())?;
        if let Some(plan) = self.plan {
            plan.run(&self.ops, bands, None, out);
            return Ok(());
        }
        let len = out.len();
        if len == 0 {
            return Ok(());
        }
        let (out_chunks, out_tail) = out.as_chunks_mut::<64>();
        if !out_chunks.is_empty() {
            let needed = usize::from(self.depth).max(1);
            if scratch.0.len() < needed {
                scratch.0.resize(needed, [0.0f32; 64]);
            }
            let stack = &mut scratch.0[..needed];
            for (c, out_chunk) in out_chunks.iter_mut().enumerate() {
                eval_ops_chunk_64::<64>(
                    &self.ops,
                    RowSource::Slices {
                        bands,
                        stages: &[],
                        x_off: c * 64,
                    },
                    stack,
                    out_chunk,
                );
            }
        }
        let tail_start = out_chunks.len() * 64;
        for (i, dst) in out_tail.iter_mut().enumerate() {
            let x = tail_start + i;
            *dst = eval_ops_scalar(&self.ops, |slot| bands[usize::from(slot)][x], |_| f32::NAN);
        }
        Ok(())
    }

    fn check_slices(&self, bands: &[&[f32]], len: usize) -> Result<(), EvalError> {
        if bands.len() != self.bands.len() {
            return Err(EvalError::BandCount {
                expected: self.bands.len(),
                got: bands.len(),
            });
        }

        if let Some((slot, short)) = bands.iter().enumerate().find(|(_, b)| b.len() < len) {
            return Err(EvalError::BufferLen {
                role: BufferRole::Input {
                    slot,
                    band: Some(self.bands[slot]),
                },
                needed: len,
                got: short.len(),
            });
        }
        Ok(())
    }

    /// Evaluate slot-ordered slices with a shared pixel validity mask.
    /// Zero bytes force NaN even for expressions that can recover from NaN.
    /// Nonzero bytes retain ordinary [`Self::eval`] semantics, including infinities.
    /// Each input and the mask must cover at least `out.len()` pixels.
    pub fn eval_slices_masked(
        &self,
        bands: &[&[f32]],
        valid: &[u8],
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        self.check_slices(bands, out.len())?;
        if valid.len() < out.len() {
            return Err(EvalError::BufferLen {
                role: BufferRole::Mask,
                needed: out.len(),
                got: valid.len(),
            });
        }
        if let Some(plan) = self.plan {
            plan.run(&self.ops, bands, Some(valid), out);
        } else {
            for (i, x) in out.iter_mut().enumerate() {
                *x = if valid[i] == 0 {
                    f32::NAN
                } else {
                    eval_ops_scalar(&self.ops, |s| bands[s as usize][i], |_| f32::NAN)
                };
            }
        }
        Ok(())
    }

    /// Like [`Self::eval_slices`], indexing `bands_1based` by **1-based band number**
    /// (`b1 -> bands_1based[0]`) without heap allocation.
    pub fn eval_slices_by_band_number(
        &self,
        bands_1based: &[&[f32]],
        scratch: &mut RowScratch<64>,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let mut slot_slices: [&[f32]; MAX_EXPR_BANDS] = [&[]; MAX_EXPR_BANDS];
        let slots = remap_bands_1based(&self.bands, bands_1based, &mut slot_slices)?;
        self.eval_slices(slots, scratch, out)
    }

    /// Whether the GPU WGSL VM can run this program: every op has a wire opcode, and the band
    /// and op counts are within [`wire::GPU_MAX_BANDS`](crate::wire::GPU_MAX_BANDS) and
    /// [`wire::GPU_MAX_OPS`](crate::wire::GPU_MAX_OPS).
    pub fn check_gpu(&self) -> Result<(), GpuUnsupported> {
        if let Some(&op) = self.ops.iter().find(|op| !op.gpu_supported()) {
            return Err(GpuUnsupported::Op(op));
        }
        if self.bands.len() > GPU_MAX_BANDS {
            return Err(GpuUnsupported::TooManyBands {
                got: self.bands.len(),
                max: GPU_MAX_BANDS,
            });
        }
        if self.ops.len() > GPU_MAX_OPS {
            return Err(GpuUnsupported::TooManyOps {
                got: self.ops.len(),
                max: GPU_MAX_OPS,
            });
        }
        Ok(())
    }

    /// Evaluate over `w x h` band planes (no halo); see [`Program::eval_plane`].
    pub fn eval_plane(
        &self,
        bands: &[&[f32]],
        w: usize,
        h: usize,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let (out_w, out_h) = check_plane(&self.bands, 0, bands, w, h, out)?;
        if out_w == 0 || out_h == 0 {
            return Ok(());
        }
        STAGE_SCRATCH.with(|cell| {
            let mut guard = StageScratchGuard(cell.borrow_mut());
            self.eval_plane_checked(bands, w, out_w, out_h, &mut guard.0.row_stack, out);
        });
        Ok(())
    }

    /// Like [`Self::eval_plane`], using caller-owned [`PlaneScratch`] instead of thread-local
    /// scratch buffers.
    pub fn eval_plane_with_scratch(
        &self,
        bands: &[&[f32]],
        w: usize,
        h: usize,
        scratch: &mut PlaneScratch,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let (out_w, out_h) = check_plane(&self.bands, 0, bands, w, h, out)?;
        if out_w == 0 || out_h == 0 {
            return Ok(());
        }
        self.eval_plane_checked(bands, w, out_w, out_h, &mut scratch.stage.row_stack, out);
        Ok(())
    }

    /// Evaluate over `w x h` band planes indexed by 1-based band number; see
    /// [`Program::eval_plane_by_band_number`].
    pub fn eval_plane_by_band_number(
        &self,
        bands_1based: &[&[f32]],
        w: usize,
        h: usize,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let mut slot_planes: [&[f32]; MAX_EXPR_BANDS] = [&[]; MAX_EXPR_BANDS];
        let slots = remap_bands_1based(&self.bands, bands_1based, &mut slot_planes)?;
        self.eval_plane(slots, w, h, out)
    }

    /// Like [`Self::eval_plane_by_band_number`], using caller-owned [`PlaneScratch`].
    pub fn eval_plane_by_band_number_with_scratch(
        &self,
        bands_1based: &[&[f32]],
        w: usize,
        h: usize,
        scratch: &mut PlaneScratch,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let mut slot_planes: [&[f32]; MAX_EXPR_BANDS] = [&[]; MAX_EXPR_BANDS];
        let slots = remap_bands_1based(&self.bands, bands_1based, &mut slot_planes)?;
        self.eval_plane_with_scratch(slots, w, h, scratch, out)
    }

    fn eval_plane_checked(
        &self,
        bands: &[&[f32]],
        full_w: usize,
        out_w: usize,
        out_h: usize,
        row_stack: &mut Vec<[f32; 64]>,
        out: &mut [f32],
    ) {
        if let Some(plan) = self.plan {
            return plan.run(&self.ops, bands, None, &mut out[..out_w * out_h]);
        }
        eval_ops_rect(
            &self.ops,
            self.depth,
            &EvalRectCtx {
                band_planes: bands,
                full_w,
                total_halo: 0,
                stage_planes: &[],
                stages: &[],
            },
            EvalRectRegion {
                rw: out_w,
                rh: out_h,
                req_halo: 0,
            },
            row_stack,
            out,
        );
    }
}

impl SpatialProgram {
    /// The spatial operator of every stage, dependencies first.
    #[inline]
    pub fn spatial_ops(&self) -> impl Iterator<Item = SpatialOp> + '_ {
        self.stages.iter().map(|s| s.op)
    }

    /// Border (pixels) the input planes need on every side of the output: `1..=32`.
    #[inline]
    pub fn halo(&self) -> usize {
        usize::from(self.halo)
    }

    /// Unique input bands in ascending band-number order.
    #[inline]
    pub fn bands(&self) -> &[Band] {
        &self.bands
    }

    /// Output interior size for a `padded` input plane, or [`EvalError::PlaneTooSmall`].
    #[inline]
    pub fn output_size(&self, padded: PlaneSize) -> Result<PlaneSize, EvalError> {
        let halo = self.halo();
        padded.unpad(halo).ok_or(EvalError::PlaneTooSmall {
            width: padded.width,
            height: padded.height,
            halo,
        })
    }

    /// Required padded input size for an `output` interior plane, or
    /// [`EvalError::DimensionOverflow`].
    #[inline]
    pub fn padded_size(&self, output: PlaneSize) -> Result<PlaneSize, EvalError> {
        output.pad(self.halo()).ok_or(EvalError::DimensionOverflow)
    }

    fn op_count(&self) -> usize {
        self.ops.len() + self.stages.iter().map(|s| s.input_ops.len()).sum::<usize>()
    }

    /// Evaluate over padded band planes; see [`Program::eval_plane`].
    pub fn eval_plane(
        &self,
        band_planes: &[&[f32]],
        full_w: usize,
        full_h: usize,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let total_halo = self.halo();
        let (out_w, out_h) =
            check_plane(&self.bands, total_halo, band_planes, full_w, full_h, out)?;
        if out_w == 0 || out_h == 0 {
            return Ok(());
        }

        STAGE_SCRATCH.with(|cell| {
            let mut guard = StageScratchGuard(cell.borrow_mut());
            self.eval_plane_checked(band_planes, full_w, out_w, out_h, &mut guard.0, None, out);
        });
        Ok(())
    }

    /// Like [`Self::eval_plane`], using caller-owned [`PlaneScratch`] instead of thread-local
    /// scratch buffers.
    pub fn eval_plane_with_scratch(
        &self,
        band_planes: &[&[f32]],
        full_w: usize,
        full_h: usize,
        scratch: &mut PlaneScratch,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let total_halo = self.halo();
        let (out_w, out_h) =
            check_plane(&self.bands, total_halo, band_planes, full_w, full_h, out)?;
        if out_w == 0 || out_h == 0 {
            return Ok(());
        }

        self.eval_plane_checked(
            band_planes,
            full_w,
            out_w,
            out_h,
            &mut scratch.stage,
            Some(&mut scratch.focal),
            out,
        );
        Ok(())
    }

    /// Evaluate over padded band planes indexed by 1-based band number; see
    /// [`Program::eval_plane_by_band_number`].
    pub fn eval_plane_by_band_number(
        &self,
        bands_1based: &[&[f32]],
        padded_w: usize,
        padded_h: usize,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let mut slot_planes: [&[f32]; MAX_EXPR_BANDS] = [&[]; MAX_EXPR_BANDS];
        let slots = remap_bands_1based(&self.bands, bands_1based, &mut slot_planes)?;
        self.eval_plane(slots, padded_w, padded_h, out)
    }

    /// Like [`Self::eval_plane_by_band_number`], using caller-owned [`PlaneScratch`].
    pub fn eval_plane_by_band_number_with_scratch(
        &self,
        bands_1based: &[&[f32]],
        padded_w: usize,
        padded_h: usize,
        scratch: &mut PlaneScratch,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let mut slot_planes: [&[f32]; MAX_EXPR_BANDS] = [&[]; MAX_EXPR_BANDS];
        let slots = remap_bands_1based(&self.bands, bands_1based, &mut slot_planes)?;
        self.eval_plane_with_scratch(slots, padded_w, padded_h, scratch, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_plane_checked(
        &self,
        band_planes: &[&[f32]],
        full_w: usize,
        out_w: usize,
        out_h: usize,
        sc: &mut StageEvalScratch,
        mut focal_scratch: Option<&mut crate::focal::FocalScratch>,
        out: &mut [f32],
    ) {
        let total_halo = self.halo();
        let n_stages = self.stages.len();
        if sc.stage_planes.len() < n_stages {
            sc.stage_planes.resize_with(n_stages, Vec::new);
        }
        let direct_root = self.ops.as_slice() == [Op::LoadStage((n_stages - 1) as u8)]
            && self.stages[n_stages - 1].out_halo == 0;
        for (i, stage) in self.stages.iter().enumerate() {
            let out_halo = usize::from(stage.out_halo);
            let in_halo = out_halo + stage.op.halo();
            let sw = out_w + 2 * out_halo;
            let sh = out_h + 2 * out_halo;
            let iw = out_w + 2 * in_halo;
            let ih = out_h + 2 * in_halo;

            let (prior, remaining) = sc.stage_planes.split_at_mut(i);
            let dest = if direct_root && i + 1 == n_stages {
                &mut *out
            } else {
                let plane = &mut remaining[0];
                let len = sw * sh;
                if plane.len() < len {
                    plane.resize(len, 0.0);
                }
                &mut plane[..len]
            };
            let input = if let [Op::LoadBand(slot)] = stage.input_ops.as_slice()
                && in_halo == total_halo
            {
                band_planes[usize::from(*slot)]
            } else if let [Op::LoadStage(dep)] = stage.input_ops.as_slice()
                && usize::from(self.stages[usize::from(*dep)].out_halo) == in_halo
            {
                &prior[usize::from(*dep)][..iw * ih]
            } else {
                let in_len = iw * ih;
                if sc.in_buf.len() < in_len {
                    sc.in_buf.resize(in_len, 0.0);
                }
                eval_ops_rect(
                    &stage.input_ops,
                    stage.input_depth,
                    &EvalRectCtx {
                        band_planes,
                        full_w,
                        total_halo,
                        stage_planes: prior,
                        stages: &self.stages[..i],
                    },
                    EvalRectRegion {
                        rw: iw,
                        rh: ih,
                        req_halo: in_halo,
                    },
                    &mut sc.row_stack,
                    &mut sc.in_buf[..in_len],
                );
                &sc.in_buf[..in_len]
            };
            match focal_scratch.as_deref_mut() {
                Some(fs) => crate::focal::apply_with_scratch(stage.op, input, sw, sh, fs, dest),
                None => crate::focal::apply(stage.op, input, sw, sh, dest),
            }
        }

        if !direct_root {
            eval_ops_rect(
                &self.ops,
                self.depth,
                &EvalRectCtx {
                    band_planes,
                    full_w,
                    total_halo,
                    stage_planes: &sc.stage_planes[..n_stages],
                    stages: &self.stages,
                },
                EvalRectRegion {
                    rw: out_w,
                    rh: out_h,
                    req_halo: 0,
                },
                &mut sc.row_stack,
                out,
            );
        }
    }
}

/// Lowercase and validate band aliases (see [`Program::compile_named`]).
fn validate_aliases(
    names: impl Iterator<Item = String>,
) -> Result<HashMap<String, u16>, CompileError> {
    let bad = |msg: String| CompileError::new(CompileErrorKind::InvalidBandName, msg);
    let mut out: HashMap<String, u16> = HashMap::new();
    for raw in names {
        if out.len() >= usize::from(u16::MAX) {
            return Err(bad(format!("more than {} band aliases", u16::MAX)));
        }
        let mut chars = raw.chars();
        let ident = matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !ident {
            return Err(bad(format!(
                "invalid band alias {raw:?}: expected an identifier ([A-Za-z_][A-Za-z0-9_]*)"
            )));
        }
        let lower = raw.to_ascii_lowercase();
        if lower == "nan" {
            return Err(bad(format!(
                "band alias '{raw}' collides with the constant nan"
            )));
        }
        if lower
            .strip_prefix('b')
            .is_some_and(|r| !r.is_empty() && r.bytes().all(|c| c.is_ascii_digit()))
        {
            return Err(bad(format!(
                "band alias '{raw}' collides with the band syntax (b1, b2, ...)"
            )));
        }
        if ExprDialect::TileF32.is_function_name(&lower) {
            return Err(bad(format!(
                "band alias '{raw}' collides with a function name"
            )));
        }
        // Band numbers are 1-based; the length check above keeps `len + 1` within `u16`.
        let band = out.len() as u16 + 1;
        if out.insert(lower, band).is_some() {
            return Err(bad(format!("duplicate band alias '{raw}'")));
        }
    }
    Ok(out)
}

/// Parse, lower, check limits and validate once.
fn compile_impl(
    src: &str,
    opts: &CompileOptions,
    allow_spatial: bool,
    aliases: &HashMap<String, u16>,
) -> Result<Program, CompileError> {
    if src.len() > opts.max_source_bytes {
        return Err(CompileError::limit(
            Limit::SourceBytes,
            src.len(),
            opts.max_source_bytes,
        ));
    }
    let ast = parse_expr(src, ExprDialect::TileF32.parse_options())?;
    let mut c = VmCompiler {
        src,
        ops: Vec::new(),
        bands: Vec::new(),
        stages: Vec::new(),
        allow_spatial,
        aliases,
    };
    c.lower(&ast)?;
    let VmCompiler {
        mut ops,
        mut bands,
        mut stages,
        ..
    } = c;
    // Canonicalize band slots in ascending band-number order so contiguous `b1..=bN`
    // expressions match `[b1, b2, ...]` directly in both slot-order and 1-based evals.
    if !bands.is_sorted() {
        let mut order: [(Band, u8); MAX_EXPR_BANDS] = [(Band(NonZeroU16::MIN), 0); MAX_EXPR_BANDS];
        let n = bands.len();
        for (i, &b) in bands.iter().enumerate() {
            order[i] = (b, i as u8);
        }
        order[..n].sort_unstable_by_key(|&(b, _)| b);
        let mut old_to_new = [0u8; MAX_EXPR_BANDS];
        for (new_slot, &(b, old_slot)) in order[..n].iter().enumerate() {
            bands[new_slot] = b;
            old_to_new[usize::from(old_slot)] = new_slot as u8;
        }
        let remap = |code: &mut [Op]| {
            for op in code {
                if let Op::LoadBand(slot) = op {
                    *slot = old_to_new[usize::from(*slot)];
                }
            }
        };
        remap(&mut ops);
        for st in &mut stages {
            remap(&mut st.input_ops);
        }
    }
    let total_ops = ops.len() + stages.iter().map(|s| s.input_ops.len()).sum::<usize>();
    if total_ops > opts.max_ops {
        return Err(CompileError::limit(Limit::Ops, total_ops, opts.max_ops));
    }
    let depth = validate_ops(&ops, bands.len(), stages.len())?;
    if stages.is_empty() {
        return Ok(Program::Pointwise(PointwiseProgram {
            plan: fused::Plan::recognize(&ops),
            ops,
            bands,
            depth,
        }));
    }
    for i in 0..stages.len() {
        stages[i].input_depth = validate_ops(&stages[i].input_ops, bands.len(), i)?;
    }

    // Halo planning, dependents before dependencies: a stage must produce enough border for
    // every stage that reads it.
    let mut total_halo = 0usize;
    for i in (0..stages.len()).rev() {
        let (dependencies, remaining) = stages.split_at_mut(i);
        let stage = &remaining[0];
        let in_halo = usize::from(stage.out_halo) + stage.op.halo();
        if in_halo > Program::MAX_HALO {
            return Err(CompileError::limit(Limit::Halo, in_halo, Program::MAX_HALO));
        }
        total_halo = total_halo.max(in_halo);
        for &op in &stage.input_ops {
            if let Op::LoadStage(dep) = op {
                let dependency = &mut dependencies[usize::from(dep)];
                dependency.out_halo = dependency.out_halo.max(in_halo as u8);
            }
        }
    }
    Ok(Program::Spatial(SpatialProgram {
        ops,
        bands,
        depth,
        stages,
        halo: total_halo as u8,
    }))
}

enum RowSource<'a, const N: usize> {
    Array(&'a [[f32; N]]),
    SliceRefs(&'a [&'a [f32; N]]),
    Slices {
        bands: &'a [&'a [f32]],
        stages: &'a [&'a [f32]],
        x_off: usize,
    },
}

#[derive(Debug, Clone, Copy)]
struct EvalRectCtx<'a> {
    band_planes: &'a [&'a [f32]],
    full_w: usize,
    total_halo: usize,
    stage_planes: &'a [Vec<f32>],
    stages: &'a [Stage],
}

#[derive(Debug, Clone, Copy)]
struct EvalRectRegion {
    rw: usize,
    rh: usize,
    req_halo: usize,
}

fn eval_ops_rect(
    ops: &[Op],
    max_depth: u8,
    ctx: &EvalRectCtx<'_>,
    rect: EvalRectRegion,
    row_stack: &mut Vec<[f32; 64]>,
    out: &mut [f32],
) {
    let EvalRectCtx {
        band_planes,
        full_w,
        total_halo,
        stage_planes,
        stages,
    } = *ctx;
    let EvalRectRegion { rw, rh, req_halo } = rect;
    let band_margin = total_halo - req_halo;
    let out_w = full_w - 2 * total_halo;
    let needed = (max_depth as usize).max(1);
    if row_stack.len() < needed {
        row_stack.resize(needed, [0.0f32; 64]);
    }
    let stack = &mut row_stack[..needed];
    let n_bands = band_planes.len();
    let n_stages = stages.len();
    debug_assert!(n_bands <= MAX_EXPR_BANDS && n_stages <= MAX_STAGES);
    let mut band_row_slices: [&[f32]; MAX_EXPR_BANDS] = [&[]; MAX_EXPR_BANDS];
    let mut stage_row_slices: [&[f32]; MAX_STAGES] = [&[]; MAX_STAGES];

    for y in 0..rh {
        let b_row_off = (y + band_margin) * full_w + band_margin;
        for (dst, bp) in band_row_slices[..n_bands].iter_mut().zip(band_planes) {
            *dst = &bp[b_row_off..b_row_off + rw];
        }
        for (j, st) in stages.iter().enumerate() {
            let oh = usize::from(st.out_halo);
            // Halo planning gives every stage that `ops` reads at least `req_halo` of border.
            // Earlier stages it does not read may have less; they get an empty row, which the
            // evaluators never index.
            stage_row_slices[j] = if oh >= req_halo {
                let m = oh - req_halo;
                let sw = out_w + 2 * oh;
                let s_off = (y + m) * sw + m;
                &stage_planes[j][s_off..s_off + rw]
            } else {
                &[]
            };
        }

        let dst_row = &mut out[y * rw..(y + 1) * rw];
        let (dst_chunks, dst_tail) = dst_row.as_chunks_mut::<64>();
        for (c, dst_chunk) in dst_chunks.iter_mut().enumerate() {
            eval_ops_chunk_64::<64>(
                ops,
                RowSource::Slices {
                    bands: &band_row_slices[..n_bands],
                    stages: &stage_row_slices[..n_stages],
                    x_off: c * 64,
                },
                stack,
                dst_chunk,
            );
        }
        let tail_start = dst_chunks.len() * 64;
        for (i, dst) in dst_tail.iter_mut().enumerate() {
            let x = tail_start + i;
            *dst = eval_ops_scalar(
                ops,
                |slot| band_row_slices[usize::from(slot)][x],
                |idx| {
                    stage_row_slices[usize::from(idx)]
                        .get(x)
                        .copied()
                        .unwrap_or(f32::NAN)
                },
            );
        }
    }
}

#[inline(always)]
fn row_source_band<'a, const N: usize>(
    src: &'a RowSource<'_, N>,
    slot: u8,
) -> Option<&'a [f32; N]> {
    match src {
        RowSource::Array(band_rows) => band_rows.get(slot as usize),
        RowSource::SliceRefs(band_rows) => band_rows.get(slot as usize).copied(),
        RowSource::Slices { bands, x_off, .. } => bands
            .get(slot as usize)
            .and_then(|r| r.get(*x_off..))
            .and_then(|r| r.first_chunk::<N>()),
    }
}

// Share one interpreter between array and plane sources at width 64 on wasm.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn eval_ops_chunk_64<const N: usize>(
    ops: &[Op],
    src: RowSource<'_, N>,
    stack: &mut [[f32; N]],
    out: &mut [f32; N],
) {
    eval_ops_row_with_slice(ops, src, stack, out);
}

#[inline(always)]
fn eval_ops_row_with_slice<const N: usize>(
    ops: &[Op],
    src: RowSource<'_, N>,
    stack: &mut [[f32; N]],
    out: &mut [f32; N],
) {
    let mut sp = 0usize;
    let mut pc = 0usize;
    let len = ops.len();

    while pc < len {
        let op = ops[pc];
        // Peephole 1: LoadBand(s1), LoadBand(s2), {Add|Sub|Mul|Div} -> single pass, zero copies
        if let Op::LoadBand(s1) = op
            && pc + 2 < len
            && let Op::LoadBand(s2) = ops[pc + 1]
            && matches!(ops[pc + 2], Op::Add | Op::Sub | Op::Mul | Op::Div)
            && let (Some(r1), Some(r2)) = (row_source_band(&src, s1), row_source_band(&src, s2))
        {
            let dst = &mut stack[sp];
            match ops[pc + 2] {
                Op::Add => {
                    for i in 0..N {
                        dst[i] = r1[i] + r2[i];
                    }
                }
                Op::Sub => {
                    for i in 0..N {
                        dst[i] = r1[i] - r2[i];
                    }
                }
                Op::Mul => {
                    for i in 0..N {
                        dst[i] = r1[i] * r2[i];
                    }
                }
                Op::Div => {
                    for i in 0..N {
                        let d = r2[i];
                        dst[i] = if d.abs() < DIV_EPSILON {
                            f32::NAN
                        } else {
                            r1[i] / d
                        };
                    }
                }
                _ => unreachable!(),
            }
            sp += 1;
            pc += 3;
            continue;
        }
        // Peephole 2: LoadBand(s), {Add|Sub|Mul|Div} -> operate directly on stack[sp-1], zero copy
        if let Op::LoadBand(s) = op
            && pc + 1 < len
            && sp > 0
            && matches!(ops[pc + 1], Op::Add | Op::Sub | Op::Mul | Op::Div)
            && let Some(rhs) = row_source_band(&src, s)
        {
            let lhs = &mut stack[sp - 1];
            match ops[pc + 1] {
                Op::Add => {
                    for i in 0..N {
                        lhs[i] += rhs[i];
                    }
                }
                Op::Sub => {
                    for i in 0..N {
                        lhs[i] -= rhs[i];
                    }
                }
                Op::Mul => {
                    for i in 0..N {
                        lhs[i] *= rhs[i];
                    }
                }
                Op::Div => {
                    for i in 0..N {
                        let d = rhs[i];
                        lhs[i] = if d.abs() < DIV_EPSILON {
                            f32::NAN
                        } else {
                            lhs[i] / d
                        };
                    }
                }
                _ => unreachable!(),
            }
            pc += 2;
            continue;
        }
        // Peephole 3: PushConst(c), {Add|Sub|Mul|Div|Lt|Le|Gt|Ge|Eq|Ne} -> scalar op, zero fill
        if let Op::PushConst(c) = op
            && pc + 1 < len
            && sp > 0
            && matches!(
                ops[pc + 1],
                Op::Add
                    | Op::Sub
                    | Op::Mul
                    | Op::Div
                    | Op::Lt
                    | Op::Le
                    | Op::Gt
                    | Op::Ge
                    | Op::Eq
                    | Op::Ne
            )
        {
            let lhs = &mut stack[sp - 1];
            match ops[pc + 1] {
                Op::Add => {
                    for v in lhs.iter_mut() {
                        *v += c;
                    }
                }
                Op::Sub => {
                    for v in lhs.iter_mut() {
                        *v -= c;
                    }
                }
                Op::Mul => {
                    for v in lhs.iter_mut() {
                        *v *= c;
                    }
                }
                Op::Div => {
                    if c.abs() < DIV_EPSILON {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            *v /= c;
                        }
                    }
                }
                Op::Lt => {
                    if c.is_nan() {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            let a = *v;
                            let r = if a < c { 1.0f32 } else { 0.0f32 };
                            *v = if a.is_nan() { f32::NAN } else { r };
                        }
                    }
                }
                Op::Le => {
                    if c.is_nan() {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            let a = *v;
                            let r = if a <= c { 1.0f32 } else { 0.0f32 };
                            *v = if a.is_nan() { f32::NAN } else { r };
                        }
                    }
                }
                Op::Gt => {
                    if c.is_nan() {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            let a = *v;
                            let r = if a > c { 1.0f32 } else { 0.0f32 };
                            *v = if a.is_nan() { f32::NAN } else { r };
                        }
                    }
                }
                Op::Ge => {
                    if c.is_nan() {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            let a = *v;
                            let r = if a >= c { 1.0f32 } else { 0.0f32 };
                            *v = if a.is_nan() { f32::NAN } else { r };
                        }
                    }
                }
                Op::Eq => {
                    if c.is_nan() {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            let a = *v;
                            let r = if a == c { 1.0f32 } else { 0.0f32 };
                            *v = if a.is_nan() { f32::NAN } else { r };
                        }
                    }
                }
                Op::Ne => {
                    if c.is_nan() {
                        lhs.fill(f32::NAN);
                    } else {
                        for v in lhs.iter_mut() {
                            let a = *v;
                            let r = if a != c { 1.0f32 } else { 0.0f32 };
                            *v = if a.is_nan() { f32::NAN } else { r };
                        }
                    }
                }
                _ => unreachable!(),
            }
            pc += 2;
            continue;
        }
        // Negative literals are lowered as PushConst, Neg. Consume either
        // spelling without filling a constant row or changing wire bytecode.
        if let Op::PushConst(c) = op
            && sp > 0
            && let Some((power, consumed)) = match ops[pc + 1..] {
                [Op::Pow, ..] => Some((c, 2)),
                [Op::Neg, Op::Pow, ..] => Some((-c, 3)),
                _ => None,
            }
            && power.abs() <= 16.0
            && power.trunc() == power
        {
            pow_row_integer(&mut stack[sp - 1], power as i32);
            pc += consumed;
            continue;
        }
        pc += 1;
        dispatch_vm_row!(op, stack, sp, N, {
            Op::PushConst(c) => {
                stack[sp].fill(c);
                sp += 1;
            }
            Op::LoadBand(slot) => {
                if let Some(row) = row_source_band(&src, slot) {
                    stack[sp] = *row;
                } else {
                    stack[sp].fill(f32::NAN);
                }
                sp += 1;
            }
            Op::LoadStage(stage_idx) => {
                match &src {
                    RowSource::Array(_) | RowSource::SliceRefs(_) => stack[sp].fill(f32::NAN),
                    RowSource::Slices { stages, x_off, .. } => {
                        if let Some(row) = stages
                            .get(stage_idx as usize)
                            .and_then(|r| r.get(*x_off..))
                            .and_then(|r| r.first_chunk::<N>())
                        {
                            stack[sp] = *row;
                        } else {
                            stack[sp].fill(f32::NAN);
                        }
                    }
                }
                sp += 1;
            }
                Op::Add => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        lhs[i] += rhs[i];
                    }
                }
                Op::Sub => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        lhs[i] -= rhs[i];
                    }
                }
                Op::Mul => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        lhs[i] *= rhs[i];
                    }
                }
                Op::Div => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let d = rhs[i];
                        lhs[i] = if d.abs() < DIV_EPSILON { f32::NAN } else { lhs[i] / d };
                    }
                }
                Op::ModPow2(c) => {
                    let c = c.get();
                    let s = &mut stack[sp - 1];
                    let r = c.recip();
                    for v in s.iter_mut() {
                        let a = *v;
                        *v = mod_pow2_finish(a, c, a * r);
                    }
                }
                Op::FloorDiv => {
                    pilot_row_arm_body!(Binary, Elementwise(scalar32::floor_div), stack, sp, N);
                }
                Op::Mod => {
                    pilot_row_arm_body!(Binary, Elementwise(scalar32::tile_mod), stack, sp, N);
                }
                Op::Pow => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "force-scalar")))]
                    eval_pow_row_wasm(lhs, rhs);
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "force-scalar"))))]
                    for i in 0..N {
                        lhs[i] = eval_pow_f32(lhs[i], rhs[i]);
                    }
                }
                Op::BitNot => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        let x = s[i];
                        s[i] = if x.is_nan() {
                            f32::NAN
                        } else if x == 0.0 {
                            1.0
                        } else {
                            0.0
                        };
                    }
                }
                Op::In(n) => {
                    let k = n.usize();
                    let base = sp - (k + 1);
                    let (lo, hi) = stack.split_at_mut(base + 1);
                    let lhs = &mut lo[base];
                    for i in 0..N {
                        let x = lhs[i];
                        lhs[i] = if x.is_nan() {
                            f32::NAN
                        } else {
                            let mut matched = 0.0;
                            for j in 0..k {
                                if x == hi[j][i] {
                                    matched = 1.0;
                                    break;
                                }
                            }
                            matched
                        };
                    }
                    sp = base + 1;
                }
                Op::Neg => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = -s[i];
                    }
                }
                Op::Clip => {
                    let (lo_part, hi_part) = stack.split_at_mut(sp - 2);
                    let target = &mut lo_part[sp - 3];
                    let lo_v = &hi_part[0];
                    let hi_v = &hi_part[1];
                    for i in 0..N {
                        let x = target[i];
                        let a = lo_v[i];
                        let b = hi_v[i];
                        target[i] = scalar32::clip(x,a,b);
                    }
                    sp -= 2;
                }
                Op::Lt => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        let r = if a < b { 1.0f32 } else { 0.0f32 };
                        lhs[i] = if a.is_nan() | b.is_nan() { f32::NAN } else { r };
                    }
                }
                Op::Le => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        let r = if a <= b { 1.0f32 } else { 0.0f32 };
                        lhs[i] = if a.is_nan() | b.is_nan() { f32::NAN } else { r };
                    }
                }
                Op::Gt => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        let r = if a > b { 1.0f32 } else { 0.0f32 };
                        lhs[i] = if a.is_nan() | b.is_nan() { f32::NAN } else { r };
                    }
                }
                Op::Ge => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        let r = if a >= b { 1.0f32 } else { 0.0f32 };
                        lhs[i] = if a.is_nan() | b.is_nan() { f32::NAN } else { r };
                    }
                }
                Op::Eq => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        let r = if a == b { 1.0f32 } else { 0.0f32 };
                        lhs[i] = if a.is_nan() | b.is_nan() { f32::NAN } else { r };
                    }
                }
                Op::Ne => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let lhs = &mut lo[sp - 1];
                    let rhs = &hi[0];
                    for i in 0..N {
                        let a = lhs[i];
                        let b = rhs[i];
                        let r = if a != b { 1.0f32 } else { 0.0f32 };
                        lhs[i] = if a.is_nan() | b.is_nan() { f32::NAN } else { r };
                    }
                }
                Op::Where => {
                    let (lo_part, hi_part) = stack.split_at_mut(sp - 2);
                    let cond = &mut lo_part[sp - 3];
                    let a_v = &hi_part[0];
                    let b_v = &hi_part[1];
                    for i in 0..N {
                        let c = cond[i];
                        let v = if c != 0.0 { a_v[i] } else { b_v[i] };
                        cond[i] = if c.is_nan() { f32::NAN } else { v };
                    }
                    sp -= 2;
                }
                Op::IsFinite => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = if s[i].is_finite() { 1.0 } else { 0.0 };
                    }
                }
                Op::IsNan => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = if s[i].is_nan() { 1.0 } else { 0.0 };
                    }
                }
                Op::IsInf => {
                    let s = &mut stack[sp - 1];
                    for i in 0..N {
                        s[i] = if s[i].is_infinite() { 1.0 } else { 0.0 };
                    }
                }
                Op::Median(n) => {
                    let k = n.usize();
                    let base = sp - k;
                    let mut tmp = [0.0f32; MAX_EXPR_BANDS];
                    for i in 0..N {
                        let mut has_nan = false;
                        for j in 0..k {
                            let v = stack[base + j][i];
                            if v.is_nan() {
                                has_nan = true;
                                break;
                            }
                            tmp[j] = v;
                        }
                        stack[base][i] = if has_nan || k == 0 {
                            f32::NAN
                        } else {
                            let slice = &mut tmp[..k];
                            slice.sort_unstable_by(f32::total_cmp);
                            if k % 2 == 1 {
                                slice[k / 2]
                            } else {
                                slice[k / 2 - 1].midpoint(slice[k / 2])
                            }
                        };
                    }
                    sp = base + 1;
                }
                Op::Var(n) | Op::Std(n) => {
                    let k = n.usize();
                    let base = sp - k;
                    let is_std = matches!(op, Op::Std(_));
                    let mut tmp = [0.0f32; MAX_EXPR_BANDS];
                    for i in 0..N {
                        let mut has_nan = false;
                        for j in 0..k {
                            let v = stack[base + j][i];
                            if v.is_nan() {
                                has_nan = true;
                                break;
                            }
                            tmp[j] = v;
                        }
                        stack[base][i] = if has_nan || k == 0 {
                            f32::NAN
                        } else if k == 1 {
                            if tmp[0].is_finite() { 0.0 } else { f32::NAN }
                        } else {
                            let (var, scale) = scalar32::variance_parts(&tmp[..k]);
                            if is_std {
                                (var.sqrt() * scale) as f32
                            } else {
                                (var * scale * scale) as f32
                            }
                        };
                    }
                    sp = base + 1;
                }
        });
    }

    if sp > 0 {
        *out = stack[sp - 1];
    } else {
        out.fill(f32::NAN);
    }
}

/// A resolved spatial call before its radius argument is read.
#[derive(Clone, Copy)]
enum SpatialCall {
    Window(WindowStat),
    Gradient(Gradient),
}

struct VmCompiler<'s> {
    src: &'s str,
    ops: Vec<Op>,
    bands: Vec<Band>,
    stages: Vec<Stage>,
    allow_spatial: bool,
    /// Lowercased band alias -> 1-based band number.
    aliases: &'s HashMap<String, u16>,
}

impl VmCompiler<'_> {
    fn span(&self, sub: &str) -> Option<Range<usize>> {
        subspan(self.src, sub)
    }

    fn band_slot(&mut self, band: Band, raw: &str) -> Result<u8, CompileError> {
        let slot = push_unique(&mut self.bands, band);
        if self.bands.len() > MAX_EXPR_BANDS {
            return Err(
                CompileError::limit(Limit::Bands, self.bands.len(), MAX_EXPR_BANDS)
                    .with_span(self.span(raw)),
            );
        }
        Ok(slot as u8)
    }

    fn lower(&mut self, expr: &Expr<'_>) -> Result<bool, CompileError> {
        match expr {
            Expr::Num { value_f32, .. } => {
                self.ops.push(Op::PushConst(*value_f32));
                Ok(false)
            }
            Expr::Ident(raw) => {
                let name = raw.to_ascii_lowercase();
                if ExprDialect::TileF32.allows_nan_literal() && name == "nan" {
                    self.ops.push(Op::PushConst(f32::NAN));
                    return Ok(false);
                }
                let unknown = |msg: String| {
                    CompileError::new(CompileErrorKind::UnknownIdentifier, msg)
                        .with_span(self.span(raw))
                };
                if let Some(&n) = self.aliases.get(&name) {
                    let band = Band::new(n)
                        .ok_or_else(|| unknown(format!("invalid band alias '{raw}'")))?;
                    let slot = self.band_slot(band, raw)?;
                    self.ops.push(Op::LoadBand(slot));
                    return Ok(false);
                }
                let Some(rest) = name.strip_prefix('b') else {
                    return Err(unknown(format!("unknown identifier '{raw}'")));
                };
                let n = rest
                    .parse::<u16>()
                    .map_err(|_| unknown(format!("invalid band identifier '{raw}'")))?;
                let band = Band::new(n).ok_or_else(|| {
                    unknown(format!(
                        "invalid band identifier '{raw}': bands are 1-based (b1, b2, ...)"
                    ))
                })?;
                let slot = self.band_slot(band, raw)?;
                self.ops.push(Op::LoadBand(slot));
                Ok(false)
            }
            Expr::Unary { op, expr } => match op {
                UnaryOp::Neg => {
                    self.lower(expr)?;
                    self.ops.push(Op::Neg);
                    Ok(false)
                }
                UnaryOp::Not => {
                    let inner_bool = self.lower(expr)?;
                    self.ops.push(if inner_bool {
                        Op::BitNot
                    } else {
                        Op::BitNotInt
                    });
                    Ok(inner_bool)
                }
            },
            Expr::Binary { op, lhs, rhs } => {
                let lhs_bool = self.lower(lhs)?;
                let rhs_bool = self.lower(rhs)?;
                let vm_op = match op {
                    BinaryOp::Add => Op::Add,
                    BinaryOp::Sub => Op::Sub,
                    BinaryOp::Mul => Op::Mul,
                    BinaryOp::Div => Op::Div,
                    BinaryOp::FloorDiv => Op::FloorDiv,
                    BinaryOp::Mod => {
                        // Fold `% c` into `Op::ModPow2(c)` only for the powers of two `Pow2`
                        // admits (see its range rationale).
                        let divisor = match self.ops.last() {
                            Some(&Op::PushConst(c)) => Pow2::new(c),
                            _ => None,
                        };
                        match divisor {
                            Some(c) => {
                                self.ops.pop();
                                Op::ModPow2(c)
                            }
                            None => Op::Mod,
                        }
                    }
                    BinaryOp::Pow => Op::Pow,
                    BinaryOp::BitAnd | BinaryOp::BitOr => {
                        let call = if *op == BinaryOp::BitAnd {
                            ResolvedCall::BitAnd
                        } else {
                            ResolvedCall::BitOr
                        };
                        let Some(pilot_op) = pointwise_op(call) else {
                            unreachable!("BitAnd/BitOr are declared in ops::with_pilot_expr_ops!");
                        };
                        self.ops.push(pilot_op);
                        return Ok(call.returns_bool(&[lhs_bool, rhs_bool]));
                    }
                    BinaryOp::Shl => Op::Shl,
                    BinaryOp::Shr => Op::Shr,
                };
                self.ops.push(vm_op);
                Ok(false)
            }
            Expr::Cmp { op, lhs, rhs } => {
                self.lower(lhs)?;
                self.lower(rhs)?;
                self.ops.push(match op {
                    CmpOp::Lt => Op::Lt,
                    CmpOp::Le => Op::Le,
                    CmpOp::Gt => Op::Gt,
                    CmpOp::Ge => Op::Ge,
                    CmpOp::Eq => Op::Eq,
                    CmpOp::Ne => Op::Ne,
                });
                Ok(true)
            }
            Expr::Call { name, args } => {
                let resolved = ExprDialect::TileF32
                    .resolve_call(name, args.len())
                    .map_err(|e| e.with_span(self.span(name)))?;
                let spatial = match resolved {
                    ResolvedCall::FocalMax => Some(SpatialCall::Window(WindowStat::Max)),
                    ResolvedCall::FocalMin => Some(SpatialCall::Window(WindowStat::Min)),
                    ResolvedCall::FocalMean => Some(SpatialCall::Window(WindowStat::Mean)),
                    ResolvedCall::FocalStd => Some(SpatialCall::Window(WindowStat::Std)),
                    ResolvedCall::Dx => Some(SpatialCall::Gradient(Gradient::Dx)),
                    ResolvedCall::Dy => Some(SpatialCall::Gradient(Gradient::Dy)),
                    ResolvedCall::Grad => Some(SpatialCall::Gradient(Gradient::Magnitude)),
                    _ => None,
                };
                if let Some(call) = spatial {
                    return self.lower_spatial_call(name, call, args);
                }

                let mut arg_bools = [false; 3];
                for (i, arg) in args.iter().enumerate() {
                    let b = self.lower(arg)?;
                    if i < arg_bools.len() {
                        arg_bools[i] = b;
                    }
                }
                let Some(op) = pointwise_op(resolved) else {
                    unreachable!("handled above or rejected by ExprDialect::TileF32");
                };
                self.ops.push(op);
                Ok(resolved.returns_bool(&arg_bools[..args.len().min(3)]))
            }
        }
    }

    fn lower_spatial_call(
        &mut self,
        name: &str,
        call: SpatialCall,
        args: &[Expr<'_>],
    ) -> Result<bool, CompileError> {
        // Arity already validated by `ExprDialect::TileF32::resolve_call`.
        let op = match call {
            SpatialCall::Window(stat) => {
                let radius = match args[1] {
                    Expr::Num {
                        int_val: Some(r), ..
                    } => u8::try_from(r).ok().and_then(Radius::new),
                    _ => None,
                };
                let Some(radius) = radius else {
                    return Err(CompileError::new(
                        CompileErrorKind::InvalidArgument,
                        format!(
                            "'{}' radius must be a constant integer literal in 1..={}",
                            name.to_ascii_lowercase(),
                            Radius::MAX
                        ),
                    )
                    .with_span(self.span(name)));
                };
                SpatialOp::Window { stat, radius }
            }
            SpatialCall::Gradient(g) => SpatialOp::Gradient(g),
        };
        if !self.allow_spatial {
            return Err(spatial_not_allowed(op.name()).with_span(self.span(name)));
        }

        let saved_ops = std::mem::take(&mut self.ops);
        if let Err(e) = self.lower(&args[0]) {
            self.ops = saved_ops;
            return Err(e);
        }
        let input_ops = std::mem::replace(&mut self.ops, saved_ops);

        if self.stages.len() >= MAX_STAGES {
            return Err(
                CompileError::limit(Limit::Stages, self.stages.len() + 1, MAX_STAGES)
                    .with_span(self.span(name)),
            );
        }
        let stage_idx = self.stages.len() as u8;
        self.stages.push(Stage {
            op,
            input_ops,
            input_depth: 0,
            out_halo: 0,
        });
        self.ops.push(Op::LoadStage(stage_idx));
        Ok(false)
    }
}

#[cfg(test)]
mod tests;
