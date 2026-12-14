#[inline]
pub(super) fn eval_log2(x: Scalar) -> Scalar {
    if x > 0.0 { x.log2() } else { Scalar::NAN }
}

#[inline]
pub(crate) fn eval_sign(x: Scalar) -> Scalar {
    if x.is_nan() { Scalar::NAN } else if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 }
}

/// numpy's `minimum` and `maximum`: a NaN on either side is the answer.
pub(crate) fn minimum(a: Scalar, b: Scalar) -> Scalar {
    if a.is_nan() || b.is_nan() { Scalar::NAN } else { a.min(b) }
}

pub(crate) fn maximum(a: Scalar, b: Scalar) -> Scalar {
    if a.is_nan() || b.is_nan() { Scalar::NAN } else { a.max(b) }
}

/// Guarded tile-rendering division for scalar `Op::Div`.
#[inline(always)]
pub(crate) fn tile_div(n: Scalar, d: Scalar) -> Scalar {
    if d.abs() < Scalar::from(DIV_EPSILON) { Scalar::NAN } else { n / d }
}

/// NumPy's floating divmod. Subtract the fmod remainder *before* dividing:
/// a / b alone can round up to the next integer. Correct both results when
/// the remainder has the wrong sign, then snap the quotient to an integer.
#[inline]
fn divmod(a: Scalar, b: Scalar) -> (Scalar, Scalar) {
    if b == 0.0 {
        return (a / b, Scalar::NAN);
    }
    let mut r = a % b;
    let mut q = (a - r) / b;
    if r == 0.0 {
        r = (0.0 as Scalar).copysign(b);
    } else if (r < 0.0) != (b < 0.0) {
        r += b;
        q -= 1.0;
    }
    let quotient = if q == 0.0 {
        (0.0 as Scalar).copysign(a / b)
    } else {
        let floor = q.floor();
        if q - floor > 0.5 { floor + 1.0 } else { floor }
    };
    (quotient, r)
}

#[inline]
pub(super) fn floor_div(a: Scalar, b: Scalar) -> Scalar {
    divmod(a, b).0
}

#[inline]
pub(super) fn tile_mod(a: Scalar, b: Scalar) -> Scalar {
    if b.abs() < Scalar::from(DIV_EPSILON) { Scalar::NAN } else { divmod(a, b).1 }
}

/// Shared post-quotient `ModPow2` remainder for scalar (`q = a / c`) and row (`q = a * c.recip()`).
#[inline(always)]
pub(super) fn mod_pow2_finish(a: Scalar, c: Scalar, q: Scalar) -> Scalar {
    if a.is_finite() && !q.is_finite() {
        0.0
    } else if a < 0.0 && q == 0.0 {
        a + c
    } else {
        a - c * q.floor()
    }
}

#[inline(always)]
pub(super) fn eval_bit_binary(
    a: Scalar,
    b: Scalar,
    op_u: impl FnOnce(u32, u32) -> u32,
    op_i: impl FnOnce(i32, i32) -> i32,
) -> Scalar {
    if !a.is_finite() || !b.is_finite() {
        return Scalar::NAN;
    }
    if a >= 0.0 && b >= 0.0 && a < 4_294_967_296.0 && b < 4_294_967_296.0 {
        op_u(a as u32, b as u32) as Scalar
    } else if (-2_147_483_648.0..2_147_483_648.0).contains(&a)
        && (-2_147_483_648.0..2_147_483_648.0).contains(&b)
    {
        op_i(a as i32, b as i32) as Scalar
    } else {
        Scalar::NAN
    }
}

#[inline(always)]
pub(super) fn eval_bit_not_int(x: Scalar) -> Scalar {
    if !x.is_finite() {
        return Scalar::NAN;
    }
    if (-2_147_483_648.0..2_147_483_648.0).contains(&x) {
        !(x as i32) as Scalar
    } else if (0.0..4_294_967_296.0).contains(&x) {
        (!(x as u32) as i32) as Scalar
    } else {
        Scalar::NAN
    }
}

#[inline(always)]
pub(super) fn eval_shl(a: Scalar, b: Scalar) -> Scalar {
    if !a.is_finite() || !b.is_finite() || b < 0.0 || b.fract() != 0.0 {
        return Scalar::NAN;
    }
    if b >= 32.0 {
        return if (-2_147_483_648.0..4_294_967_296.0).contains(&a) {
            0.0
        } else {
            Scalar::NAN
        };
    }
    let k = b as u32;
    if (0.0..4_294_967_296.0).contains(&a) {
        (a as u32).wrapping_shl(k) as Scalar
    } else if (-2_147_483_648.0..0.0).contains(&a) {
        (a as i32).wrapping_shl(k) as Scalar
    } else {
        Scalar::NAN
    }
}

#[inline(always)]
pub(super) fn eval_shr(a: Scalar, b: Scalar) -> Scalar {
    if !a.is_finite() || !b.is_finite() || b < 0.0 || b.fract() != 0.0 {
        return Scalar::NAN;
    }
    if b >= 32.0 {
        return if (-2_147_483_648.0..4_294_967_296.0).contains(&a) {
            if a <= -1.0 { -1.0 } else { 0.0 }
        } else {
            Scalar::NAN
        };
    }
    let k = b as u32;
    if (0.0..4_294_967_296.0).contains(&a) {
        (a as u32).wrapping_shr(k) as Scalar
    } else if (-2_147_483_648.0..0.0).contains(&a) {
        (a as i32).wrapping_shr(k) as Scalar
    } else {
        Scalar::NAN
    }
}

#[inline(always)]
pub(super) fn eval_bit(x: Scalar, k: Scalar) -> Scalar {
    if !x.is_finite() || !k.is_finite() || !(0.0..32.0).contains(&k) || k.fract() != 0.0 {
        return Scalar::NAN;
    }
    let bit = k as u32;
    if (0.0..4_294_967_296.0).contains(&x) {
        if (((x as u32) >> bit) & 1) != 0 { 1.0 } else { 0.0 }
    } else if (-2_147_483_648.0..0.0).contains(&x) {
        if (((x as i32) >> bit) & 1) != 0 { 1.0 } else { 0.0 }
    } else {
        Scalar::NAN
    }
}

#[inline(always)]
pub(super) fn eval_sqrt_scalar(x: Scalar) -> Scalar {
    if x >= 0.0 { x.sqrt() } else { Scalar::NAN }
}

#[inline(always)]
pub(super) fn eval_ln_scalar(x: Scalar) -> Scalar {
    if x > 0.0 { x.ln() } else { Scalar::NAN }
}

#[inline(always)]
pub(super) fn eval_log10_scalar(x: Scalar) -> Scalar {
    if x > 0.0 { x.log10() } else { Scalar::NAN }
}

#[inline(always)]
pub(super) fn eval_log1p_scalar(x: Scalar) -> Scalar {
    if x > -1.0 { x.ln_1p() } else { Scalar::NAN }
}

#[inline(always)]
pub(super) fn eval_bitand_scalar(a: Scalar, b: Scalar) -> Scalar {
    eval_bit_binary(a, b, |x, y| x & y, |x, y| x & y)
}

#[inline(always)]
pub(super) fn eval_bitor_scalar(a: Scalar, b: Scalar) -> Scalar {
    eval_bit_binary(a, b, |x, y| x | y, |x, y| x | y)
}

#[inline(always)]
pub(super) fn eval_bitxor_scalar(a: Scalar, b: Scalar) -> Scalar {
    eval_bit_binary(a, b, |x, y| x ^ y, |x, y| x ^ y)
}

#[inline(always)]
pub(super) fn eval_ops_scalar(
    ops: &[Op],
    mut wide_literals: &[(usize, Scalar)],
    get_band: impl Fn(u8) -> Scalar,
    get_stage: impl Fn(u8) -> Scalar,
) -> Scalar {
    let mut stack = [0.0 as Scalar; MAX_VM_STACK];
    let mut sp = 0usize;
    let mut literal = |pc| {
        let &(index, value) = wide_literals.first()?;
        if index != pc {
            return None;
        }
        wide_literals = &wide_literals[1..];
        Some(value)
    };
    for (pc, &op) in ops.iter().enumerate() {
        dispatch_vm_scalar!(op, stack, sp, {
            Op::PushConst(c) => {
                stack[sp] = literal(pc).unwrap_or_else(|| Scalar::from(c));
                sp += 1;
            }
            Op::LoadBand(slot) => {
                stack[sp] = get_band(slot);
                sp += 1;
            }
            Op::LoadStage(stage_idx) => {
                stack[sp] = get_stage(stage_idx);
                sp += 1;
            }
            Op::Add => {
                sp -= 1;
                stack[sp - 1] += stack[sp];
            }
            Op::Sub => {
                sp -= 1;
                stack[sp - 1] -= stack[sp];
            }
            Op::Mul => {
                sp -= 1;
                stack[sp - 1] *= stack[sp];
            }
            // Tile-rendering division-by-zero policy: near-zero denominators (`|d| < 1e-12`)
            // yield `NaN` (transparent/nodata pixel) matching GPU WGSL backends.
            // Note: `NumexprProgram` intentionally uses IEEE-754 `f64` division +
            // NumPy `nan_to_num` (`1/0 -> f64::MAX`, `0/0 -> 0.0`) for TiTiler parity.
            Op::Div => {
                sp -= 1;
                stack[sp - 1] = tile_div(stack[sp - 1], stack[sp]);
            }
            Op::ModPow2(c) => {
                let a = stack[sp - 1];
                stack[sp - 1] = if let Some(divisor) = literal(pc) {
                    // Only the rounded f32 divisor is a power of two.
                    tile_mod(a, divisor)
                } else {
                    let c = Scalar::from(c.get());
                    mod_pow2_finish(a, c, a / c)
                };
            }
            Op::FloorDiv => {
                sp -= 1;
                stack[sp - 1] = floor_div(stack[sp - 1], stack[sp]);
            }
            Op::Mod => {
                sp -= 1;
                stack[sp - 1] = tile_mod(stack[sp - 1], stack[sp]);
            }
            Op::Pow => {
                sp -= 1;
                let a = stack[sp - 1];
                let b = stack[sp];
                stack[sp - 1] = eval_pow(a, b);
            }
            Op::BitNot => {
                let x = stack[sp - 1];
                stack[sp - 1] = if x.is_nan() {
                    Scalar::NAN
                } else if x == 0.0 {
                    1.0
                } else {
                    0.0
                };
            }
            Op::In(n) => {
                let k = n.usize();
                let base = sp - (k + 1);
                let x = stack[base];
                let mut res = if x.is_nan() { Scalar::NAN } else { 0.0 };
                if !x.is_nan() {
                    for i in 1..=k {
                        if x == stack[base + i] {
                            res = 1.0;
                            break;
                        }
                    }
                }
                sp = base + 1;
                stack[base] = res;
            }
            Op::Neg => {
                stack[sp - 1] = -stack[sp - 1];
            }
            Op::Clip => {
                let hi = stack[sp - 1];
                let lo = stack[sp - 2];
                sp -= 2;
                let x = stack[sp - 1];
                stack[sp - 1] = if x.is_nan() || lo.is_nan() || hi.is_nan() {
                    Scalar::NAN
                } else {
                    let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
                    x.clamp(a, b)
                };
            }
            Op::Lt | Op::Le | Op::Gt | Op::Ge | Op::Eq | Op::Ne => {
                let cmp = match op {
                    Op::Lt => CmpOp::Lt,
                    Op::Le => CmpOp::Le,
                    Op::Gt => CmpOp::Gt,
                    Op::Ge => CmpOp::Ge,
                    Op::Eq => CmpOp::Eq,
                    _ => CmpOp::Ne,
                };
                sp -= 1;
                let (a, b) = (stack[sp - 1], stack[sp]);
                stack[sp - 1] = if a.is_nan() || b.is_nan() {
                    Scalar::NAN
                } else if cmp.eval(a, b) {
                    1.0
                } else {
                    0.0
                };
            }
            Op::Where => {
                let b = stack[sp - 1];
                let a = stack[sp - 2];
                sp -= 2;
                let cond = stack[sp - 1];
                stack[sp - 1] = if cond.is_nan() {
                    Scalar::NAN
                } else if cond != 0.0 {
                    a
                } else {
                    b
                };
            }
            Op::IsFinite => {
                stack[sp - 1] = if stack[sp - 1].is_finite() { 1.0 } else { 0.0 };
            }
            Op::IsNan => {
                stack[sp - 1] = if stack[sp - 1].is_nan() { 1.0 } else { 0.0 };
            }
            Op::IsInf => {
                stack[sp - 1] = if stack[sp - 1].is_infinite() { 1.0 } else { 0.0 };
            }
            Op::Median(n) => {
                let k = n.usize();
                let base = sp - k;
                let mut tmp = [0.0 as Scalar; MAX_EXPR_BANDS];
                let mut has_nan = false;
                for i in 0..k {
                    let v = stack[base + i];
                    if v.is_nan() {
                        has_nan = true;
                        break;
                    }
                    tmp[i] = v;
                }
                sp = base + 1;
                stack[base] = if has_nan || k == 0 {
                    Scalar::NAN
                } else {
                    let slice = &mut tmp[..k];
                    slice.sort_unstable_by(Scalar::total_cmp);
                    if k % 2 == 1 {
                        slice[k / 2]
                    } else {
                        slice[k / 2 - 1].midpoint(slice[k / 2])
                    }
                };
            }
            Op::Var(n) | Op::Std(n) => {
                let k = n.usize();
                let base = sp - k;
                let mut has_nan = false;
                for i in 0..k {
                    if stack[base + i].is_nan() {
                        has_nan = true;
                        break;
                    }
                }
                let vals = &stack[base..base + k];
                sp = base + 1;
                stack[base] = if has_nan || k == 0 {
                    Scalar::NAN
                } else if k == 1 {
                    if vals[0].is_finite() { 0.0 } else { Scalar::NAN }
                } else {
                    let (var, scale) = variance_parts(vals);
                    if matches!(op, Op::Std(_)) {
                        (var.sqrt() * scale) as Scalar
                    } else {
                        (var * scale * scale) as Scalar
                    }
                };
            }
        });
    }
    if sp > 0 { stack[sp - 1] } else { Scalar::NAN }
}


/// Exact power of two `2^exp` for normal `f64` exponents (`-1022..=1023`).
#[inline]
fn pow2_f64(exp: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&exp));
    f64::from_bits(((exp + 1023) as u64) << 52)
}

/// Unbiased base-2 exponent of a positive finite `f64` (`-1074..=1023`).
#[inline]
fn f64_exponent(x: f64) -> i32 {
    debug_assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased != 0 {
        biased - 1023
    } else {
        // Subnormal: value is mantissa * 2^-1074 with 1 <= mantissa < 2^52.
        let mantissa = bits & ((1u64 << 52) - 1);
        -1074 + (63 - mantissa.leading_zeros() as i32)
    }
}

/// Population variance of non-NaN `vals` (len >= 2) as `(var, scale)`, where the
/// true variance is `var * scale * scale`. Computes deviations relative to the
/// first sample so constant and large-offset inputs stay accurate, then scales
/// by an exact power-of-two factor (`2^-p` in, `2^p` out, with `p` clamped to
/// normal `f64` exponents `-1022..=1022`) before averaging and squaring so
/// subnormal deviations never round prematurely, reciprocals never overflow,
/// and large magnitudes never overflow intermediate sums or squares.
/// Falls back to exact power-of-two input scaling if differences overflow `f64`.
pub(super) fn variance_parts(vals: &[Scalar]) -> (f64, f64) {
    if vals.iter().any(|&v| !f64::from(v).is_finite()) {
        return (f64::NAN, 1.0);
    }
    let n = vals.len() as f64;
    let anchor = f64::from(vals[0]);
    let max_delta = vals
        .iter()
        .fold(0.0f64, |m, &v| m.max((f64::from(v) - anchor).abs()));
    if max_delta == 0.0 {
        return (0.0, 1.0);
    }
    if max_delta.is_finite() {
        let p = f64_exponent(max_delta).clamp(-1022, 1022);
        let scale_in = pow2_f64(-p);
        let scale_out = pow2_f64(p);
        let mean_delta_s: f64 = vals
            .iter()
            .map(|&v| (f64::from(v) - anchor) * scale_in)
            .sum::<f64>()
            / n;
        let sq: f64 = vals
            .iter()
            .map(|&v| {
                let d = (f64::from(v) - anchor) * scale_in - mean_delta_s;
                d * d
            })
            .sum();
        return (sq / n, scale_out);
    }
    let max_abs = vals.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
    let p = f64_exponent(max_abs).clamp(-1022, 1022);
    let scale_in = pow2_f64(-p);
    let scale_out = pow2_f64(p);
    let anchor_s = anchor * scale_in;
    let mean_delta_s: f64 = vals
        .iter()
        .map(|&v| f64::from(v) * scale_in - anchor_s)
        .sum::<f64>()
        / n;
    let sq: f64 = vals
        .iter()
        .map(|&v| {
            let d = (f64::from(v) * scale_in - anchor_s) - mean_delta_s;
            d * d
        })
        .sum();
    (sq / n, scale_out)
}
