//! Arithmetic-only pointwise plans. Keep the original bytecode for scalar, f64 and GPU use.
use super::{DIV_EPSILON, MAX_VM_STACK, Op, scalar32};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Plan {
    Difference(u8, u8),
    Affine(u8, f32, f32),
    Clip(u8, f32, f32),
    Arithmetic,
}

impl Plan {
    pub(super) fn recognize(ops: &[Op]) -> Option<Self> {
        use Op::*;
        Some(match *ops {
            [
                LoadBand(a),
                LoadBand(b),
                Sub,
                LoadBand(c),
                LoadBand(d),
                Add,
                Div,
            ] if (a, b) == (c, d) || (a, b) == (d, c) => Self::Difference(a, b),
            [LoadBand(a), PushConst(k), Mul, PushConst(t), Add]
            | [PushConst(k), LoadBand(a), Mul, PushConst(t), Add] => Self::Affine(a, k, t),
            [LoadBand(a), PushConst(k), Mul, PushConst(t), Sub] => Self::Affine(a, k, -t),
            [LoadBand(a), PushConst(lo), PushConst(hi), Clip] => Self::Clip(a, lo, hi),
            _ if ops.iter().all(|op| {
                matches!(
                    op,
                    LoadBand(_) | PushConst(_) | Add | Sub | Mul | Div | Neg | Clip
                )
            }) =>
            {
                Self::Arithmetic
            }
            _ => return None,
        })
    }

    pub(super) fn run(self, ops: &[Op], bands: &[&[f32]], valid: Option<&[u8]>, out: &mut [f32]) {
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if out.len() >= 8 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime detection above includes OS support for AVX registers.
            return unsafe { self.avx2(ops, bands, valid, out) };
        }
        self.dispatch::<4>(ops, bands, valid, out)
    }

    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2(self, ops: &[Op], bands: &[&[f32]], valid: Option<&[u8]>, out: &mut [f32]) {
        self.dispatch::<8>(ops, bands, valid, out)
    }

    // Fixed-width array operations lower to NEON / simd128 / AVX2 with the target
    // enabled. Inline closures so they inherit the AVX2 target feature.
    // No alignment assumptions, approximate reciprocals or FMA contraction.
    #[inline(always)]
    fn dispatch<const W: usize>(
        self,
        ops: &[Op],
        bands: &[&[f32]],
        valid: Option<&[u8]>,
        out: &mut [f32],
    ) {
        if out.len() < W {
            let mut stack = [[0.; 1]; MAX_VM_STACK];
            for (x, v) in out.iter_mut().enumerate() {
                *v = if valid.is_some_and(|m| m[x] == 0) {
                    f32::NAN
                } else {
                    arithmetic(ops, bands, x, &mut stack)[0]
                };
            }
            return;
        }
        match self {
            Self::Difference(a, b) => {
                let a = bands[a as usize];
                let b = bands[b as usize];
                blocks::<W>(
                    valid,
                    out,
                    #[inline(always)]
                    |x| {
                        let a = &a[x..x + W];
                        let b = &b[x..x + W];
                        let mut v = [0.; W];
                        for i in 0..W {
                            // Guard the divisor before dividing to keep SIMD lanes in lockstep.
                            let d = a[i] + b[i];
                            let d = if d.abs() < DIV_EPSILON { f32::NAN } else { d };
                            v[i] = (a[i] - b[i]) / d;
                        }
                        v
                    },
                );
            }
            Self::Affine(a, k, t) => {
                let a = bands[a as usize];
                blocks::<W>(
                    valid,
                    out,
                    #[inline(always)]
                    |x| {
                        let a = &a[x..x + W];
                        let mut v = [0.; W];
                        for i in 0..W {
                            v[i] = a[i] * k + t;
                        }
                        v
                    },
                );
            }
            Self::Clip(a, lo, hi) => {
                let a = bands[a as usize];
                blocks::<W>(
                    valid,
                    out,
                    #[inline(always)]
                    |x| {
                        let a = &a[x..x + W];
                        let mut v = [0.; W];
                        for i in 0..W {
                            v[i] = scalar32::clip(a[i], lo, hi);
                        }
                        v
                    },
                );
            }
            // Amortize opcode dispatch across multiple vectors on long rows.
            Self::Arithmetic if out.len() >= 32 => general::<32>(ops, bands, valid, out),
            Self::Arithmetic => general::<W>(ops, bands, valid, out),
        }
    }
}

#[inline(always)]
fn general<const W: usize>(ops: &[Op], bands: &[&[f32]], valid: Option<&[u8]>, out: &mut [f32]) {
    let mut stack = [[0.; W]; MAX_VM_STACK];
    blocks::<W>(
        valid,
        out,
        #[inline(always)]
        |x| arithmetic(ops, bands, x, &mut stack),
    );
}

// Re-evaluate an overlapping final vector for short tails. The inputs
// cannot alias the mutable destination, and all slices cover out.len().
#[inline(always)]
fn blocks<const W: usize>(
    valid: Option<&[u8]>,
    out: &mut [f32],
    mut eval: impl FnMut(usize) -> [f32; W],
) {
    let n = out.len();
    let (chunks, tail) = out.as_chunks_mut::<W>();
    for (j, dst) in chunks.iter_mut().enumerate() {
        let start = j * W;
        *dst = masked(eval(start), valid, start);
    }
    if !tail.is_empty() {
        out[n - W..].copy_from_slice(&masked(eval(n - W), valid, n - W));
    }
}

#[inline(always)]
fn masked<const W: usize>(values: [f32; W], valid: Option<&[u8]>, start: usize) -> [f32; W] {
    if let Some(mask) = valid {
        let mask = &mask[start..start + W];
        std::array::from_fn(|i| if mask[i] == 0 { f32::NAN } else { values[i] })
    } else {
        values
    }
}

// General RPN expressions need only a vector per live stack slot. The validator
// bounds depth and checks operand counts before plan selection.
#[inline(always)]
fn arithmetic<const W: usize>(
    ops: &[Op],
    bands: &[&[f32]],
    x: usize,
    stack: &mut [[f32; W]; MAX_VM_STACK],
) -> [f32; W] {
    let mut sp = 0;
    for &op in ops {
        match op {
            Op::LoadBand(s) => {
                stack[sp].copy_from_slice(&bands[s as usize][x..x + W]);
                sp += 1;
            }
            Op::PushConst(c) => {
                stack[sp] = [c; W];
                sp += 1;
            }
            Op::Neg => stack[sp - 1] = stack[sp - 1].map(|v| -v),
            Op::Clip => {
                sp -= 2;
                stack[sp - 1] = std::array::from_fn(|i| {
                    scalar32::clip(stack[sp - 1][i], stack[sp][i], stack[sp + 1][i])
                });
            }
            _ => {
                sp -= 1;
                let a = stack[sp - 1];
                let b = stack[sp];
                stack[sp - 1] = match op {
                    Op::Add => std::array::from_fn(|i| a[i] + b[i]),
                    Op::Sub => std::array::from_fn(|i| a[i] - b[i]),
                    Op::Mul => std::array::from_fn(|i| a[i] * b[i]),
                    Op::Div => std::array::from_fn(|i| scalar32::tile_div(a[i], b[i])),
                    _ => unreachable!(),
                };
            }
        }
    }
    stack[0]
}
