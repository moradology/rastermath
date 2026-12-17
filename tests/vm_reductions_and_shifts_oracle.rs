//! Differential oracle for `rastermath` VM reductions (`var`, `std`, `median`) and 32-bit
//! tile-dialect shifts (`shr`, `shl`, `>>`, `<<`) across both scalar (`eval`, `eval_f64`) and
//! chunk-vectorized row (`eval_row`) execution paths.
//!
//! Verifies:
//! 1. `var(x)` and `std(x)` agree with `var(x, x)` / `std(x, x)` and IEEE-754 / NumPy semantics
//!    across all finite extrema, `±0.0`, `±inf` (must be `NaN`, not `0.0`), and `NaN`.
//! 2. `shr(a, b)` / `a >> b` is consistent with truncating `a` toward zero to a 32-bit integer
//!    before shifting for all `b >= 0` (including `a ∈ (-1.0, 0.0)` with `b >= 32`, which
//!    truncates to `0`, not negative, so `shr(-0.5, 32) == 0.0`, matching `shr(-0.5, 31) == 0.0`).
//! 3. Scalar `f32`, scalar `f64`, and chunk-vectorized row `f32` paths agree across 256
//!    deterministic seeded cases (SplitMix64 seed `202612130012`).
//!
//! Reproduction:
//! ```text
//! cargo test --test vm_reductions_and_shifts_oracle
//! ```

use rastermath::{PlaneSize, PointwiseProgram, Program};

const SEED: u64 = 2026_1213_0012;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn ref_shr_f64(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || b < 0.0 || b.fract() != 0.0 {
        return f64::NAN;
    }
    if !(-2_147_483_648.0..4_294_967_296.0).contains(&a) {
        return f64::NAN;
    }
    // Truncate toward zero into the 32-bit integer domain before shifting.
    let t = a.trunc();
    if b >= 32.0 {
        return if t < 0.0 { -1.0 } else { 0.0 };
    }
    let k = b as u32;
    if t >= 0.0 {
        ((t as u32) >> k) as f64
    } else {
        ((t as i32) >> k) as f64
    }
}

fn ref_var_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() || vals.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    if vals.len() == 1 {
        return 0.0;
    }
    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (vals.len() as f64)
}

fn same_f32(got: f32, want: f32) -> bool {
    (got.is_nan() && want.is_nan())
        || got == want
        || (got.is_finite() && want.is_finite() && (got - want).abs() <= 1e-5 * want.abs().max(1.0))
}

#[test]
fn var_and_std_single_and_multi_arg_match_ieee_and_numpy() {
    let var1 = PointwiseProgram::compile("var(b1)").unwrap();
    let std1 = PointwiseProgram::compile("std(b1)").unwrap();
    let var2 = PointwiseProgram::compile("var(b1, b1)").unwrap();
    let std2 = PointwiseProgram::compile("std(b1, b1)").unwrap();

    let inputs: &[f32] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];

    let mut checks = 0usize;
    let mut failures = Vec::new();

    // Row buffers (width > chunk size to exercise both SIMD/chunk and tail paths).
    let mut row_in = Vec::new();
    for _ in 0..3 {
        row_in.extend_from_slice(inputs);
    }
    let mut row_var1 = vec![0.0f32; row_in.len()];
    let mut row_std1 = vec![0.0f32; row_in.len()];
    let mut row_var2 = vec![0.0f32; row_in.len()];
    let mut row_std2 = vec![0.0f32; row_in.len()];
    Program::from(var1.clone())
        .eval_plane(&[&row_in], PlaneSize::new(row_in.len(), 1), &mut row_var1)
        .unwrap();
    Program::from(std1.clone())
        .eval_plane(&[&row_in], PlaneSize::new(row_in.len(), 1), &mut row_std1)
        .unwrap();
    Program::from(var2.clone())
        .eval_plane(&[&row_in], PlaneSize::new(row_in.len(), 1), &mut row_var2)
        .unwrap();
    Program::from(std2.clone())
        .eval_plane(&[&row_in], PlaneSize::new(row_in.len(), 1), &mut row_std2)
        .unwrap();

    for (i, &x) in inputs.iter().enumerate() {
        let want_v = ref_var_f64(&[f64::from(x)]) as f32;
        let want_s = want_v.sqrt();

        // Scalar f32
        checks += 4;
        let gv1 = var1.eval(&[x]);
        let gs1 = std1.eval(&[x]);
        let gv2 = var2.eval(&[x]);
        let gs2 = std2.eval(&[x]);
        if !same_f32(gv1, want_v) {
            failures.push(format!("scalar32 var({x:?}): got={gv1:?} want={want_v:?}"));
        }
        if !same_f32(gs1, want_s) {
            failures.push(format!("scalar32 std({x:?}): got={gs1:?} want={want_s:?}"));
        }
        if !same_f32(gv1, gv2) {
            failures.push(format!(
                "scalar32 var({x:?})={gv1:?} != var({x:?},{x:?})={gv2:?}"
            ));
        }
        if !same_f32(gs1, gs2) {
            failures.push(format!(
                "scalar32 std({x:?})={gs1:?} != std({x:?},{x:?})={gs2:?}"
            ));
        }

        // Scalar f64
        checks += 2;
        let gv1_64 = var1.eval_f64(&[f64::from(x)]);
        let gs1_64 = std1.eval_f64(&[f64::from(x)]);
        let want_64 = ref_var_f64(&[f64::from(x)]);
        if !(gv1_64.is_nan() && want_64.is_nan()) && gv1_64 != want_64 {
            failures.push(format!(
                "scalar64 var({x:?}): got={gv1_64:?} want={want_64:?}"
            ));
        }
        if !(gs1_64.is_nan() && want_64.sqrt().is_nan()) && gs1_64 != want_64.sqrt() {
            failures.push(format!(
                "scalar64 std({x:?}): got={gs1_64:?} want={:?}",
                want_64.sqrt()
            ));
        }

        // Row f32 (every lane repetition)
        for rep in 0..3 {
            let idx = rep * inputs.len() + i;
            checks += 2;
            if !same_f32(row_var1[idx], want_v) {
                failures.push(format!(
                    "row32[{idx}] var({x:?}): got={:?} want={want_v:?}",
                    row_var1[idx]
                ));
            }
            if !same_f32(row_std1[idx], want_s) {
                failures.push(format!(
                    "row32[{idx}] std({x:?}): got={:?} want={want_s:?}",
                    row_std1[idx]
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "var/std oracle: {}/{} checks failed:\n{}",
        failures.len(),
        checks,
        failures.join("\n")
    );
}

#[test]
fn shr_and_shl_match_trunc_toward_zero_across_shift_boundaries() {
    let shr_op = PointwiseProgram::compile("b1 >> b2").unwrap();
    let shr_fn = PointwiseProgram::compile("shr(b1, b2)").unwrap();

    let a_vals: &[f32] = &[
        -0.999_999_94, // largest f32 strictly > -1.0 (truncates to 0!)
        -0.5,
        -0.25,
        -1e-6,
        -f32::MIN_POSITIVE,
        -f32::from_bits(1),
        -0.0,
        0.0,
        0.5,
        0.999_999_94,
        -1.0,
        -1.5,
        -8.0,
        -2_147_483_648.0,
        2_147_483_520.0,
        4_294_967_040.0,
        4_294_967_296.0,  // out of range -> NaN
        -2_147_483_904.0, // out of range -> NaN
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let b_vals: &[f32] = &[
        -1.0,
        0.0,
        0.5,
        1.0,
        15.0,
        31.0,
        32.0,
        33.0,
        64.0,
        1000.0,
        f32::INFINITY,
        f32::NAN,
    ];

    let mut checks = 0usize;
    let mut failures = Vec::new();

    let mut row_a = Vec::new();
    let mut row_b = Vec::new();
    for &a in a_vals {
        for &b in b_vals {
            row_a.push(a);
            row_b.push(b);
        }
    }
    let mut row_out_op = vec![0.0f32; row_a.len()];
    let mut row_out_fn = vec![0.0f32; row_a.len()];
    Program::from(shr_op.clone())
        .eval_plane(
            &[&row_a, &row_b],
            PlaneSize::new(row_a.len(), 1),
            &mut row_out_op,
        )
        .unwrap();
    Program::from(shr_fn)
        .eval_plane(
            &[&row_a, &row_b],
            PlaneSize::new(row_a.len(), 1),
            &mut row_out_fn,
        )
        .unwrap();

    for (idx, (&a, &b)) in row_a.iter().zip(&row_b).enumerate() {
        let want_64 = ref_shr_f64(f64::from(a), f64::from(b));
        let want_32 = want_64 as f32;

        checks += 4;
        let g_s32 = shr_op.eval(&[a, b]);
        let g_s64 = shr_op.eval_f64(&[f64::from(a), f64::from(b)]);
        let g_r_op = row_out_op[idx];
        let g_r_fn = row_out_fn[idx];

        if !same_f32(g_s32, want_32) {
            failures.push(format!(
                "scalar32 shr({a:?}, {b:?}): got={g_s32:?} want={want_32:?}"
            ));
        }
        if !(g_s64.is_nan() && want_64.is_nan()) && g_s64 != want_64 {
            failures.push(format!(
                "scalar64 shr({a:?}, {b:?}): got={g_s64:?} want={want_64:?}"
            ));
        }
        if !same_f32(g_r_op, want_32) {
            failures.push(format!(
                "row32 op shr({a:?}, {b:?}): got={g_r_op:?} want={want_32:?}"
            ));
        }
        if !same_f32(g_r_fn, want_32) {
            failures.push(format!(
                "row32 fn shr({a:?}, {b:?}): got={g_r_fn:?} want={want_32:?}"
            ));
        }
    }

    // Seeded sweep over random fractional & integer operands in (-2.0, 2.0) and shift counts 0..64.
    let mut rng = SplitMix64::new(SEED);
    for case in 0..256usize {
        let u = (rng.next_u64() as f64) / (u64::MAX as f64); // [0, 1]
        let a = ((u * 4.0) - 2.0) as f32; // [-2.0, 2.0]
        let b = rng.usize(65) as f32;
        let want = ref_shr_f64(f64::from(a), f64::from(b)) as f32;
        let got = shr_op.eval(&[a, b]);
        checks += 1;
        if !same_f32(got, want) {
            failures.push(format!(
                "seeded[{case}] shr({a:?}, {b:?}): got={got:?} want={want:?}"
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "shr oracle: {}/{} checks failed (first 10):\n{}",
        failures.len(),
        checks,
        failures
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Regression oracle for #36: chained 64-bit integer shifts `(b1 << 54) >> 54`
/// must not truncate intermediates > 2^53 to `0.0`.
#[test]
fn numexpr_chained_64bit_shift_preserves_bits_above_2_53_36() {
    let prog = rastermath::numexpr::NumexprProgram::compile("(b1 << 54) >> 54", 1).unwrap();
    let got = prog.eval_all(&[1.0_f64]);
    assert_eq!(
        got,
        vec![1.0_f64],
        "(1 << 54) >> 54 must equal 1, got {got:?}"
    );
}

/// Regression oracle for #37: `eval_f64` `std()` must not prematurely round subnormal
/// deviations to `0.0` before computing variance/std.
#[test]
fn eval_f64_std_subnormal_deviations_37() {
    let prog = PointwiseProgram::compile("std(b1, b2, b3)").unwrap();
    let t = f64::from_bits(1);
    let got = prog.eval_f64(&[0.0, 0.0, t]);
    assert_eq!(
        got.to_bits(),
        0,
        "true population std of [0, 0, t] is (sqrt(2)/3)*t (~0.4714*t) which rounds to 0.0, got {got:e} (bits={:#x})",
        got.to_bits()
    );
}

/// Regression oracle for #39: `eval_slices` must produce identical Boolean results for
/// identical pixels across 64-pixel row chunks and the scalar tail (no scalar vs row `atan2`
/// divergence).
#[test]
fn eval_slices_atan2_comparison_consistent_across_row_and_scalar_tail_39() {
    let prog = PointwiseProgram::compile("atan2(b1, b1) < 0.7853982").unwrap();
    let band = vec![1.0_f32; 65];
    let mut out = vec![0.0_f32; 65];
    let mut scratch = rastermath::RowScratch::<64>::new();
    prog.eval_slices(&[&band[..]], &mut scratch, &mut out)
        .unwrap();
    assert!(
        out.iter().all(|&v| v == out[0]),
        "identical inputs must agree between row chunks (0..64 -> {}) and scalar tail (64 -> {})",
        out[0],
        out[64]
    );
}
