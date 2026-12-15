//! Scalar-vs-row evaluator parity check shared by the `row_parity` fuzz target
//! (`fuzz/fuzz_targets/row_parity.rs`) and the `tests/row_parity.rs` corpus replay, which
//! also runs on `wasm32-wasip1` with and without `simd128`.
//!
//! Input layout: byte 0 selects an expression, byte 1 selects a row width, and the remaining
//! bytes are little-endian `f32` bit patterns (NaN payloads, ±0, subnormals, ...) cycled to
//! fill every band row.
//!
//! Invariant: for every pixel, the row evaluator (`eval_row`, with a fresh and with a reused
//! scratch) agrees with the scalar evaluator (`eval`). Without explicit SIMD kernels the agreement must be
//! bit-exact (any NaN payload matches any NaN), with one documented exception: `arctan2` /
//! `atan2` rows use the `fast_atan2_f32` polynomial while the scalar path uses libm. Those,
//! and every result when `wasm32` `simd128` kernels are compiled in, may differ by the
//! documented row-kernel tolerance `2e-6 * max(|scalar|, 1)` with matching sign; NaN-ness
//! and infinities must still match exactly.

#![allow(dead_code)]

use rastermath::{PointwiseProgram, RowScratch};

/// Row widths exercised: every width 1–9 plus the 16- and 64-wide chunk paths.
pub(crate) const WIDTHS: &[usize] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 64];

/// Hand-written expressions covering non-pilot VM ops and composed arithmetic.
const BASE_EXPRS: &[&str] = &[
    "b1",
    "b1 + b2",
    "b1 - b2",
    "b1 * b2",
    "b1 / b2",
    "(b2 - b1) / (b2 + b1)",
    "b1 + 2.5",
    "b1 % b2",
    "b1 % 8",
    "b1 % 0.5",
    "b1 // b2",
    "b1 ** b2",
    "b1 ** 2",
    "b1 ** -3",
    "b1 ^ 0.5",
    "-b1",
    "~(b1 > 0)",
    "~b1",
    "b1 & b2",
    "b1 | b2",
    "xor(b1, b2)",
    "b1 << 3",
    "b1 >> b2",
    "bit(b1, 3)",
    "b1 < b2",
    "b1 <= b2",
    "b1 > b2",
    "b1 >= b2",
    "b1 == b2",
    "b1 != b2",
    "where(b1 > b2, b1, b2)",
    "where(isnan(b1), b2, b1)",
    "isfinite(b1) + isinf(b2)",
    "in(b1, 1, 2, b2)",
    "clip(b1, b2, b3)",
    "median(b1, b2, b3)",
    "median(b1, b2, b3, b4)",
    "std(b1, b2, b3)",
    "var(b1, b2)",
    "where(b1 > 0, sqrt(b1), log(-b1)) * b2 - b3 / (b4 + 1)",
    "((b1 + b2) * (b3 - b4)) / ((b1 - b2) * (b3 + b4))",
];

/// All expressions: [`BASE_EXPRS`] plus every declared pilot operation spelling.
pub(crate) fn exprs() -> Vec<String> {
    let mut out: Vec<String> = BASE_EXPRS.iter().map(|s| s.to_string()).collect();
    for op in rastermath::conformance::PILOT_EXPR_CASES {
        out.push(op.call(op.name));
        for alias in op.tile_aliases {
            out.push(op.call(alias));
        }
    }
    out
}

const EXPLICIT_SIMD: bool = cfg!(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-scalar")
));

/// Whether `expr`'s row kernels are allowed the documented approximation tolerance.
pub(crate) fn approximate(expr: &str) -> bool {
    (EXPLICIT_SIMD && uses_simd_approximation(expr))
        || expr.contains("atan2")
        || expr.contains("arctan2")
}

/// Whether `expr` can reach a `simd128` transcendental kernel (polynomial approximations).
/// Exact operations (loads, arithmetic, comparisons, `sqrt`, ...) must stay bit-exact.
pub(crate) fn uses_simd_approximation(expr: &str) -> bool {
    const NAMES: [&str; 8] = ["exp", "log", "ln", "sin", "cos", "tan", "db", "pow"];
    NAMES.iter().any(|n| expr.contains(n)) || expr.contains("**") || expr.contains('^')
}

fn parity_ok(scalar: f32, row: f32, approx: bool) -> bool {
    if scalar.is_nan() || row.is_nan() {
        return scalar.is_nan() && row.is_nan();
    }
    if scalar.to_bits() == row.to_bits() {
        return true;
    }
    approx
        && scalar.is_finite()
        && row.is_finite()
        && scalar.is_sign_negative() == row.is_sign_negative()
        && (row - scalar).abs() <= 2e-6 * scalar.abs().max(1.0)
}

/// Decode `data` and assert scalar/row parity, panicking on any mismatch.
pub(crate) fn check(data: &[u8], exprs: &[String]) {
    let [sel, w, rest @ ..] = data else {
        return;
    };
    let expr = &exprs[*sel as usize % exprs.len()];
    let width = WIDTHS[*w as usize % WIDTHS.len()];
    let values: Vec<f32> = rest
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let prog = PointwiseProgram::compile(expr).unwrap_or_else(|e| panic!("{expr}: {e}"));
    match width {
        1 => run::<1>(&prog, expr, &values),
        2 => run::<2>(&prog, expr, &values),
        3 => run::<3>(&prog, expr, &values),
        4 => run::<4>(&prog, expr, &values),
        5 => run::<5>(&prog, expr, &values),
        6 => run::<6>(&prog, expr, &values),
        7 => run::<7>(&prog, expr, &values),
        8 => run::<8>(&prog, expr, &values),
        9 => run::<9>(&prog, expr, &values),
        16 => run::<16>(&prog, expr, &values),
        64 => run::<64>(&prog, expr, &values),
        _ => unreachable!(),
    }
}

pub(crate) fn run<const N: usize>(prog: &PointwiseProgram, expr: &str, values: &[f32]) {
    let nb = prog.bands().len();
    let mut rows = vec![[0.0f32; N]; nb];
    if !values.is_empty() {
        for (i, v) in rows.iter_mut().flat_map(|r| r.iter_mut()).enumerate() {
            *v = values[i % values.len()];
        }
    }
    let mut row_out = [0.0f32; N];
    prog.eval_row(&rows, &mut RowScratch::new(), &mut row_out);
    // A scratch left dirty by an earlier row must not leak into the next.
    let mut scratch = RowScratch::new();
    let mut scratch_out = [0.0f32; N];
    prog.eval_row(&rows, &mut scratch, &mut scratch_out);
    prog.eval_row(&rows, &mut scratch, &mut scratch_out);
    let slices: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
    let mut slice_out = [0.0f32; N];
    prog.eval_slices(&slices, &mut RowScratch::new(), &mut slice_out)
        .unwrap();
    let mask: [u8; N] = std::array::from_fn(|i| [255, 0, 1][i % 3]);
    let mut masked = [0.0f32; N];
    prog.eval_slices_masked(&slices, &mask, &mut masked)
        .unwrap();
    let approx = approximate(expr);
    let mut px_bands = vec![0.0f32; nb];
    for px in 0..N {
        for (b, row) in rows.iter().enumerate() {
            px_bands[b] = row[px];
        }
        let scalar = prog.eval(&px_bands);
        let expected = if mask[px] == 0 { f32::NAN } else { scalar };
        assert!(
            parity_ok(expected, masked[px], approx),
            "{expr} masked width {N} px {px}: {expected} vs {}",
            masked[px]
        );
        for (name, got) in [
            ("eval_row", row_out[px]),
            ("eval_row (reused scratch)", scratch_out[px]),
            ("eval_slices", slice_out[px]),
        ] {
            assert!(
                parity_ok(scalar, got, approx),
                "{expr} width {N} px {px} bands {:?} (bits {:08x?}): scalar {scalar} ({:08x}) vs {name} {got} ({:08x})",
                px_bands,
                px_bands.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                scalar.to_bits(),
                got.to_bits(),
            );
        }
    }
}
