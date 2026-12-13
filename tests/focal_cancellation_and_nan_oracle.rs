//! Deterministic exact-arithmetic and NaN-propagation oracle for 2D focal operators.
//!
//! Reference:
//! - Exact Shewchuk floating-point expansion sum for `focal_mean` (immune to cancellation up to
//!   the full `f32` exponent span), plus translation invariance across Van Herk / Gil–Werman
//!   block boundaries (`k = 2 * radius + 1`).
//! - Documented `Gradient::Magnitude` contract: `NaN` at the centre or at any weighted 3x3
//!   neighbour must yield `NaN` (not `+inf` via IEEE `hypot(±inf, NaN)`).
//!
//! Seed: `202612130412` (SplitMix64).
//!
//! Replay:
//! ```text
//! cargo test --test focal_cancellation_and_nan_oracle
//! ```
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rastermath::{Gradient, PlaneScratch, Radius, SpatialOp, WindowStat};

const SEED: u64 = 2026_1213_0412;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn usize(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }
}

/// Independent exact floating-point sum using a Shewchuk non-overlapping expansion.
fn exact_f64_sum(values: &[f64]) -> f64 {
    let mut parts: Vec<f64> = Vec::with_capacity(values.len());
    for &v in values {
        let mut x = v;
        let mut next = 0usize;
        for i in 0..parts.len() {
            let mut y = parts[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                parts[next] = lo;
                next += 1;
            }
            x = hi;
        }
        parts.truncate(next);
        parts.push(x);
    }
    parts.into_iter().sum()
}

fn exact_window_mean(src: &[f32], padded_w: usize, px: usize, py: usize, r: usize) -> f32 {
    let k = 2 * r + 1;
    let mut vals = Vec::with_capacity(k * k);
    for dy in 0..k {
        let row = (py + dy) * padded_w;
        for dx in 0..k {
            let v = src[row + px + dx];
            if v.is_finite() {
                vals.push(f64::from(v));
            }
        }
    }
    if vals.is_empty() {
        f32::NAN
    } else {
        (exact_f64_sum(&vals) / (vals.len() as f64)) as f32
    }
}

#[test]
fn focal_mean_exact_cancellation_and_translation_invariance_oracle() {
    let mut rng = SplitMix64(SEED);
    let mut failures = Vec::new();
    let mut total = 0usize;
    let mut scratch = PlaneScratch::new();

    // 1. Targeted & seeded cancelling windows across radii and scales (2^54 .. 2^90)
    for &r in &[1u8, 2, 3, 5, 8] {
        let ru = usize::from(r);
        let k = 2 * ru + 1;
        let op = SpatialOp::Window {
            stat: WindowStat::Mean,
            radius: Radius::new(r).unwrap(),
        };

        for &exp in &[54i32, 60, 75, 90] {
            let big = 2.0_f32.powi(exp);
            for trial in 0..8 {
                // Build a k x k cancelling patch whose large +big/-big pairs cancel exactly,
                // leaving a small finite residual.
                let mut patch = vec![0.0_f32; k * k];
                let pairs = 1 + rng.usize(3);
                for _ in 0..pairs {
                    let a = rng.usize(k * k);
                    let b = rng.usize(k * k);
                    if a != b && patch[a] == 0.0 && patch[b] == 0.0 {
                        patch[a] = big;
                        patch[b] = -big;
                    }
                }
                let residual_pos = rng.usize(k * k);
                if patch[residual_pos] == 0.0 {
                    patch[residual_pos] = if trial % 2 == 0 { 1.0 } else { -3.5 };
                } else {
                    // Find an empty slot for the small residual
                    if let Some(slot) = patch.iter_mut().find(|v| **v == 0.0) {
                        *slot = 2.25;
                    }
                }
                // Optionally sprinkle a NaN or Inf into an unused slot
                if trial % 3 == 0
                    && let Some(slot) = patch.iter_mut().find(|v| **v == 0.0)
                {
                    *slot = if trial % 2 == 0 {
                        f32::NAN
                    } else {
                        f32::INFINITY
                    };
                }

                let expected = exact_window_mean(&patch, k, 0, 0, ru);

                // Place the exact same patch at multiple (ox, oy) offsets spanning Van Herk
                // block boundaries so translation invariance is tested simultaneously.
                let out_w = k + 2;
                let out_h = k + 2;
                let pw = out_w + 2 * ru;
                let ph = out_h + 2 * ru;

                for (ox, oy) in [(0, 0), (1, 0), (0, 1), (k - 1, 1), (k, k - 1)] {
                    let mut plane = vec![f32::NAN; pw * ph];
                    for dy in 0..k {
                        for dx in 0..k {
                            plane[(oy + dy) * pw + (ox + dx)] = patch[dy * k + dx];
                        }
                    }
                    let mut out = vec![0.0_f32; out_w * out_h];
                    if (ox + oy) % 2 == 0 {
                        op.eval(&plane, pw, ph, &mut out).unwrap();
                    } else {
                        op.eval_with_scratch(&plane, pw, ph, &mut scratch, &mut out)
                            .unwrap();
                    }
                    let got = out[oy * out_w + ox];
                    total += 1;
                    let ok = if expected.is_nan() {
                        got.is_nan()
                    } else {
                        (got - expected).abs() <= expected.abs() * 1e-6 + 1e-12
                    };
                    if !ok {
                        failures.push(format!(
                            "r={r} exp={exp} trial={trial} offset=({ox},{oy}): got={got:?} expected={expected:?}"
                        ));
                    }
                }
            }
        }
    }

    assert!(
        failures.is_empty(),
        "focal_mean cancellation oracle failed {}/{total} checks; first 10:\n{}",
        failures.len(),
        failures
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn sobel_magnitude_propagates_nan_even_when_orthogonal_axis_is_infinite() {
    let op = SpatialOp::Gradient(Gradient::Magnitude);
    let mut failures = Vec::new();
    let mut total = 0usize;

    // 3x3 stencil indices:
    // 0: NW, 1: N, 2: NE
    // 3: W,  4: C, 5: E
    // 6: SW, 7: S, 8: SE
    // Weighted neighbours for Magnitude are all 8 outer cells (0,1,2,3,5,6,7,8) plus centre (4).
    let weighted = [0usize, 1, 2, 3, 4, 5, 6, 7, 8];
    let infs = [f32::INFINITY, f32::NEG_INFINITY];

    for &nan_idx in &weighted {
        for &inf_idx in &weighted {
            if nan_idx == inf_idx {
                continue;
            }
            for &inf_val in &infs {
                let mut patch = [0.0_f32; 9];
                patch[nan_idx] = f32::NAN;
                patch[inf_idx] = inf_val;
                let mut out = [0.0_f32; 1];
                op.eval(&patch, 3, 3, &mut out).unwrap();
                total += 1;
                if !out[0].is_nan() {
                    failures.push(format!(
                        "nan_idx={nan_idx} inf_idx={inf_idx} inf_val={inf_val}: expected NaN, got {:?}",
                        out[0]
                    ));
                }
            }
        }
    }

    // Positive control: finite + single Inf (no NaN) must still yield +Inf.
    for &inf_idx in &[0usize, 1, 2, 3, 5, 6, 7, 8] {
        for &inf_val in &infs {
            let mut patch = [0.0_f32; 9];
            patch[inf_idx] = inf_val;
            let mut out = [0.0_f32; 1];
            op.eval(&patch, 3, 3, &mut out).unwrap();
            total += 1;
            if out[0] != f32::INFINITY {
                failures.push(format!(
                    "positive_control inf_idx={inf_idx} inf_val={inf_val}: expected +inf, got {:?}",
                    out[0]
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "sobel magnitude NaN-propagation oracle failed {}/{total} checks; first 10:\n{}",
        failures.len(),
        failures
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Regression oracle for #34: `focal_mean` must preserve representable residuals under
/// 3-scale pairwise cancellation (`A = 2^120`, `B = 2^60`, `1.0` against `-A`, `-B`, `0.0`).
#[test]
#[ignore = "tracks #34: focal_mean loses representable residuals under 3-scale cancellation"]
fn focal_mean_preserves_residual_under_three_scale_cancellation_34() {
    let op = SpatialOp::Window {
        stat: WindowStat::Mean,
        radius: Radius::new(1).unwrap(),
    };
    let a = 2.0_f32.powi(120);
    let b = 2.0_f32.powi(60);
    let patch = [a, b, 1.0, -a, -b, 0.0, 0.0, 0.0, 0.0];
    let mut out = [0.0_f32; 1];
    op.eval(&patch, 3, 3, &mut out).unwrap();
    let expected = 1.0_f32 / 9.0;
    assert!(
        (out[0] - expected).abs() <= 1e-6,
        "3-scale cancellation residual lost: expected {expected:?}, got {:?}",
        out[0]
    );
}
