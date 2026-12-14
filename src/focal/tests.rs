use super::*;

/// A window statistic at any radius (including `0` and past `Radius::MAX`), through the
/// unchecked kernel.
fn focal(
    stat: WindowStat,
    src: &[f32],
    out_w: usize,
    out_h: usize,
    radius: usize,
    out: &mut [f32],
) {
    window(stat, radius, src, out_w, out_h, out);
}

/// A gradient through the checked public entry point (takes output dims, passes padded dims).
fn sobel(g: Gradient, src: &[f32], out_w: usize, out_h: usize, out: &mut [f32]) {
    SpatialOp::Gradient(g)
        .eval(src, out_w + 2, out_h + 2, out)
        .unwrap();
}

fn win(stat: WindowStat, r: u8) -> SpatialOp {
    SpatialOp::Window {
        stat,
        radius: Radius::new(r).unwrap(),
    }
}

#[test]
fn sobel_differences_opposing_large_taps_before_adding() {
    let h = 2.0_f32.powi(54);
    for (op, patch) in [
        (Gradient::Dx, [h, 0.0, h, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        (Gradient::Dy, [h, 0.0, 0.0, 0.0, 0.0, 0.0, h, 1.0, 0.0]),
        (Gradient::Magnitude, [h, 0.0, h, 0.0, 0.0, 1.0, h, 0.0, h]),
    ] {
        let mut out = [0.0];
        sobel(op, &patch, 1, 1, &mut out);
        assert_eq!(out, [0.25]);
    }
}

#[test]
fn sobel_diagonal_cancellation_preserves_middle_tap() {
    let h = 2.0_f32.powi(60);
    let patch = [h, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, h];
    for op in [Gradient::Dx, Gradient::Magnitude] {
        let mut out = [0.0];
        sobel(op, &patch, 1, 1, &mut out);
        assert_eq!(out, [0.25]);
    }
}

#[test]
fn sobel_recovers_a_tap_after_two_scales_cancel() {
    let large = 2.0_f32.powi(120);
    let medium = 2.0_f32.powi(60);
    // The diagonal cancels, then NE cancels twice W, leaving twice E.
    let patch = [large, 0.0, medium, medium / 2.0, 0.0, 1.0, 0.0, 0.0, large];
    let mut out = [0.0];
    sobel(Gradient::Dx, &patch, 1, 1, &mut out);
    assert_eq!(out, [0.25]);
}

#[test]
fn focal_scratch_releases_oversized_buffers_after_wide_eval() {
    let out_w = 4096;
    let out_h = 2;
    let radius = 32;
    let src = vec![1.0f32; (out_w + 2 * radius) * (out_h + 2 * radius)];
    let mut out = vec![0.0f32; out_w * out_h];
    focal(WindowStat::Std, &src, out_w, out_h, radius, &mut out);
    let retained_after_wide = FOCAL_SCRATCH.with(|cell| cell.borrow().retained_bytes());
    assert!(
        retained_after_wide <= MAX_FOCAL_SCRATCH_BYTES,
        "FOCAL_SCRATCH retained {retained_after_wide} B > cap {MAX_FOCAL_SCRATCH_BYTES}"
    );
    assert_eq!(retained_after_wide, 0);

    // Normal tile call stays retained for zero-alloc reuse.
    let tile_w = 64;
    let tile_h = 64;
    let tile_src = vec![2.0f32; (tile_w + 2) * (tile_h + 2)];
    let mut tile_out = vec![0.0f32; tile_w * tile_h];
    focal(WindowStat::Std, &tile_src, tile_w, tile_h, 1, &mut tile_out);
    let retained_after_tile = FOCAL_SCRATCH.with(|cell| cell.borrow().retained_bytes());
    assert!(retained_after_tile > 0 && retained_after_tile <= MAX_FOCAL_SCRATCH_BYTES);
}

/// Simple deterministic xorshift32 PRNG for reproducible test planes.
struct Rng(u32);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let t = (self.next_u32() as f32) / (u32::MAX as f32);
        lo + t * (hi - lo)
    }
}

fn naive_focal_2d(
    op: WindowStat,
    src: &[f32],
    out_w: usize,
    out_h: usize,
    radius: usize,
) -> Vec<f32> {
    let rw = out_w + 2 * radius;
    let k = 2 * radius + 1;
    let mut out = vec![0.0f32; out_w * out_h];
    for py in 0..out_h {
        for px in 0..out_w {
            let mut vals = Vec::with_capacity(k * k);
            for dy in 0..k {
                let row = (py + dy) * rw;
                for dx in 0..k {
                    vals.push(src[row + px + dx]);
                }
            }
            out[py * out_w + px] = match op {
                WindowStat::Max => {
                    let mut acc = f32::NAN;
                    for v in vals {
                        acc = acc.max(v);
                    }
                    acc
                }
                WindowStat::Min => {
                    let mut acc = f32::NAN;
                    for v in vals {
                        acc = acc.min(v);
                    }
                    acc
                }
                WindowStat::Mean => {
                    let mut sum = 0.0f64;
                    let mut cnt = 0u32;
                    for v in vals {
                        if v.is_finite() {
                            sum += v as f64;
                            cnt += 1;
                        }
                    }
                    if cnt == 0 {
                        f32::NAN
                    } else {
                        (sum / cnt as f64) as f32
                    }
                }
                WindowStat::Std => {
                    let finite: Vec<f64> = vals
                        .into_iter()
                        .filter(|v| v.is_finite())
                        .map(|v| v as f64)
                        .collect();
                    if finite.is_empty() {
                        f32::NAN
                    } else if finite.len() == 1 {
                        0.0
                    } else {
                        let mean = finite.iter().sum::<f64>() / finite.len() as f64;
                        let var = finite
                            .iter()
                            .map(|&x| {
                                let d = x - mean;
                                d * d
                            })
                            .sum::<f64>()
                            / finite.len() as f64;
                        var.sqrt() as f32
                    }
                }
            };
        }
    }
    out
}

fn assert_planes_close(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{ctx}[{i}]: expected NaN, got {g}");
        } else if w.is_infinite() {
            assert_eq!(g, w, "{ctx}[{i}]: expected {w}, got {g}");
        } else {
            assert!(
                (g - w).abs() <= tol,
                "{ctx}[{i}]: got {g}, expected {w} (diff {}, tol {tol})",
                (g - w).abs()
            );
        }
    }
}

#[test]
fn spatial_op_names_and_halos_are_canonical() {
    assert_eq!(win(WindowStat::Max, 3).name(), "focal_max");
    assert_eq!(win(WindowStat::Min, 3).name(), "focal_min");
    assert_eq!(win(WindowStat::Mean, 3).name(), "focal_mean");
    assert_eq!(win(WindowStat::Std, 3).name(), "focal_std");
    assert_eq!(SpatialOp::Gradient(Gradient::Dx).name(), "dx");
    assert_eq!(SpatialOp::Gradient(Gradient::Dy).name(), "dy");
    assert_eq!(SpatialOp::Gradient(Gradient::Magnitude).name(), "grad");
    assert_eq!(win(WindowStat::Std, 3).halo(), 3);
    assert_eq!(SpatialOp::Gradient(Gradient::Dx).halo(), 1);
}

#[test]
fn radius_is_one_through_thirty_two() {
    assert!(Radius::new(0).is_none());
    assert_eq!(Radius::new(1).map(Radius::get), Some(1));
    assert_eq!(Radius::new(32).map(Radius::get), Some(32));
    assert!(Radius::new(33).is_none());
}

fn all_ops() -> [SpatialOp; 7] {
    [
        win(WindowStat::Max, 1),
        win(WindowStat::Min, 2),
        win(WindowStat::Mean, 1),
        win(WindowStat::Std, 3),
        SpatialOp::Gradient(Gradient::Dx),
        SpatialOp::Gradient(Gradient::Dy),
        SpatialOp::Gradient(Gradient::Magnitude),
    ]
}

#[test]
fn zero_output_dimensions_are_noop_for_all_ops() {
    for op in all_ops() {
        let pad = 2 * op.halo();
        let mut empty: [f32; 0] = [];
        op.eval(&[], pad, pad, &mut empty).unwrap();
        op.eval(&[], pad, pad + 5, &mut empty).unwrap();
        op.eval(&[], pad + 5, pad, &mut empty).unwrap();
        assert_eq!(
            op.eval(&[], pad - 1, pad, &mut empty),
            Err(EvalError::PlaneTooSmall {
                width: pad - 1,
                height: pad,
                halo: op.halo(),
            })
        );
    }
}

#[test]
fn gil_werman_matches_naive_across_radii_and_block_boundaries() {
    let mut rng = Rng(0xC062_111A);
    let ops = [
        WindowStat::Max,
        WindowStat::Min,
        WindowStat::Mean,
        WindowStat::Std,
    ];
    // Exercise out_w / out_h smaller than, equal to, and spanning multiple k = 2*r + 1 blocks.
    let cases: &[(usize, usize, usize)] = &[
        (1, 1, 0),
        (5, 4, 0),
        (1, 1, 1),
        (2, 2, 1),
        (3, 3, 1),
        (4, 3, 1),
        (7, 1, 1),
        (1, 7, 1),
        (10, 9, 1),
        (4, 5, 2),
        (5, 5, 2),
        (11, 13, 2),
        (6, 8, 3),
        (15, 9, 3),
        (12, 11, 5),
    ];

    for &(out_w, out_h, radius) in cases {
        let rw = out_w + 2 * radius;
        let rh = out_h + 2 * radius;
        let src: Vec<f32> = (0..rw * rh).map(|_| rng.next_f32(-50.0, 50.0)).collect();

        for &op in &ops {
            let mut got = vec![f32::NAN; out_w * out_h];
            focal(op, &src, out_w, out_h, radius, &mut got);
            let want = naive_focal_2d(op, &src, out_w, out_h, radius);
            let tol = match op {
                WindowStat::Max | WindowStat::Min => 0.0,
                WindowStat::Mean | WindowStat::Std => 1e-4,
            };
            assert_planes_close(
                &got,
                &want,
                tol,
                &format!("{:?} {out_w}x{out_h} r={radius}", op),
            );
        }
    }
}

#[test]
fn focal_nan_and_non_finite_handling_matches_naive() {
    let mut rng = Rng(0x5EED_CAFE);
    let (out_w, out_h, radius) = (11, 9, 2);
    let rw = out_w + 2 * radius;
    let rh = out_h + 2 * radius;

    // Mix finite values, NaNs, +Inf, -Inf, plus an all-NaN 5x5 patch.
    let mut src: Vec<f32> = (0..rw * rh)
        .map(|i| match i % 7 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            _ => rng.next_f32(-20.0, 20.0),
        })
        .collect();

    // Carve an all-NaN 5x5 window centered on output pixel (2, 2) -> src rows 2..7, cols 2..7.
    for r in 2..7 {
        for c in 2..7 {
            src[r * rw + c] = f32::NAN;
        }
    }

    // Carve a single-finite-pixel 5x5 window centered on output pixel (8, 6) -> src rows 6..11, cols 8..13.
    for r in 6..11 {
        for c in 8..13 {
            src[r * rw + c] = f32::NAN;
        }
    }
    src[8 * rw + 10] = 7.25;

    for op in [
        WindowStat::Max,
        WindowStat::Min,
        WindowStat::Mean,
        WindowStat::Std,
    ] {
        let mut got = vec![0.0f32; out_w * out_h];
        focal(op, &src, out_w, out_h, radius, &mut got);
        let want = naive_focal_2d(op, &src, out_w, out_h, radius);
        let tol = match op {
            WindowStat::Max | WindowStat::Min => 0.0,
            _ => 1e-4,
        };
        assert_planes_close(&got, &want, tol, &format!("nan_nonfinite {:?}", op));

        // Center of all-NaN window must be NaN for every focal op.
        assert!(
            got[2 * out_w + 2].is_nan(),
            "{op:?}: all-NaN window must yield NaN"
        );
        // Center of single-finite window: max/min/mean == 7.25, std == 0.0.
        let single = got[6 * out_w + 8];
        match op {
            WindowStat::Std => assert_eq!(single, 0.0),
            _ => assert_eq!(single, 7.25),
        }
    }
}

#[test]
fn focal_std_avoids_catastrophic_cancellation_on_large_offsets() {
    let (out_w, out_h, radius) = (8, 8, 2);
    let rw = out_w + 2 * radius;
    let rh = out_h + 2 * radius;

    // Constant high-valued planes must produce exact 0.0.
    for &val in &[10_000.0f32, 1_000_000.0, -50_000.0] {
        let src = vec![val; rw * rh];
        let mut out = vec![f32::NAN; out_w * out_h];
        focal(WindowStat::Std, &src, out_w, out_h, radius, &mut out);
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, 0.0, "constant {val} at idx {i} should yield exact 0.0");
        }
    }

    // High offset + small +/-1.0 alternation: exact ddof=0 population std matches f64 oracle.
    let mut src = vec![0.0f32; rw * rh];
    for r in 0..rh {
        for c in 0..rw {
            src[r * rw + c] = 100_000.0 + if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let mut got = vec![0.0f32; out_w * out_h];
    focal(WindowStat::Std, &src, out_w, out_h, radius, &mut got);
    let want = naive_focal_2d(WindowStat::Std, &src, out_w, out_h, radius);
    assert_planes_close(&got, &want, 1e-5, "high_offset_std");
}

#[test]
fn sobel_dx_dy_grad_exact_on_linear_ramp() {
    let (out_w, out_h) = (7, 5);
    let rw = out_w + 2;
    let rh = out_h + 2;
    let (a, b, c) = (3.5f32, -2.25f32, 17.0f32);
    let mut src = vec![0.0f32; rw * rh];
    for r in 0..rh {
        for col in 0..rw {
            src[r * rw + col] = a * (col as f32) + b * (r as f32) + c;
        }
    }

    let mut dx = vec![0.0f32; out_w * out_h];
    let mut dy = vec![0.0f32; out_w * out_h];
    let mut grad = vec![0.0f32; out_w * out_h];
    sobel(Gradient::Dx, &src, out_w, out_h, &mut dx);
    sobel(Gradient::Dy, &src, out_w, out_h, &mut dy);
    sobel(Gradient::Magnitude, &src, out_w, out_h, &mut grad);

    let expected_grad = ((a as f64).hypot(b as f64)) as f32;
    for i in 0..out_w * out_h {
        assert!(
            (dx[i] - a).abs() < 1e-5,
            "dx[{i}] = {}, expected {a}",
            dx[i]
        );
        assert!(
            (dy[i] - b).abs() < 1e-5,
            "dy[{i}] = {}, expected {b}",
            dy[i]
        );
        assert!(
            (grad[i] - expected_grad).abs() < 1e-5,
            "grad[{i}] = {}, expected {expected_grad}",
            grad[i]
        );
    }
}

#[test]
fn sobel_nan_propagation_respects_stencil_weights() {
    // 3x3 input -> 1x1 output, testing NaN in each of the 9 positions.
    let base = [1.0f32, 2.0, 4.0, 3.0, 5.0, 7.0, 6.0, 8.0, 10.0];
    for pos in 0..9 {
        let mut src = base;
        src[pos] = f32::NAN;

        let mut dx = [0.0f32];
        let mut dy = [0.0f32];
        let mut grad = [0.0f32];
        sobel(Gradient::Dx, &src, 1, 1, &mut dx);
        sobel(Gradient::Dy, &src, 1, 1, &mut dy);
        sobel(Gradient::Magnitude, &src, 1, 1, &mut grad);

        // Center (pos 4) is checked explicitly for all three ops.
        // Dx ignores N (pos 1) and S (pos 7); Dy ignores W (pos 3) and E (pos 5).
        let dx_should_be_nan = pos != 1 && pos != 7;
        let dy_should_be_nan = pos != 3 && pos != 5;
        assert_eq!(
            dx[0].is_nan(),
            dx_should_be_nan,
            "Dx NaN mismatch at pos {pos}"
        );
        assert_eq!(
            dy[0].is_nan(),
            dy_should_be_nan,
            "Dy NaN mismatch at pos {pos}"
        );
        assert!(grad[0].is_nan(), "Grad must be NaN when pos {pos} is NaN");
    }
}

#[test]
fn focal_scratch_reuse_across_varying_sizes_has_no_stale_state() {
    // Run large -> small -> larger to verify thread-local FOCAL_SCRATCH resizing/slicing.
    for &(out_w, out_h, radius, val) in &[
        (16, 16, 3, 100.0f32),
        (3, 2, 1, -5.0f32),
        (20, 14, 2, 2.5f32),
    ] {
        let rw = out_w + 2 * radius;
        let rh = out_h + 2 * radius;
        let src = vec![val; rw * rh];
        for op in [WindowStat::Max, WindowStat::Min, WindowStat::Mean] {
            let mut out = vec![f32::NAN; out_w * out_h];
            focal(op, &src, out_w, out_h, radius, &mut out);
            assert!(
                out.iter().all(|&v| v == val),
                "{op:?} stale scratch for {out_w}x{out_h}"
            );
        }
        let mut out = vec![f32::NAN; out_w * out_h];
        focal(WindowStat::Std, &src, out_w, out_h, radius, &mut out);
        assert!(
            out.iter().all(|&v| v == 0.0),
            "FocalStd stale scratch for {out_w}x{out_h}"
        );
    }
}

#[test]
fn overflowing_dimensions_are_rejected() {
    let mut out = [0.0f32; 4];
    for op in all_ops() {
        for (w, h) in [
            (usize::MAX, 2 * op.halo() + 1),
            (2 * op.halo() + 1, usize::MAX),
            (usize::MAX / 2, 2 * op.halo() + 3),
            (1 << (usize::BITS / 2), 1 << (usize::BITS / 2)),
        ] {
            let err = op.eval(&[], w, h, &mut out).unwrap_err();
            assert_eq!(err, EvalError::DimensionOverflow, "{op:?} {w}x{h}");
        }
    }
}

#[test]
fn short_buffers_are_rejected() {
    let op = win(WindowStat::Max, 1);
    let src = [1.0f32; 15];
    let mut out = [0.0f32; 4];
    // 4x4 padded input with radius 1 needs 16 input samples and produces a 2x2 output.
    let err = op.eval(&src, 4, 4, &mut out).unwrap_err();
    assert_eq!(
        err,
        EvalError::BufferLen {
            role: BufferRole::Input {
                slot: 0,
                band: None,
            },
            needed: 16,
            got: 15
        }
    );
    assert!(err.to_string().contains("input buffer at slot 0"), "{err}");
    let src = [1.0f32; 16];
    let err = op.eval(&src, 4, 4, &mut out[..3]).unwrap_err();
    assert_eq!(
        err,
        EvalError::BufferLen {
            role: BufferRole::Output,
            needed: 4,
            got: 3
        }
    );
    assert!(err.to_string().contains("output buffer"), "{err}");
    op.eval(&src, 4, 4, &mut out).unwrap();
    assert_eq!(out, [1.0; 4]);
    // Gradients always need a one-pixel border (3x3 padded -> 1x1 output).
    let err = SpatialOp::Gradient(Gradient::Dx)
        .eval(&[0.0; 8], 3, 3, &mut out)
        .unwrap_err();
    assert_eq!(
        err,
        EvalError::BufferLen {
            role: BufferRole::Input {
                slot: 0,
                band: None,
            },
            needed: 9,
            got: 8
        }
    );
    // PlaneSize helpers round-trip cleanly.
    let padded = op.padded_size(PlaneSize::new(2, 2)).unwrap();
    assert_eq!(padded, PlaneSize::new(4, 4));
    assert_eq!(op.output_size(padded), Ok(PlaneSize::new(2, 2)));
    assert_eq!(
        op.output_size(PlaneSize::new(1, 4)),
        Err(EvalError::PlaneTooSmall {
            width: 1,
            height: 4,
            halo: 1,
        })
    );
}

#[test]
fn focal_mean_survives_cancellation_across_block_offsets() {
    let op = win(WindowStat::Mean, 1);
    let big = 2.0_f32.powi(60);
    // 3x3 window: +big and -big cancel exactly, leaving 1.0 across 9 samples -> 1/9.
    let patch = [big, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -big];
    let expected = (1.0_f64 / 9.0_f64) as f32;

    // Test at both (0, 0) and shifted across the Van Herk block boundary (2, 1).
    let out_w = 5;
    let out_h = 4;
    let pw = out_w + 2;
    let ph = out_h + 2;
    for (ox, oy) in [(0, 0), (1, 0), (2, 1)] {
        let mut src = vec![f32::NAN; pw * ph];
        for dy in 0..3 {
            for dx in 0..3 {
                src[(oy + dy) * pw + (ox + dx)] = patch[dy * 3 + dx];
            }
        }
        let mut out = vec![0.0_f32; out_w * out_h];
        op.eval(&src, pw, ph, &mut out).unwrap();
        let got = out[oy * out_w + ox];
        assert!(
            (got - expected).abs() <= 1e-7,
            "offset ({ox},{oy}): got {got:?}, expected {expected:?}"
        );
    }
}

#[test]
fn sobel_magnitude_propagates_nan_with_orthogonal_infinity() {
    let op = SpatialOp::Gradient(Gradient::Magnitude);
    // N = NaN makes dy = NaN; W = +Inf makes dx = -Inf.
    // IEEE hypot(-Inf, NaN) == +Inf, but Magnitude must propagate NaN.
    let src = [
        0.0_f32,
        f32::NAN,
        0.0,
        f32::INFINITY,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    let mut out = [0.0_f32; 1];
    op.eval(&src, 3, 3, &mut out).unwrap();
    assert!(out[0].is_nan(), "expected NaN, got {:?}", out[0]);
}

/// Independent brute-force high-precision window mean using Shewchuk expansion summation.
fn brute_force_exact_mean_2d(src: &[f32], out_w: usize, out_h: usize, radius: usize) -> Vec<f32> {
    let rw = out_w + 2 * radius;
    let k = 2 * radius + 1;
    let mut out = vec![0.0_f32; out_w * out_h];
    for py in 0..out_h {
        for px in 0..out_w {
            out[py * out_w + px] = exact_window_mean(src, rw, px, py, k);
        }
    }
    out
}

#[test]
fn focal_mean_preserves_multi_scale_cancellation_across_radii_and_positions() {
    let mut scratch = crate::PlaneScratch::new();
    let a = 2.0_f32.powi(120);
    let b = 2.0_f32.powi(60);
    let c = 1.0_f32;
    let tiny = 2.0_f32.powi(-60);

    for &r in &[1u8, 2, 3, 5] {
        let ru = usize::from(r);
        let k = 2 * ru + 1;
        let op = win(WindowStat::Mean, r);

        // 3-scale cancellation: +a, +b, 1.0, -a, -b -> residual 1.0
        let mut patch3 = vec![0.0_f32; k * k];
        patch3[0] = a;
        patch3[1] = b;
        patch3[2] = c;
        patch3[k] = -a;
        patch3[k + 1] = -b;

        // 4-scale cancellation: +a, +b, +1.0, tiny, -a, -b, -1.0 -> residual 2^-60
        let mut patch4 = vec![0.0_f32; k * k];
        patch4[0] = a;
        patch4[1] = b;
        patch4[2] = c;
        patch4[k] = -a;
        patch4[k + 1] = -b;
        patch4[k + 2] = -c;
        patch4[k * k - 1] = tiny;

        // Exact cancellation to 0.0 (no residual)
        let mut patch_zero = vec![0.0_f32; k * k];
        patch_zero[0] = a;
        patch_zero[1] = b;
        patch_zero[k] = -a;
        patch_zero[k + 1] = -b;

        for (label, patch) in [
            ("3-scale", &patch3),
            ("4-scale", &patch4),
            ("exact-zero", &patch_zero),
        ] {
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
                let expected = brute_force_exact_mean_2d(&plane, out_w, out_h, ru);
                let mut got = vec![0.0_f32; out_w * out_h];
                if (ox + oy) % 2 == 0 {
                    op.eval(&plane, pw, ph, &mut got).unwrap();
                } else {
                    op.eval_with_scratch(&plane, pw, ph, &mut scratch, &mut got)
                        .unwrap();
                }
                for i in 0..got.len() {
                    let g = got[i];
                    let w = expected[i];
                    if w.is_nan() {
                        assert!(
                            g.is_nan(),
                            "{label} r={r} offset=({ox},{oy}) idx={i}: expected NaN, got {g:?}"
                        );
                    } else {
                        assert!(
                            (g - w).abs() <= w.abs() * 1e-6 + 1e-30,
                            "{label} r={r} offset=({ox},{oy}) idx={i}: got {g:?}, expected {w:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn focal_mean_three_scale_cancellation_with_nan_and_infinities() {
    let op = win(WindowStat::Mean, 1);
    let a = 2.0_f32.powi(120);
    let b = 2.0_f32.powi(60);

    // 5 finite values (+a, +b, 1.5, -a, -b) + 4 non-finite (NaN, +Inf, -Inf, NaN).
    let patch = [
        a,
        b,
        1.5,
        -a,
        -b,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut out = [0.0_f32; 1];
    op.eval(&patch, 3, 3, &mut out).unwrap();
    let expected = (1.5_f64 / 5.0_f64) as f32;
    assert!(
        (out[0] - expected).abs() <= 1e-7,
        "expected {expected:?}, got {:?}",
        out[0]
    );

    // All non-finite window must yield NaN.
    let all_nonfinite = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::NAN,
    ];
    op.eval(&all_nonfinite, 3, 3, &mut out).unwrap();
    assert!(out[0].is_nan(), "expected NaN, got {:?}", out[0]);
}

#[test]
fn focal_mean_ordinary_rasters_match_high_precision_brute_force() {
    let mut rng = Rng(0x2026_1213);
    for &(out_w, out_h, radius) in &[(1, 1, 1), (7, 5, 1), (11, 9, 2), (13, 12, 4)] {
        let rw = out_w + 2 * radius;
        let rh = out_h + 2 * radius;

        // 1. Positive reflectance-like raster (exercises O(1)/px fast path).
        let pos: Vec<f32> = (0..rw * rh)
            .map(|_| rng.next_f32(1_000.0, 10_000.0))
            .collect();
        // 2. Zero-mean random raster.
        let sym: Vec<f32> = (0..rw * rh).map(|_| rng.next_f32(-50.0, 50.0)).collect();
        // 3. All-zero raster (fast path with abs_sum == 0.0).
        let zeros = vec![0.0_f32; rw * rh];

        for (label, src) in [("pos", &pos), ("sym", &sym), ("zeros", &zeros)] {
            let mut got = vec![f32::NAN; out_w * out_h];
            focal(WindowStat::Mean, src, out_w, out_h, radius, &mut got);
            let want = brute_force_exact_mean_2d(src, out_w, out_h, radius);
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (g - w).abs() <= w.abs() * 1e-6 + 1e-12,
                    "{label} {out_w}x{out_h} r={radius} idx={i}: got {g:?}, expected {w:?}"
                );
            }
        }
    }
}

#[test]
fn grad_without_hypot_matches_reference_and_handles_extremes() {
    for scale in [1.0_f32, 1e-30, 1e30, f32::MAX / 8.0, f32::MIN_POSITIVE] {
        let patch = [
            scale,
            0.0,
            -scale,
            2.0 * scale,
            5.0,
            0.5 * scale,
            -scale,
            scale,
            0.25 * scale,
        ];
        let mut out = [0.0_f32; 1];
        let (mut dx, mut dy) = ([0.0_f32; 1], [0.0_f32; 1]);
        sobel(Gradient::Magnitude, &patch, 1, 1, &mut out);
        sobel(Gradient::Dx, &patch, 1, 1, &mut dx);
        sobel(Gradient::Dy, &patch, 1, 1, &mut dy);
        assert!(out[0].is_finite() || scale > 1e38, "scale {scale}");
        let want = f64::from(dx[0]).hypot(f64::from(dy[0])) as f32;
        let tol = want.abs() * 1e-6 + f32::MIN_POSITIVE;
        assert!(
            (out[0] - want).abs() <= tol,
            "scale {scale}: {} vs {want}",
            out[0]
        );
    }
    let mut nan_patch = [1.0_f32; 9];
    nan_patch[0] = f32::NAN;
    let mut out = [0.0_f32; 1];
    sobel(Gradient::Magnitude, &nan_patch, 1, 1, &mut out);
    assert!(out[0].is_nan());
}
