//! Differential tests against the scalar bytecode interpreter.
use rastermath::{
    BufferRole, EvalError, PlaneScratch, PlaneSize, PointwiseProgram, Program, RowScratch,
};

fn same(actual: f32, expected: f32) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{actual:?} should be nodata");
    } else {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{actual:?} vs {expected:?}"
        );
    }
}

#[test]
fn arithmetic_matches_scalar_at_every_tail_and_mask_position() {
    let e = Program::DIV_EPSILON;
    let values = [
        0.,
        -0.,
        1.,
        -1.,
        e,
        -e,
        e.next_down(),
        -e.next_down(),
        e.next_up(),
        -e.next_up(),
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::MIN,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.33,
        -2.7,
    ];
    let mut a = vec![];
    let mut b = vec![];
    for x in values {
        for y in values {
            a.push(x);
            b.push(y);
        }
    }
    for expr in [
        "(b1-b2)/(b1+b2)",
        "(b2-b1)/(b1+b2)",
        "(b1-b2)/(b2+b2)",
        "b1/b2",
        "b1*1.1+0.7",
        "2*b1+3",
        "b1*2-1",
        "clip(b1,3,1)",
        "clip(-b1*b2+1,b1,b2)",
        "(b1+2)*(b2-3)/(b2+b1*5)",
        "where(isnan(b1),b2,b1)",
    ] {
        let p = PointwiseProgram::compile(expr).unwrap();
        let mut scratch = RowScratch::new();
        for n in (1..=33).chain(63..=67).chain([a.len()]) {
            for offset in (0..a.len()).step_by(n) {
                let end = (offset + n).min(a.len());
                let n = end - offset;
                let bands = [&a[offset..end], &b[offset..end]];
                let bands = &bands[..p.bands().len()];
                let mut out = vec![42.; n + 1];
                p.eval_slices(bands, &mut scratch, &mut out[..n]).unwrap();
                let expected: Vec<_> = (offset..end)
                    .map(|i| p.eval(&[a[i], b[i]][..bands.len()]))
                    .collect();
                for i in 0..n {
                    same(out[i], expected[i]);
                }
                for m in [0, 1, 2] {
                    let mask: Vec<_> = (0..n).map(|i| [0, 1, 255][(i + m) % 3]).collect();
                    p.eval_slices_masked(bands, &mask, &mut out[..n]).unwrap();
                    for i in 0..n {
                        same(out[i], if mask[i] == 0 { f32::NAN } else { expected[i] });
                    }
                }
                assert_eq!(out[n], 42.);
            }
        }
    }
}

#[test]
fn validated_bytecode_rows_planes_and_mask_errors() {
    let p = PointwiseProgram::compile("(b2-b1)/(b2+b1)").unwrap();
    let p = PointwiseProgram::from_ops(p.ops().to_vec(), p.bands().to_vec()).unwrap();
    let a: [f32; 33] = std::array::from_fn(|i| i as f32 - 8.);
    let b = [2.; 33];
    let mut out = [42.; 34];
    assert!(matches!(
        p.eval_slices_masked(&[&a, &b], &[1; 32], &mut out[..33]),
        Err(EvalError::BufferLen {
            role: BufferRole::Mask,
            needed: 33,
            got: 32
        })
    ));
    assert_eq!(out, [42.; 34]);
    let mut scratch = PlaneScratch::new();
    Program::from(p.clone())
        .eval_plane_with_scratch(
            &[&a, &b],
            PlaneSize::new(11, 3),
            &mut scratch,
            &mut out[..33],
        )
        .unwrap();
    assert_eq!(scratch.retained_bytes(), 0);
    assert_eq!(out[33], 42.);
    let mut row = [0.; 33];
    let mut refs = [0.; 33];
    let mut scratch = RowScratch::new();
    p.eval_row(&[a, b], &mut scratch, &mut row);
    p.eval_row_slices(&[&a, &b], &mut scratch, &mut refs);
    for i in 0..33 {
        let expected = p.eval(&[a[i], b[i]]);
        for value in [row[i], refs[i], out[i]] {
            same(value, expected);
        }
    }
}

#[test]
fn atan_infinities_match_scalar_even_in_exact_comparisons() {
    let atan = PointwiseProgram::compile("atan(b1)").unwrap();
    let mut scratch = RowScratch::new();
    for (x, expr) in [
        (f32::INFINITY, "atan(b1) == acos(b2)"),
        (f32::NEG_INFINITY, "atan(b1) == -acos(b2)"),
    ] {
        let expected = x.atan();
        same(atan.eval(&[x]), expected);
        let cmp = PointwiseProgram::compile(expr).unwrap();
        let equal = f32::from(expected.abs() == std::f32::consts::FRAC_PI_2);
        same(cmp.eval(&[x, 0.0]), equal);
        let mut out = [0.0];
        cmp.eval_slices(&[&[x], &[0.0]], &mut scratch, &mut out)
            .unwrap();
        same(out[0], equal);

        // Exercise both signs alongside ordinary and exceptional lanes.
        let row = [x, -x, -0.0, f32::NAN, 0.5];
        let mut out = [0.0; 5];
        atan.eval_slices(&[&row], &mut scratch, &mut out).unwrap();
        for (v, want) in
            out.into_iter()
                .zip([expected, -expected, -0.0, f32::NAN, atan.eval(&[0.5])])
        {
            same(v, want);
        }
    }
}

#[test]
fn extrema_preserve_signed_zero_and_propagate_nan() {
    let mut scratch = RowScratch::new();
    for (name, mixed) in [("min", -0.0_f32), ("max", 0.0)] {
        let p = PointwiseProgram::compile(&format!("{name}(b1, b2)")).unwrap();
        let angle = PointwiseProgram::compile(&format!("atan2({name}(b1, b2), -1.0)")).unwrap();
        for (a, b, expected) in [
            (-0.0, 0.0, mixed),
            (0.0, -0.0, mixed),
            (-0.0, -0.0, -0.0),
            (0.0, 0.0, 0.0),
            (f32::NAN, 0.0, f32::NAN),
            (0.0, f32::NAN, f32::NAN),
            (f32::NAN, f32::NAN, f32::NAN),
        ] {
            same(p.eval(&[a, b]), expected);
            same(p.eval_f64(&[a.into(), b.into()]) as f32, expected);
            let mut out = [0.0];
            p.eval_slices(&[&[a], &[b]], &mut scratch, &mut out)
                .unwrap();
            same(out[0], expected);
            angle
                .eval_slices(&[&[a], &[b]], &mut scratch, &mut out)
                .unwrap();
            let radians = if expected.is_nan() {
                f32::NAN
            } else {
                std::f32::consts::PI.copysign(expected)
            };
            same(out[0], radians);
        }
    }
}

#[test]
fn clip_preserves_signed_zero_bounds_and_in_range_values() {
    let p = PointwiseProgram::compile("clip(b1, b2, b3)").unwrap();
    let mut dst = [1.; 259];
    for (x, lo, hi, expected) in [
        (1., 0., -0., -0.),
        (-1., -0., 0., -0.),
        (1., -0., 0., 0.),
        (-1., 0., -0., 0.),
        (-0., 0., 1., -0.),
        (0., -0., -1., 0.),
    ] {
        same(p.eval(&[x, lo, hi]), expected);
        p.eval_slices(
            &[&[x; 259], &[lo; 259], &[hi; 259]],
            &mut RowScratch::new(),
            &mut dst,
        )
        .unwrap();
        for v in dst {
            same(v, expected);
        }
    }
}

#[test]
fn every_arithmetic_composition_accepts_independent_sources() {
    // Test all 100 choices of child operators (including identity) and root.
    let data: [[f32; 265]; 4] = std::array::from_fn(|b| {
        std::array::from_fn(|i| match (i + 7 * b) % 17 {
            0 => f32::NAN,
            1 => -0.,
            2 => Program::DIV_EPSILON.next_down(),
            3 => f32::INFINITY,
            _ => ((i + 1) * (b + 2)) as f32 - 21.,
        })
    });
    let mask: [u8; 265] = std::array::from_fn(|i| [0, 2, 255][i % 3]);
    let child = |b, op: &str| {
        if op.is_empty() {
            format!("b{b}")
        } else {
            format!("(b{b} {op} b{})", b + 1)
        }
    };
    let ops = ["+", "-", "*", "/", ""];
    for l in ops {
        for r in ops {
            for root in &ops[..4] {
                let expr = format!("{} {root} {}", child(1, l), child(3, r));
                let p = PointwiseProgram::compile(&expr).unwrap();
                let bands: Vec<_> = p
                    .bands()
                    .iter()
                    .map(|b| data[b.index0()].as_slice())
                    .collect();
                let mut dst = [1.; 265];
                p.eval_slices_masked(&bands, &mask, &mut dst).unwrap();
                for i in 0..dst.len() {
                    let slots: Vec<_> = bands.iter().map(|band| band[i]).collect();
                    same(
                        dst[i],
                        if mask[i] == 0 {
                            f32::NAN
                        } else {
                            p.eval(&slots)
                        },
                    );
                }
            }
        }
    }
}

#[test]
fn deep_register_reuse_with_all_bands_and_no_plane_scratch() {
    use rastermath::{Band, wire::Op};
    let bands: Vec<_> = (1..=16).map(|i| Band::new(i).unwrap()).collect();
    let mut ops: Vec<_> = (0..32).map(|i| Op::LoadBand(i % 16)).collect();
    ops.extend([Op::Sub; 31]);
    let deep = PointwiseProgram::from_ops(ops, bands).unwrap();
    let data: Vec<Vec<f32>> = (0..16)
        .map(|b| {
            (0..520)
                .map(|i| {
                    if i % 17 == b {
                        f32::NAN
                    } else {
                        (i + b * 31) as f32
                    }
                })
                .collect()
        })
        .collect();
    let mask: Vec<_> = (0..520).map(|i| if i % 7 == 0 { 0 } else { 128 }).collect();
    let exprs = [
        "where(isfinite(b1) & ~(b2 < b3), median(b1,b2,b3,b4), \
         where(isnan(b1), 1, std(b2,b3) + var(b4,b1)))",
        "where(in(b1 % 8, 1, 2, 4), (b2 // b3) % b4, bit(b1,2) | ((b3 << 1) >> 3))",
        "where(isnan(b1), 7, sqrt(abs(b2 - b1)) ** -3)",
    ];
    for p in std::iter::once(deep).chain(exprs.map(|e| PointwiseProgram::compile(e).unwrap())) {
        let bands: Vec<_> = data
            .iter()
            .take(p.bands().len())
            .map(Vec::as_slice)
            .collect();
        let program = Program::from(p.clone());
        for n in [
            0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257, 263, 264, 511, 512, 519,
        ] {
            let mut scratch = PlaneScratch::new();
            let mut dst = vec![42.; n + 1];
            let mut masked = dst.clone();
            let planes: Vec<_> = bands.iter().map(|b| &b[..n]).collect();
            program
                .eval_plane_with_scratch(&planes, PlaneSize::new(n, 1), &mut scratch, &mut dst[..n])
                .unwrap();
            assert_eq!(scratch.retained_bytes(), 0);
            p.eval_slices_masked(&bands, &mask, &mut masked[..n])
                .unwrap();
            let mut slots = vec![0.; bands.len()];
            for i in 0..n {
                for (v, row) in slots.iter_mut().zip(&bands) {
                    *v = row[i];
                }
                let expected = p.eval(&slots);
                same(dst[i], expected);
                same(masked[i], if mask[i] == 0 { f32::NAN } else { expected });
            }
            assert_eq!(dst[n], 42.);
            assert_eq!(masked[n], 42.);
        }
    }
}
