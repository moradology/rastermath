//! Exercise variable powers in full SIMD rows against double and single precision.

use rastermath::{PointwiseProgram, RowScratch};

fn check(
    program: &PointwiseProgram,
    scratch: &mut RowScratch<4>,
    bases: [f32; 4],
    powers: [f32; 4],
) {
    let mut out = [0.0; 4];
    program.eval_row(&[bases, powers], scratch, &mut out);
    for ((a, b), actual) in bases.into_iter().zip(powers).zip(out) {
        for expected in [f64::from(a).powf(f64::from(b)) as f32, a.powf(b)] {
            let ulps = actual.to_bits().abs_diff(expected.to_bits());
            let relative = (f64::from(actual) - f64::from(expected)).abs() / f64::from(expected);
            assert!(
                actual == expected || (ulps <= 4 && relative < 2e-6),
                "{a:?} ** {b:?}: {actual:?} vs {expected:?} ({ulps} ULP)"
            );
        }
    }
}

#[test]
fn fractional_pow_regression() {
    let program = PointwiseProgram::compile("b1 ** b2").unwrap();
    let mut scratch = RowScratch::new();
    for a in [18.0_f32.next_down(), 18.0, 18.0_f32.next_up()] {
        for b in [26.5_f32.next_down(), 26.5, 26.5_f32.next_up()] {
            check(&program, &mut scratch, [a; 4], [b; 4]);
        }
    }
    check(
        &program,
        &mut scratch,
        [1.0001, 0.9999, 2.0001, 18.0],
        [100000.0, 100000.0, -120.0, 26.5],
    );
    check(
        &program,
        &mut scratch,
        [1e-30, 1e30, 1e-37, 1e37],
        [-1.2, 1.2, 0.75, -0.75],
    );
}

#[test]
fn positive_pow_across_binades() {
    let program = PointwiseProgram::compile("b1 ** b2").unwrap();
    let mut scratch = RowScratch::new();
    for a in [
        f32::from_bits(1),
        f32::MIN_POSITIVE.next_down(),
        f32::MIN_POSITIVE,
        1e-37,
        1e-30,
        0.5,
        std::f32::consts::FRAC_1_SQRT_2,
        0.9999,
        1.0_f32.next_down(),
        1.0_f32.next_up(),
        1.0001,
        std::f32::consts::SQRT_2,
        2.0,
        2.0001,
        18.0,
        1e30,
        f32::MAX,
    ] {
        // Target log2(result) directly, including both ends of the reduced
        // polynomial interval. Keep boundary fallbacks out of ordinary rows.
        let log = f64::from(a).log2();
        for k in -126..127 {
            for j in 0..8 {
                let powers = std::array::from_fn(|i| {
                    let t = f64::from(k) + f64::from(4 * j + i as i32) / 32.0;
                    let b = (t / log) as f32;
                    // Avoid the separate small-integer squaring path.
                    if b.fract() == 0.0 && b.abs() <= 16.0 {
                        b.next_up()
                    } else {
                        b
                    }
                });
                check(&program, &mut scratch, [a; 4], powers);
            }
        }
        for t in [-150.0, -149.0, -126.0, 127.0, 128.0] {
            let b = (t / log) as f32;
            for power in [b.next_down(), b, b.next_up()] {
                check(&program, &mut scratch, [a; 4], [power; 4]);
            }
        }
    }
}

const WIDTHS: [usize; 4] = [63, 64, 65, 129];

#[test]
fn integer_pow_thresholds() {
    for (base, power, threshold, expected) in [
        (5.0, "b1 ** 2", "25", 25.0),
        // Even with f64 log reduction, the approximation rounded one ULP low.
        (7.0, "b1 ** -1", "0.14285715", 1.0 / 7.0),
    ] {
        let comparison = format!("{power} >= {threshold}");
        for (expr, value) in [
            (power.to_owned(), expected),
            (format!("{power} == {threshold}"), 1.0),
            (comparison.clone(), 1.0),
            (format!("where({comparison}, 1, 0)"), 1.0),
        ] {
            let program = PointwiseProgram::compile(&expr).unwrap();
            assert_eq!(program.eval(&[base]), value);
            for width in WIDTHS {
                let mut out = vec![0.0; width];
                program
                    .eval_slices(&[&vec![base; width]], &mut RowScratch::new(), &mut out)
                    .unwrap();
                assert_eq!(out, vec![value; width], "{expr}, width {width}");
            }
        }
    }
}

#[test]
fn small_integer_pow_bits() {
    let mut bases: Vec<f32> = (-20..=20).map(|i| i as f32).collect();
    bases.extend([
        -0.0,
        0.5,
        -0.5,
        1.1,
        -1.1,
        1.0_f32.next_down(),
        1.0_f32.next_up(),
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE.next_down(),
        f32::MIN_POSITIVE,
        1e-20,
        -1e-20,
        f32::MAX.sqrt(),
        f32::MAX.sqrt().next_up(),
        f32::MAX,
        f32::MIN,
        f32::NAN,
        f32::from_bits(0xffc01234),
        f32::from_bits(0x7f800001),
        f32::INFINITY,
        f32::NEG_INFINITY,
    ]);
    let dynamic = PointwiseProgram::compile("b1 ** b2").unwrap();
    let mut scratch = RowScratch::new();
    for k in -16..=16 {
        let constant = PointwiseProgram::compile(&format!("b1 ** {k}")).unwrap();
        for width in WIDTHS {
            let mut out = vec![0.0; width];
            let mut check = |a: &[f32], b: &[f32], is_constant: bool| {
                if is_constant {
                    constant.eval_slices(&[a], &mut scratch, &mut out).unwrap();
                } else {
                    dynamic
                        .eval_slices(&[a, b], &mut scratch, &mut out)
                        .unwrap();
                }
                for (i, &actual) in out.iter().enumerate() {
                    let expected = dynamic.eval(&[a[i], b[i]]);
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{} ** {}, width {width}, pixel {i}, constant={is_constant}",
                        a[i],
                        b[i]
                    );
                }
            };
            let a: Vec<_> = bases.iter().copied().cycle().take(width).collect();
            let mut b = vec![k as f32; width];
            check(&a, &b, true);
            check(&a, &b, false);

            // Rotate through all 33 exponents for each base across iterations.
            for (i, power) in b.iter_mut().enumerate() {
                *power = ((k + 16 + i as i32) % 33 - 16) as f32;
            }
            check(&a, &b, false);

            // One small integer in each quartet, rotating its lane. Keep the
            // neighbors positive and normal so they don't force a fallback.
            for batch in bases.chunks(width / 4) {
                let mut a = vec![3.0; width];
                let mut b = vec![0.5; width];
                for (j, &base) in batch.iter().cycle().take(width / 4).enumerate() {
                    let i = 4 * j + j % 4;
                    a[i] = base;
                    b[i] = k as f32;
                }
                check(&a, &b, false);
            }
        }
    }
}

#[test]
fn constant_powers_against_powf() {
    let mut bases = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        -1.25,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        2.0_f32.powi(65),
    ];
    let mut seed = 61_u32;
    for _ in 0..4096 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = f32::from_bits(seed);
        if x.is_finite() {
            bases.push(x);
        }
        // Keep half the cases in a range with finite, nonzero powers.
        bases.push((seed as i32) as f32 / 268435456.0);
    }
    for b in (-17..=17).map(|n| n as f32).chain([0.5, -1.25, 16.5]) {
        let p = PointwiseProgram::compile(&format!("b1 ** {b}")).unwrap();
        let mut out = vec![0.0; bases.len()];
        p.eval_slices(&[&bases], &mut RowScratch::new(), &mut out)
            .unwrap();
        for (&a, row) in bases.iter().zip(out) {
            let wide = f64::from(a).powf(f64::from(b));
            let scalar = p.eval(&[a]);
            let double = p.eval_f64(&[f64::from(a)]);
            assert!(
                double.to_bits() == wide.to_bits() || (wide.is_nan() && double.is_nan()),
                "{a} ** {b}: {double} vs {wide}"
            );
            let integer = b.fract() == 0.0 && b.abs() <= 16.0;
            if integer {
                assert_eq!(row.to_bits(), scalar.to_bits(), "{a} ** {b}");
            }
            for (got, want, limit) in [
                (scalar, wide as f32, 1),
                (scalar, a.powf(b), 1),
                (row, wide as f32, if integer { 1 } else { 4 }),
            ] {
                if want.is_nan() {
                    assert!(got.is_nan(), "{a} ** {b} = {got}");
                } else if !want.is_finite() || want == 0.0 {
                    assert_eq!(got.to_bits(), want.to_bits(), "{a} ** {b}");
                } else {
                    assert!(
                        got.is_finite() && got.to_bits().abs_diff(want.to_bits()) <= limit,
                        "{a} ** {b}: {got} vs {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn powers_and_nodata() {
    for expr in ["b1 ** 2", "b1 ** -2", "2 ** 0"] {
        assert!(rastermath::Program::compile(expr).unwrap().nan_strict());
    }
    for expr in [
        "b1 ** 0",
        "b1 ** -0",
        "b1 ** b2",
        "grad(b1 ** 0)",
        "1 ** b1",
    ] {
        assert!(!rastermath::Program::compile(expr).unwrap().nan_strict());
    }
}

#[test]
fn power_identity_preserves_nodata() {
    let p = PointwiseProgram::compile("1 / (b1 ** 1 - b1)").unwrap();
    assert!(p.eval(&[6.0]).is_nan());
    for neighbor in [6.0, 0.0, -1.0, f32::NAN, f32::INFINITY] {
        let mut out = [0.0; 4];
        p.eval_row(
            &[[6.0, 6.0, 6.0, neighbor]],
            &mut RowScratch::new(),
            &mut out,
        );
        assert!(out[..3].iter().all(|x| x.is_nan()), "{neighbor}: {out:?}");
    }
}

#[test]
fn dynamic_pow_does_not_depend_on_neighboring_lanes() {
    let p = PointwiseProgram::compile("b1 ** b2").unwrap();
    let mut scratch = RowScratch::new();
    let mut eval = |a, b| {
        let mut out = [0.0_f32; 8];
        p.eval_row(&[a, b], &mut scratch, &mut out);
        out
    };
    // Include ordinary powers where the WASM polynomial and powf differ by one ULP,
    // plus every reason for bypassing the polynomial, including exponent range.
    let cases = [
        (18.0, 26.5),
        (6.0, 0.5),
        (3.0, 1.5),
        (1.0001, 100000.0),
        (6.0, 1.0),
        (7.0, -1.0),
        (5.0, 2.0),
        (f32::NAN, 0.0),
        (-0.0, 3.0),
        (0.0, -1.0),
        (-3.0, 0.5),
        (f32::from_bits(1), 0.5),
        (f32::NAN, 0.5),
        (f32::INFINITY, 1.5),
        (2.0, f32::INFINITY),
        (1.0, f32::NAN),
        (2.0, 140.0),
        (2.0, -149.0),
    ];
    for (x, y) in cases {
        let expected = eval([x; 8], [y; 8])[0];
        let oracle = f64::from(x).powf(f64::from(y)) as f32;
        if oracle.is_nan() {
            assert!(expected.is_nan());
        } else if !oracle.is_normal() || (y.fract() == 0.0 && y.abs() <= 16.0) {
            assert_eq!(expected.to_bits(), oracle.to_bits(), "{x} ** {y}");
        } else {
            assert!(expected.to_bits().abs_diff(oracle.to_bits()) <= 4);
        }
        for (u, v) in cases {
            for lane in 0..8 {
                let mut a = [u; 8];
                let mut b = [v; 8];
                a[lane] = x;
                b[lane] = y;
                let got = eval(a, b)[lane];
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "lane {lane}: {x} ** {y} surrounded by {u} ** {v}"
                );
            }
        }
    }
}

#[test]
fn dynamic_pow_tail_matches_full_chunk() {
    fn check_tail<const N: usize>(p: &PointwiseProgram) {
        let mut scratch = RowScratch::new();
        for (a, b) in [(18.0, 26.5), (6.0, 0.5), (3.0, 1.5), (7.0, -1.0)] {
            let mut out = [0.0; N];
            p.eval_row(&[[a; N], [b; N]], &mut scratch, &mut out);
            assert_eq!(
                out.map(f32::to_bits),
                [out[0].to_bits(); N],
                "{a} ** {b}, N={N}"
            );
        }
    }
    let p = PointwiseProgram::compile("b1 ** b2").unwrap();
    check_tail::<5>(&p);
    check_tail::<6>(&p);
    check_tail::<7>(&p);
}
