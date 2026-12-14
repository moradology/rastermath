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
