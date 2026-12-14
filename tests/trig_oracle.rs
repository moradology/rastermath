//! Exercise full SIMD rows against independent double-precision trig references.

use rastermath::{PointwiseProgram, RowScratch};

#[test]
fn sin_cos_near_axes_and_quadrant_boundaries() {
    // Even k puts sin near zero, odd k puts cos near zero. Halfway between
    // axes the reduced argument reaches the ends of the polynomial interval.
    let limit = (6400.0 / std::f64::consts::FRAC_PI_4).floor() as i32;
    for (expr, reference) in [
        ("sin(b1)", f64::sin as fn(f64) -> f64),
        ("cos(b1)", f64::cos),
    ] {
        let program = PointwiseProgram::compile(expr).unwrap();
        let mut scratch = RowScratch::new();
        for n in -limit..=limit {
            let center = (f64::from(n) * std::f64::consts::FRAC_PI_4) as f32;
            let mut below = center;
            let mut above = center;
            let mut row = [center; 12];
            for pair in row[..8].as_chunks_mut::<2>().0 {
                below = below.next_down();
                above = above.next_up();
                pair.copy_from_slice(&[below, above]);
            }
            let mut out = [0.0; 12];
            program.eval_row(&[row], &mut scratch, &mut out);
            for (x, actual) in row.into_iter().zip(out) {
                let expected = reference(f64::from(x)) as f32;
                let ulps = actual.to_bits().abs_diff(expected.to_bits());
                assert!(
                    ulps <= 2,
                    "{expr} at {x:?}: {actual:?} vs {expected:?} ({ulps} ULP)"
                );
            }
        }
    }
}

#[test]
fn cosine_and_reciprocal_near_1425_half_pi() {
    let x = 2238.384765625_f64 as f32;
    let cosine = f64::from(x).cos() as f32;
    for (expr, expected) in [("cos(b1)", cosine), ("1 / cos(b1)", 1.0 / cosine)] {
        let program = PointwiseProgram::compile(expr).unwrap();
        let mut out = [0.0; 4];
        program.eval_row(&[[x; 4]], &mut RowScratch::new(), &mut out);
        assert_eq!(out, [expected; 4], "{expr}");
    }
}
