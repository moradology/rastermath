//! NumPy 2.5.5, numexpr 2.14.2 and SciPy 1.18.1 controls for issue #72.
use rastermath::{NumexprProgram, PlaneSize, PointwiseProgram, Program, RowScratch};

#[test]
fn source_literals_keep_each_precision() {
    let p = PointwiseProgram::compile("b1 == 0.1").unwrap();
    assert_eq!(p.eval_f64(&[0.1]), 1.0);
    assert_eq!(p.eval_f64(&[f64::from(0.1_f32)]), 0.0);
    assert_eq!(p.eval(&[0.1]), 1.0);
    let mut row = [0.0; 17];
    p.eval_row(&[[0.1; 17]], &mut RowScratch::new(), &mut row);
    assert_eq!(row, [1.0; 17]);
    assert_eq!(
        NumexprProgram::compile("b1 == 0.1", 1)
            .unwrap()
            .eval_all(&[0.1]),
        [1.0]
    );
    // Raw bytecode only carries f32 literals, while keeping program identity.
    let raw = PointwiseProgram::from_ops(p.ops().to_vec(), p.bands().to_vec()).unwrap();
    assert_eq!(raw, p);
    assert_eq!(format!("{raw:?}"), format!("{p:?}"));
    assert_eq!(raw.eval_f64(&[0.1]), 0.0);
    assert_eq!(raw.eval_f64(&[f64::from(0.1_f32)]), 1.0);
    for (src, expected) in [("1e60", 1e60), ("1e-60", 1e-60), ("16777217", 16777217.0)] {
        assert_eq!(
            PointwiseProgram::compile(src).unwrap().eval_f64(&[]),
            expected
        );
    }
}

#[test]
fn folded_divisors_keep_literal_order_and_precision() {
    let p = PointwiseProgram::compile("(b1 % 2.00000001) + (b2 % 4) + 0.1").unwrap();
    assert_eq!(p.eval_f64(&[2., 5.]), 3.1);
    assert_eq!(p.eval(&[2., 5.]), 1.1);
}

#[test]
fn literal_half_is_sqrt_but_band_exponent_is_pow() {
    for (rhs, sign) in [("0.5", -1.0_f64), ("b2", 1.0)] {
        let power = format!("b1 ** {rhs}");
        let angle = format!("arctan2({power}, b1)");
        let n = if rhs == "b2" { 2 } else { 1 };
        for (src, expected) in [(power, sign * 0.0), (angle, sign * std::f64::consts::PI)] {
            let p = PointwiseProgram::compile(&src).unwrap();
            let inputs = &[-0.0, 0.5][..n];
            assert_eq!(p.eval_f64(inputs).to_bits(), expected.to_bits(), "{src}");
            assert_eq!(
                NumexprProgram::compile(&src, n).unwrap().eval_all(inputs)[0].to_bits(),
                expected.to_bits(),
                "{src}"
            );
            let bits = (expected as f32).to_bits();
            assert_eq!(p.eval(&[-0.0, 0.5][..n]).to_bits(), bits);
            let mut row = [0.0; 67];
            p.eval_row(
                &[[-0.0; 67], [0.5; 67]][..n],
                &mut RowScratch::new(),
                &mut row,
            );
            assert_eq!(row.map(f32::to_bits), [bits; 67]);
        }
    }
    // Literal ** 0.5 compiles to sqrt, so (-inf) ** 0.5 yields NaN (matching NumPy/numexpr;
    // NumexprProgram::eval_all applies nan_to_num so NaN becomes 0.0 instead of f64::MAX).
    let neg_inf_sqrt = PointwiseProgram::compile("b1 ** 0.5").unwrap();
    assert!(neg_inf_sqrt.eval_f64(&[f64::NEG_INFINITY]).is_nan());
    assert!(neg_inf_sqrt.eval(&[f32::NEG_INFINITY]).is_nan());
    assert_eq!(
        NumexprProgram::compile("isnan(b1 ** 0.5)", 1)
            .unwrap()
            .eval_all(&[f64::NEG_INFINITY]),
        [1.0]
    );
    assert_eq!(
        NumexprProgram::compile("b1 ** 0.5", 1)
            .unwrap()
            .eval_all(&[f64::NEG_INFINITY]),
        [0.0]
    );
}

#[test]
fn mean_zero_sign_matches_numpy_mean_and_scipy_uniform_filter() {
    let mean = Program::compile("focal_mean(b1, 1)").unwrap();
    let angle = Program::compile("arctan2(focal_mean(b1, 1), -1)").unwrap();
    let mut out = [0.0];
    for src in [[-1., 1., 0., 0., 0., 0., 0., 0., 0.], [-0.; 9]] {
        mean.eval_plane(&[&src], PlaneSize::new(3, 3), &mut out)
            .unwrap();
        assert_eq!(out[0].to_bits(), 0);
        angle
            .eval_plane(&[&src], PlaneSize::new(3, 3), &mut out)
            .unwrap();
        assert_eq!(out[0], std::f32::consts::PI);
    }
    // A negative nonzero mean that rounds to zero must retain its sign.
    let mut src = [0.; 9];
    src[0] = -f32::from_bits(1);
    mean.eval_plane(&[&src], PlaneSize::new(3, 3), &mut out)
        .unwrap();
    assert_eq!(out[0].to_bits(), (-0.0_f32).to_bits());
}

#[test]
fn cancellation_across_focal_block_boundaries() {
    for radius in [1, 2, 5] {
        let k = 2 * radius + 1;
        let w = 4 * k;
        let h = 3 * k;
        // Every k-wide row contains one cancelling pair, even in shifted windows.
        let src: Vec<f32> = (0..w * h)
            .map(|i| match i % k {
                0 => -1.0,
                1 => 1.0,
                _ => 0.0,
            })
            .collect();
        let mut out = vec![f32::NAN; (w - k + 1) * (h - k + 1)];
        Program::compile(&format!("focal_mean(b1, {radius})"))
            .unwrap()
            .eval_plane(&[&src], PlaneSize::new(w, h), &mut out)
            .unwrap();
        assert!(out.iter().all(|x| x.to_bits() == 0));
    }
}
