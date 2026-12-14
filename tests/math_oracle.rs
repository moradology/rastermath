//! Measure fractional binary32 ULPs against unrounded binary64 references.
//! Use full VM rows so wasm CI exercises the SIMD kernels.
use rastermath::{PointwiseProgram, RowScratch};

fn sweep(expr: &str, inputs: &[f32], reference: impl Fn(f64) -> f64, limit: f64) {
    let p = PointwiseProgram::compile(expr).unwrap();
    let mut out = vec![0.0; inputs.len()];
    p.eval_slices(&[inputs], &mut RowScratch::new(), &mut out)
        .unwrap();
    let mut worst = (0.0, 0.0);
    for (&x, y) in inputs.iter().zip(out) {
        let exact = reference(f64::from(x));
        let rounded = exact as f32;
        if !rounded.is_finite() || rounded == 0.0 {
            assert!(
                y.to_bits() == rounded.to_bits() || (y.is_nan() && rounded.is_nan()),
                "{expr}({x}) = {y}, expected {rounded}"
            );
            continue;
        }
        // Binade of the exact result, including the constant subnormal spacing.
        let exponent = (exact.abs().to_bits() >> 52) as i32 - 1023;
        let ulp = 2_f64.powi((exponent - 23).max(-149));
        let error = (f64::from(y) - exact).abs() / ulp;
        assert!(
            error <= limit,
            "{expr} at {x:?}: {y:?} vs {exact:?}, {error} ULP"
        );
        if error > worst.0 {
            worst = (error, x);
        }
    }
    eprintln!(
        "{expr}: {} inputs, worst {:.6} ULP at {:?}",
        inputs.len(),
        worst.0,
        worst.1
    );
}

#[test]
fn tangent_grid_and_poles() {
    let mut xs: Vec<_> = (-500_000..=500_000).map(|i| i as f32 / 5000.0).collect();
    for k in -32..32 {
        let center = ((f64::from(k) + 0.5) * std::f64::consts::PI) as f32;
        let (mut lo, mut hi) = (center, center);
        xs.push(center);
        for _ in 0..64 {
            lo = lo.next_down();
            hi = hi.next_up();
            xs.extend([lo, hi]);
        }
    }
    sweep("tan(b1)", &xs, f64::tan, 3.5);
}

#[test]
fn logarithms_across_binades_and_near_one() {
    let mut xs = vec![
        1.1320268,
        1.1454641,
        1.0429555,
        1.0_f32.next_down(),
        1.0_f32.next_up(),
        f32::from_bits(1),
        f32::MAX,
        f32::INFINITY,
        -1.0,
        -0.0,
        0.0,
        f32::NAN,
    ];
    xs.extend((1..0x7f80_0000).step_by(8191).map(f32::from_bits));
    xs.extend((0x3f00_0000..0x4000_0000).step_by(63).map(f32::from_bits));
    for (expr, reference) in [
        ("log(b1)", f64::ln as fn(f64) -> f64),
        ("log10(b1)", f64::log10),
        ("log2(b1)", f64::log2),
    ] {
        // Tile logs map nonpositive inputs to nodata.
        sweep(
            expr,
            &xs,
            |x| if x > 0.0 { reference(x) } else { f64::NAN },
            2.0,
        );
    }
}

#[test]
fn exp_grid_and_reduction_boundaries() {
    let mut xs = vec![-59.95691, f32::NEG_INFINITY, f32::INFINITY, f32::NAN];
    for k in -150..=128 {
        let x = ((f64::from(k) + 0.5) * std::f64::consts::LN_2) as f32;
        xs.extend([x.next_down(), x, x.next_up(), x]);
    }
    xs.extend((-425984..=364544).map(|i| i as f32 / 4096.0));
    sweep("exp(b1)", &xs, f64::exp, 2.0);
}

#[test]
fn floor_bit_patterns() {
    let p = PointwiseProgram::compile("floor(b1)").unwrap();
    let mut xs = vec![-0.0, 0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    for x in [
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        0.5,
        1.0,
        8388608.0,
        f32::MAX,
    ] {
        for v in [x.next_down(), x, x.next_up()] {
            xs.extend([v, -v]);
        }
    }
    xs.extend((0..1_000_000u32).map(|i| f32::from_bits(i.wrapping_mul(0x9e37_79b9))));
    let mut out = vec![0.0; xs.len()];
    p.eval_slices(&[&xs], &mut RowScratch::new(), &mut out)
        .unwrap();
    for (x, y) in xs.into_iter().zip(out) {
        assert!(
            y.to_bits() == x.floor().to_bits() || (x.is_nan() && y.is_nan()),
            "floor({x:?}) = {y:?}"
        );
    }
}
