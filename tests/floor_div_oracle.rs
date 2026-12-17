//! NumPy 2.5.5 reference values for the tile dialect.

use rastermath::{PlaneSize, PointwiseProgram, Program, RowScratch};

fn check(got: f64, want: f64, expr: &str, a: f32, b: f32) {
    assert!(
        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
        "{expr} at ({a:?}, {b:?}): {got:?} != {want:?}"
    );
}

// Each case appears in both a full 64-pixel chunk and the scalar tail.
fn check_tiles(expr: &str, cases: &[[f32; 3]]) {
    const N: usize = 96;
    let prog = PointwiseProgram::compile(expr).unwrap();
    let a: [f32; N] = std::array::from_fn(|i| cases[i % cases.len()][0]);
    let b: [f32; N] = std::array::from_fn(|i| cases[i % cases.len()][1]);
    let mut row = [0.0; N];
    let mut slices = [0.0; N];
    let mut plane = [0.0; N];
    prog.eval_row(&[a, b], &mut RowScratch::new(), &mut row);
    prog.eval_slices(&[&a, &b], &mut RowScratch::new(), &mut slices)
        .unwrap();
    Program::from(prog.clone())
        .eval_plane(&[&a, &b], PlaneSize::new(N, 1), &mut plane)
        .unwrap();
    for i in 0..N {
        let [x, y, want] = cases[i % cases.len()];
        for got in [prog.eval(&[x, y]), row[i], slices[i], plane[i]] {
            check(got.into(), want.into(), expr, x, y);
        }
        check(
            prog.eval_f64(&[x.into(), y.into()]),
            want.into(),
            expr,
            x,
            y,
        );
    }
}

#[test]
fn floor_division_near_zero() {
    // MIN_POSITIVE / 2 is subnormal. The smallest subnormal / 2 rounds to zero.
    check_tiles(
        "b1 // b2",
        &[
            [-f32::MIN_POSITIVE, 2., -1.],
            [-f32::from_bits(1), 2., -1.],
            [f32::MIN_POSITIVE, -f32::MAX, -1.],
            [-f32::from_bits(1), -2., 0.],
        ],
    );

    let tile = PointwiseProgram::compile("b1 // b2").unwrap();
    let numexpr = rastermath::NumexprProgram::compile("b1 // b2", 2).unwrap();
    for (bands, want) in [
        ([-f64::MIN_POSITIVE, 2.], -1.),
        ([-f64::from_bits(1), 2.], -1.),
        ([f64::MIN_POSITIVE, -f64::MAX], -1.),
        ([-f64::from_bits(1), -2.], 0.),
        ([-0., 2.], -0.),
    ] {
        assert_eq!(tile.eval_f64(&bands).to_bits(), f64::to_bits(want));
        assert_eq!(numexpr.eval_all(&bands)[0].to_bits(), want.to_bits());
    }
}

#[test]
fn floor_divide_numpy() {
    const INF: f32 = f32::INFINITY;
    const NAN: f32 = f32::NAN;
    // np.floor_divide(a, b) on float32 arrays and on their float64 casts.
    check_tiles(
        "b1 // b2",
        &[
            [1., 0.1, 9.],
            [6., 0.1, 59.],
            [-1602.4318, -0.84338516, 1899.],
            [-1., 0.1, -10.],
            [1., -0.1, -10.],
            [32.503605, 1.398829, 23.],
            [-7., 2., -4.],
            [7., -2., -4.],
            [-6., -2., 3.],
            [1., -INF, -1.],
            [-1., INF, -1.],
            [1., INF, 0.],
            [-1., -INF, 0.],
            [INF, 1., NAN],
            [-INF, 1., NAN],
            [INF, INF, NAN],
            [NAN, 1., NAN],
            [1., NAN, NAN],
            [0., 0., NAN],
            [1., 0., INF],
            [1., -0., -INF],
            [-1., -0., INF],
            [-0., 3., -0.],
            [0., -3., -0.],
            [-0., -3., 0.],
            [0., -INF, -0.],
            [-f32::from_bits(1), f32::MAX, -1.],
            [1e-13, 1e-13, 1.],
        ],
    );
    let prog = PointwiseProgram::compile("b1 // b2").unwrap();
    // Genuine f64 operands have their own rounding boundary.
    assert_eq!(prog.eval_f64(&[1., 0.1]), 9.);
    assert_eq!(prog.eval_f64(&[1., 0.1_f64.next_down()]), 10.);
    assert_eq!(prog.eval_f64(&[f64::MAX, 0.5]), f64::INFINITY);
}

#[test]
fn divmod_reconstructs_the_dividend_at_rounded_boundaries() {
    // np.divmod returns these exactly reconstructible pairs. In general
    // multiplication and addition can themselves round in floating point.
    let cases = [
        [1., 0.1, 0.09999999],
        [6., 0.1, 0.09999991],
        [-1602.4318, -0.84338516, -0.8433439],
        [-1., 0.1, 1.4901161e-8],
        [1., -0.1, -1.4901161e-8],
        [32.503605, 1.398829, 0.33053827],
        [-7., 2., 1.],
        [7., -2., -1.],
        [6., -2., -0.],
    ];
    check_tiles("b1 % b2", &cases);
    check_tiles(
        "(b1 // b2) * b2 + (b1 % b2)",
        &cases.map(|[a, b, _]| [a, b, a]),
    );
}

#[test]
fn reversed_clip_bounds() {
    // np.clip(x, min(lo, hi), max(lo, hi)). Raw np.clip(5, 3, 1) gives 1.
    check_tiles(
        "clip(b1, b2, 1)",
        &[
            [5., 3., 3.],
            [2., 3., 2.],
            [0., 3., 1.],
            [0., -1., 0.],
            [f32::NAN, 3., f32::NAN],
            [5., f32::NAN, f32::NAN],
        ],
    );
}

#[test]
fn floor_div_is_distinct_from_floor_of_division() {
    use rastermath::{GpuUnsupported, wire::Op};
    let prog = PointwiseProgram::compile("b1 // 0.1").unwrap();
    assert_eq!(
        prog.ops(),
        &[Op::LoadBand(0), Op::PushConst(0.1), Op::FloorDiv]
    );
    assert_eq!(prog.check_gpu(), Err(GpuUnsupported::Op(Op::FloorDiv)));
    assert!(PointwiseProgram::from_ops(vec![Op::PushConst(1.), Op::FloorDiv], vec![]).is_err());
    let mut out = [0.; 65];
    Program::from(prog)
        .eval_plane(&[&[1.; 65]], PlaneSize::new(65, 1), &mut out)
        .unwrap();
    assert_eq!(out, [9.; 65]);
    let rounded = PointwiseProgram::compile("floor(b1 / 0.1)").unwrap();
    Program::from(rounded)
        .eval_plane(&[&[1.; 65]], PlaneSize::new(65, 1), &mut out)
        .unwrap();
    assert_eq!(out, [10.; 65]);
}
