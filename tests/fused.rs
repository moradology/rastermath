//! Differential tests against the scalar bytecode interpreter.
use rastermath::{BufferRole, EvalError, PlaneScratch, PointwiseProgram, Program, RowScratch};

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
    p.eval_plane_with_scratch(&[&a, &b], 11, 3, &mut scratch, &mut out)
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
