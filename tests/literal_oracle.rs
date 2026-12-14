//! Decimal inputs straddling binary32 midpoints that coincide in binary64.

use rastermath::{NumexprProgram, PointwiseProgram, RowScratch, wire::Op};

#[test]
fn literals_round_once_at_each_precision() {
    // 2^-150 = 7.0064923216240853546...e-46, half a subnormal step.
    // 3 * 2^-150 = 2.10194769648722560638...e-45, between bits 1 and 2.
    for (text, narrow, wide) in [
        ("16777217.000000001", 16777218.0_f32, 16777217.0_f64),
        ("16777217", 16777216.0, 16777217.0),
        ("16777218.999999999", 16777218.0, 16777219.0),
        ("7.00649232162408535e-46", 0.0, 2.0_f64.powi(-150)),
        (
            "7.00649232162408536e-46",
            f32::from_bits(1),
            2.0_f64.powi(-150),
        ),
        (
            "2.101947696487225606e-45",
            f32::from_bits(1),
            3.0 * 2.0_f64.powi(-150),
        ),
        (
            "2.101947696487225607e-45",
            f32::from_bits(2),
            3.0 * 2.0_f64.powi(-150),
        ),
        ("0.1", 0.1, 0.1),
        ("1e40", f32::INFINITY, 1e40),
    ] {
        for sign in ["", "-"] {
            let expr = format!("{sign}{text}");
            let p = PointwiseProgram::compile(&expr).unwrap();
            let want = if sign.is_empty() { narrow } else { -narrow };
            let want64 = if sign.is_empty() { wide } else { -wide };
            assert_eq!(p.eval(&[]).to_bits(), want.to_bits(), "{expr}");
            assert_eq!(p.eval_f64(&[]).to_bits(), want64.to_bits(), "{expr}");
            assert_eq!(
                NumexprProgram::parse(&expr, 0).unwrap().eval_all(&[])[0].to_bits(),
                want64.to_bits(),
                "{expr}"
            );
            let mut out = [0.0; 65];
            p.eval_slices(&[], &mut RowScratch::new(), &mut out)
                .unwrap();
            assert_eq!(out.map(f32::to_bits), [want.to_bits(); 65], "{expr}");
            let rebuilt = PointwiseProgram::from_ops(p.ops().to_vec(), vec![]).unwrap();
            assert_eq!(rebuilt, p, "{expr}");
            assert_eq!(rebuilt.eval(&[]).to_bits(), want.to_bits());
            assert_eq!(rebuilt.eval_f64(&[]).to_bits(), f64::from(want).to_bits());
        }
    }
}

#[test]
fn folded_and_unfolded_constants_keep_their_precision() {
    let p = PointwiseProgram::compile("b1 % 2 + 16777217.000000001 - 16777217").unwrap();
    assert!(p.ops().iter().any(|op| matches!(op, Op::ModPow2(_))));
    assert_eq!(p.eval(&[4.0]), 2.0);
    assert_eq!(p.eval_f64(&[4.0]), 0.0);

    // A power of two only after rounding to f32.
    let p = PointwiseProgram::compile("b1 % 2.000000001").unwrap();
    assert!(matches!(p.ops().last(), Some(Op::ModPow2(_))));
    assert_eq!(p.eval(&[2.0]), 0.0);
    assert_eq!(p.eval_f64(&[2.0]), 2.0);
}
