//! Integration tests for the numexpr evaluator.

use rastermath::NumexprProgram;

#[test]
fn numexpr_unselected_where_branches_do_not_contaminate_non_finite_results() {
    let prog =
        NumexprProgram::parse("where(1,1/0,b2);where(0,1/0,b2);1/0;where(1,7,b2)", 2).unwrap();
    let bands = [1.0, f64::NAN];
    let out: Vec<f64> = prog.outputs().map(|o| o.eval(&bands)).collect();
    assert_eq!(out[0], f64::MAX);
    assert!(out[1].is_nan());
    assert_eq!(out[2], f64::MAX);
    assert_eq!(out[3], 7.0);
}

// Order from exact integer arithmetic, including a float operand given as a
// rational numerator/denominator. Exercise both operand orders and membership.
fn compare(lhs: &str, rhs: &str, bands: &[f64], a: i128, b: i128) {
    for (l, r, x, y) in [(lhs, rhs, a, b), (rhs, lhs, b, a)] {
        let expr = format!(
            "({l}) == ({r}); ({l}) != ({r}); ({l}) < ({r}); ({l}) <= ({r}); \
             ({l}) > ({r}); ({l}) >= ({r}); in({l}, {r}); ~in({l}, {r}); in({l}, {r}, {l})"
        );
        let expected = [
            x == y,
            x != y,
            x < y,
            x <= y,
            x > y,
            x >= y,
            x == y,
            x != y,
            true,
        ];
        let p = NumexprProgram::parse(&expr, bands.len()).unwrap();
        assert_eq!(
            p.eval_all(bands),
            expected.map(|v| f64::from(u8::from(v))),
            "{expr} {bands:?}"
        );
    }
}

#[test]
fn exact_comparison_and_membership() {
    let hi = 1_i128 << 54;
    compare("(b1 << 54) | 1", "b1 << 54", &[1.0], hi + 1, hi);
    compare("-((b1 << 54) | 1)", "-(1 << 54)", &[1.0], -hi - 1, -hi);
    compare(
        "where(b1, (b1 << 54) | 1, b2)",
        "18014398509481985",
        &[1.0, f64::NAN],
        hi + 1,
        hi + 1,
    );
    let min = i128::from(i64::MIN);
    let max = i128::from(i64::MAX);
    compare("b1 << 63", "(b1 << 63) | 1", &[1.0], min, min + 1);
    compare("~(b1 << 63)", "xor(~(b1 << 63), 1)", &[1.0], max, max - 1);
    compare("~(b1 << 63)", "9223372036854775807", &[1.0], max, max);
    compare("b1 << 63", "-9223372036854775808", &[1.0], min, min);
    compare("-9223372036854775808 | 1", "b1 << 63", &[1.0], min + 1, min);
    compare("-(b1 << 63)", "~(b1 << 63)", &[1.0], -min, max);
    compare(
        "9007199254740993 >> 0",
        "1 << 53",
        &[],
        (1 << 53) + 1,
        1 << 53,
    );
    assert!(NumexprProgram::parse("0 < (b1 << 54) < 1", 1).is_err());
}

#[test]
fn exact_int_vs_float() {
    for shift in 53..=62 {
        let hi = 1_i128 << shift;
        let step = 1_i128 << (shift - 52);
        for low in [0, 1, step - 1, step, step + 1] {
            let lhs = format!("(b1 << {shift}) | {low}");
            for float in [hi, hi + step] {
                compare(&lhs, "b2", &[1.0, float as f64], hi + low, float);
                compare(
                    &format!("-({lhs})"),
                    "-b2",
                    &[1.0, float as f64],
                    -(hi + low),
                    -float,
                );
            }
        }
    }
    let max = i128::from(i64::MAX);
    compare("~(b1 << 63)", "9223372036854775808.0", &[1.0], max, max + 1);
    compare(
        "(b1 << 63) | 1",
        "-9223372036854775808.0",
        &[1.0],
        -max,
        -max - 1,
    );
    compare(
        "b1 << 63",
        "b2",
        &[1.0, f64::NEG_INFINITY],
        -max - 1,
        -max - 2,
    );
    compare("~(b1 << 63)", "b2", &[1.0, f64::INFINITY], max, max + 1);
    for i in [-1, 0, 1] {
        for half in [-3, -1, 0, 1, 3] {
            compare("b1 << 0", "b2", &[i as f64, half as f64 / 2.0], 2 * i, half);
        }
    }
}

#[test]
fn comparison_preserves_missing_and_unordered_semantics() {
    let p = NumexprProgram::parse(
        "(b1 << 54) == b2; in(b2, 0); in(b1 << 54, b2, 1 << 54); \
         (b1 << 54) != sqrt(-1); (b1 << 54) >= sqrt(-1); in(b1 << 54, sqrt(-1)); \
         (b1 << -1) == 0; (b1 << -1) != 0",
        2,
    )
    .unwrap();
    for bands in [&[1.0][..], &[1.0, f64::NAN]] {
        let out = p.eval_all(bands);
        assert!(out[0].is_nan() && out[1].is_nan());
        assert_eq!(&out[2..], &[1.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    }
}

#[test]
fn exact_integer_arithmetic_in_comparisons() {
    for expr in [
        "9007199254740993 + 0 == 9007199254740993",
        "((b1 << 54) | 1) * 1 == ((b1 << 54) | 1)",
        "-(9007199254740994 - 1) == -9007199254740993",
        "9223372036854775807 + 1 > 9223372036854775807",
        "(b1 << 63) - 2048 < (b1 << 63)",
        "9223372036854775807 * 2 > 9223372036854775807",
        "-(b1 << 63) > 9223372036854775807",
    ] {
        assert_eq!(
            NumexprProgram::parse(expr, 1).unwrap().eval_all(&[1.0]),
            [1.0],
            "{expr}"
        );
    }
}
