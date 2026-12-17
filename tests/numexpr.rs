//! Integration tests for the numexpr evaluator.

use rastermath::NumexprProgram;
use rastermath::numexpr::Kind;

#[test]
fn constant_half_powers_use_sqrt() {
    for exponent in ["0.5", "(1/2)", "(3/6)", "(0.75 - 0.25)", "(2**-1)"] {
        let expr = format!("b1**{exponent}");
        let p = NumexprProgram::compile(&expr, 1).unwrap();
        assert_eq!(p.kind(), Kind::Double);
        assert!(p.arithmetic_only());
        let output = p.output(0).unwrap();
        assert_eq!(
            output.eval(&[-0.0]).to_bits(),
            (-0.0_f64).to_bits(),
            "{expr}"
        );
        assert_eq!(output.eval(&[9.0]), 3.0, "{expr}");
        let pred = NumexprProgram::compile(&format!("isnan({expr})"), 1).unwrap();
        assert_eq!(pred.eval_all(&[f64::NEG_INFINITY]), [1.0], "{expr}");
    }
    // A runtime exponent that happens to equal half still uses pow.
    for exponent in ["b2", "(b2/2)", "0.5000000000000001"] {
        let expr = format!("isnan(b1**{exponent})");
        let p = NumexprProgram::compile(&expr, 2).unwrap();
        let b2 = if exponent == "b2" { 0.5 } else { 1.0 };
        assert_eq!(p.eval_all(&[f64::NEG_INFINITY, b2]), [0.0], "{expr}");
    }
}

#[test]
fn invert_distinguishes_python_booleans_from_numexpr_booleans() {
    // numexpr 2.14.2 evaluates literal comparisons in Python before building
    // its expression tree. Array comparisons and predicates use logical NOT.
    for (expr, kind, expected) in [
        ("~(1 > 0)", Kind::Whole, -2.0),
        ("~(1 < 0)", Kind::Whole, -1.0),
        ("b1 + ~(1 > 0)", Kind::Whole, -1.0),
        ("~~(1 > 0)", Kind::Whole, 1.0),
        ("~((1/2 > 0) & (3 == 3))", Kind::Whole, -2.0),
        ("~1", Kind::Whole, -2.0),
        ("~(b1 > 0)", Kind::Bool, 0.0),
        ("b1 + ~(b1 > 0)", Kind::Whole, 1.0),
        ("~(0 > b1)", Kind::Bool, 1.0),
        ("~isfinite(1)", Kind::Bool, 0.0),
        ("~(sqrt(1) > 0)", Kind::Bool, 0.0),
    ] {
        let p = NumexprProgram::compile(expr, 1).unwrap();
        assert_eq!(p.eval_all(&[1.0]), [expected], "{expr}");
        assert_eq!(p.kind(), kind, "{expr}");
        assert!(!p.arithmetic_only(), "{expr}");
    }
}

#[test]
fn numexpr_unselected_where_branches_do_not_contaminate_non_finite_results() {
    let prog =
        NumexprProgram::compile("where(1,1/0,b2);where(0,1/0,b2);1/0;where(1,7,b2)", 2).unwrap();
    let bands = [1.0, f64::NAN];
    let out: Vec<f64> = prog.outputs().map(|o| o.eval(&bands)).collect();
    assert_eq!(out[0], f64::MAX);
    assert!(out[1].is_nan());
    assert_eq!(out[2], f64::MAX);
    assert_eq!(out[3], 7.0);
}
