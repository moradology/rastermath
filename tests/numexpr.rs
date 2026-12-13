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
