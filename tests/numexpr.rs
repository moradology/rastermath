//! Integration tests for the numexpr evaluator.

use rastermath::NumexprProgram;

#[test]
fn numexpr_reads_track_unselected_branches_per_output_without_leaking() {
    let prog = NumexprProgram::parse("where(1,1/0,b2);1/0;where(1,7,b2)", 2).unwrap();
    let bands = [1.0, f64::NAN];
    let out: Vec<f64> = prog.outputs().map(|o| o.eval(&bands)).collect();
    assert!(out[0].is_nan());
    assert_eq!(out[1], f64::MAX);
    assert_eq!(out[2], 7.0);
}
