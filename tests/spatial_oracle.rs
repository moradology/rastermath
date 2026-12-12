//! Compare complete expression evaluation to valid-window NumPy and SciPy results.
use rastermath::Program;

#[test]
fn spatial_matches_numpy_and_scipy() {
    let data = std::env::var_os("SPATIAL_FIXTURE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "tests/fixtures/spatial.tsv".into());
    let text = std::fs::read_to_string(data).unwrap();
    assert_eq!(text.lines().count(), 75);
    for (i, line) in text.lines().enumerate() {
        let mut fields = line.split('\t');
        let expr = fields.next().unwrap();
        let w: usize = fields.next().unwrap().parse().unwrap();
        let h: usize = fields.next().unwrap().parse().unwrap();
        let parse = |s: &str| {
            s.split_whitespace()
                .map(|v| v.parse::<f32>().unwrap())
                .collect::<Vec<_>>()
        };
        let src = parse(fields.next().unwrap());
        let expected = parse(fields.next().unwrap());
        assert_eq!(src.len(), w * h);
        let program = Program::compile(expr).unwrap();
        let halo = program.halo();
        assert_eq!(expected.len(), (w - 2 * halo) * (h - 2 * halo));
        let mut out = vec![f32::INFINITY; expected.len()];
        program.eval_plane(&[&src], w, h, &mut out).unwrap();
        for (px, (&got, want)) in out.iter().zip(expected).enumerate() {
            let rounded = expr.starts_with("grad")
                || expr.starts_with("focal_mean")
                || expr.starts_with("focal_std");
            let close =
                rounded && got.is_finite() && (got - want).abs() <= 2. * f32::EPSILON * want.abs();
            assert!(
                got == want || (got.is_nan() && want.is_nan()) || close,
                "case {i} {expr} sample {px}: {got} vs {want}"
            );
        }
    }
}
