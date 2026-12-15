//! Scalar-vs-row parity over edge-case `f32` bit patterns, plus replay of the `row_parity`
//! fuzz inputs: the committed seeds (`fuzz/seeds/row_parity`, including past findings) and
//! any local `fuzz/corpus/row_parity` / `fuzz/artifacts/row_parity`.
//!
//! On `wasm32-wasip1`, run under `wasmtime --dir <repo>` so the corpus is readable; CI runs
//! this with and without `-C target-feature=+simd128`.

#[path = "support/row_parity.rs"]
mod row_parity;

const EDGE_BITS: &[u32] = &[
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x0000_0001, // smallest +subnormal
    0x8000_0001, // smallest -subnormal
    0x007f_ffff, // largest subnormal
    0x0080_0000, // MIN_POSITIVE
    0x3f80_0000, // 1
    0xbf80_0000, // -1
    0x3f00_0000, // 0.5
    0x4000_0000, // 2
    0x4120_0000, // 10
    0x42c8_0000, // 100
    0x7f7f_ffff, // MAX
    0xff7f_ffff, // MIN
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // quiet NaN
    0xffc0_0000, // negative quiet NaN
    0x7fc0_0001, // NaN with payload
    0x7f80_0001, // signalling NaN
    0x4b80_0000, // 2^24
    0x4f80_0000, // 2^32
];

#[test]
fn row_parity_on_edge_bit_patterns() {
    let exprs = row_parity::exprs();
    let edge: Vec<u8> = EDGE_BITS.iter().flat_map(|b| b.to_le_bytes()).collect();
    for sel in 0..exprs.len() {
        for w in 0..row_parity::WIDTHS.len() {
            // Several rotations so each band sees each edge value at each lane.
            for rot in [0usize, 1, 5, 11] {
                let mut data = vec![sel as u8, w as u8];
                data.extend_from_slice(&edge[rot * 4..]);
                data.extend_from_slice(&edge[..rot * 4]);
                // Selector bytes wrap at 256; index exprs beyond that via the modulo.
                if sel < 256 {
                    row_parity::check(&data, &exprs);
                }
            }
        }
    }
}

#[test]
fn parity_across_wide_tiles_and_partial_vectors() {
    let values = EDGE_BITS
        .iter()
        .copied()
        .map(f32::from_bits)
        .collect::<Vec<_>>();
    for expr in row_parity::exprs() {
        let p = rastermath::PointwiseProgram::compile(&expr).unwrap();
        row_parity::run::<293>(&p, &expr, &values);
    }
}

#[test]
fn row_parity_replays_fuzz_corpus() {
    let exprs = row_parity::exprs();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz");
    let seed_dir = root.join("seeds/row_parity");
    if !seed_dir.exists() {
        let required = std::env::var_os("RASTERMATH_REQUIRE_FUZZ_SEEDS").is_some();
        assert!(
            !required,
            "committed seed dir {} is missing (RASTERMATH_REQUIRE_FUZZ_SEEDS is set)",
            seed_dir.display()
        );
        eprintln!(
            "skipping fuzz seed replay: {} not present (packaged crate)",
            seed_dir.display()
        );
        return;
    }
    let mut seeds = 0usize;
    for dir in [
        "seeds/row_parity",
        "corpus/row_parity",
        "artifacts/row_parity",
    ] {
        // Committed seeds are required; the local corpus and artifacts are optional.
        let required = dir.starts_with("seeds/");
        let entries = match std::fs::read_dir(root.join(dir)) {
            Ok(entries) => entries,
            Err(e) if required => panic!("cannot read committed seed dir {dir}: {e}"),
            Err(_) => continue,
        };
        for entry in entries {
            let path = entry.unwrap_or_else(|e| panic!("{dir}: {e}")).path();
            match std::fs::read(&path) {
                Ok(data) => {
                    row_parity::check(&data, &exprs);
                    seeds += usize::from(required);
                }
                Err(e) if required => panic!("cannot read seed {}: {e}", path.display()),
                Err(_) => {}
            }
        }
    }
    assert!(seeds > 0, "no committed row_parity seeds were replayed");
    let replayed = seeds;
    eprintln!("replayed {replayed} row_parity corpus inputs");
}

#[test]
fn exact_expressions_never_get_approximation_tolerance() {
    for e in [
        "b1",
        "b1 + b2 * b3",
        "sqrt(b1)",
        "where(b1 > b2, b1, b2)",
        "median(b1, b2, b3)",
    ] {
        assert!(!row_parity::uses_simd_approximation(e), "{e}");
        assert!(!row_parity::approximate(e), "{e}");
    }
    for e in [
        "sin(b1)",
        "b1 ** b2",
        "b1 ^ 2",
        "arctan(b1)",
        "db(b1)",
        "exp(b1)",
    ] {
        assert!(row_parity::uses_simd_approximation(e), "{e}");
    }
}
