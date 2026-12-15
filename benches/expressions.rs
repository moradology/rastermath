//! cargo bench --bench expressions. Each line reports median nanoseconds per pixel.
//! The tile dialect numbers bands from one and spells clamp and pow as clip and **.
//! Run tools/bench-pair.sh <revision> to time both versions in the same process.
#[cfg(not(bench_pair))]
use rastermath as baseline;
use std::{hint::black_box, time::Instant};

const CASES: &[(&str, &str)] = &[
    ("NDVI", "(b2 - b1) / (b2 + b1)"),
    ("EVI", "2.5 * (b3 - b1) / (b3 + 6.0 * b1 - 7.5 * b2 + 1.0)"),
    ("SAVI", "1.5 * (b2 - b1) / (b2 + b1 + 0.5)"),
    (
        "Conditional",
        "where((b2 - b1) / (b2 + b1) > 0.2, clip(b2 * 1.2 - b1, 0.0, 1.0), 0.0)",
    ),
    ("Transcendental", "log10(abs(b1) + 1.0) + sin(b2) * cos(b3)"),
    ("Gamma", "clip(b1 / 10000.0, 0.0, 1.0) ** 0.45"),
];

fn median(mut samples: [f64; 21]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() {
    if cfg!(bench_pair) {
        println!("case,pixels,mode,before_ns_per_pixel,after_ns_per_pixel,speedup");
    } else {
        println!("case,pixels,mode,ns_per_pixel");
    }
    for &(name, expr) in CASES {
        let old = baseline::PointwiseProgram::compile(expr).unwrap();
        let new = rastermath::PointwiseProgram::compile(expr).unwrap();
        for n in [256, 1024, 65536] {
            let mask: Vec<u8> = (0..n).map(|i| u8::from(i % 16 != 0)).collect();
            for mode in ["finite", "nan", "mask"] {
                let data: Vec<Vec<f32>> = [431, 257, 701][..new.bands().len()]
                    .iter()
                    .enumerate()
                    .map(|(b, period)| {
                        (0..n)
                            .map(|i| {
                                if mode == "nan" && b == 0 && mask[i] == 0 {
                                    f32::NAN
                                } else {
                                    ((i * (37 + 4 * b) % period + 1) * 19) as f32
                                }
                            })
                            .collect()
                    })
                    .collect();
                let bands: Vec<_> = data.iter().map(Vec::as_slice).collect();
                let mut out = vec![0.; n];
                let mut before = baseline::RowScratch::new();
                let mut after = rastermath::RowScratch::new();
                macro_rules! run {
                    ($p:ident, $scratch:ident) => {
                        if mode == "mask" {
                            $p.eval_slices_masked(
                                black_box(&bands),
                                black_box(&mask),
                                black_box(&mut out),
                            )
                            .unwrap();
                        } else {
                            $p.eval_slices(black_box(&bands), &mut $scratch, black_box(&mut out))
                                .unwrap();
                        }
                    };
                }
                let iterations = 1_048_576 / n;
                let mut samples = [[0.; 21]; 2];
                for round in 0..24 {
                    for j in 0..if cfg!(bench_pair) { 2 } else { 1 } {
                        let k = if cfg!(bench_pair) { (round + j) % 2 } else { 1 };
                        let start = Instant::now();
                        if k == 0 {
                            for _ in 0..iterations {
                                run!(old, before);
                            }
                        } else {
                            for _ in 0..iterations {
                                run!(new, after);
                            }
                        }
                        let elapsed = start.elapsed();
                        if round == 0 {
                            for (i, &actual) in out.iter().enumerate() {
                                let mut slots = [0.; 3];
                                for (slot, band) in slots.iter_mut().zip(&bands) {
                                    *slot = band[i];
                                }
                                let expected = if mode == "mask" && mask[i] == 0 {
                                    f32::NAN
                                } else {
                                    old.eval(&slots[..bands.len()])
                                };
                                assert!(
                                    actual.to_bits() == expected.to_bits()
                                        || actual.is_nan() && expected.is_nan(),
                                    "{name} {mode} pixel {i}: {actual} vs {expected}"
                                );
                            }
                        }
                        if round >= 3 {
                            samples[k][round - 3] =
                                elapsed.as_secs_f64() * 1e9 / (iterations * n) as f64;
                        }
                    }
                }
                let [a, b] = samples.map(median);
                if cfg!(bench_pair) {
                    println!("{name},{n},{mode},{a:.5},{b:.5},{:.3}", a / b);
                } else {
                    println!("{name},{n},{mode},{b:.5}");
                }
            }
        }
    }
}
