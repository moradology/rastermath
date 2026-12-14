//! Run with cargo bench --bench ndvi. Report logical traffic (two reads and one write).
use rastermath::{PointwiseProgram, RowScratch};
use std::{hint::black_box, time::Instant};

fn main() {
    let program = PointwiseProgram::compile("(b1-b2)/(b1+b2)").unwrap();
    for n in [256usize, 1024, 65536] {
        for nodata in [false, true] {
            let a: Vec<_> = (0..n)
                .map(|i| {
                    if nodata && i % 16 == 0 {
                        f32::NAN
                    } else {
                        (i % 431 + 100) as f32
                    }
                })
                .collect();
            let b: Vec<_> = (0..n).map(|i| (i % 257 + 1) as f32).collect();
            let mut out = vec![0.; n];
            let mut scratch = RowScratch::new();
            let iterations = 8_388_608 / n;
            let mut samples = [0.; 21];
            for sample in &mut samples {
                let start = Instant::now();
                for _ in 0..iterations {
                    program
                        .eval_slices(black_box(&[&a, &b]), &mut scratch, black_box(&mut out))
                        .unwrap();
                }
                *sample = start.elapsed().as_secs_f64() * 1e9 / iterations as f64;
            }
            samples.sort_by(f64::total_cmp);
            let ns = samples[10];
            println!(
                "{n} nodata={nodata} {ns:.3} ns {:.3} GiB/s",
                12. * n as f64 * 1e9 / ns / 1073741824.
            );
        }
    }
}
