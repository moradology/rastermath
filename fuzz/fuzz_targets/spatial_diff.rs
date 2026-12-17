//! Direct scalar reductions over caller-supplied halos vs both spatial entry points.
#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use rastermath::{Gradient, PlaneScratch, Radius, SpatialOp, WindowStat};

#[derive(Debug, Arbitrary)]
struct Case<'a> {
    operator: u8,
    radius: u8,
    width: u8,
    height: u8,
    pattern: u8,
    pixels: &'a [u8],
}

impl Case<'_> {
    fn op(&self) -> SpatialOp {
        let stat = match self.operator % 7 {
            0 => WindowStat::Min,
            1 => WindowStat::Max,
            2 => WindowStat::Mean,
            3 => WindowStat::Std,
            4 => return SpatialOp::Gradient(Gradient::Dx),
            5 => return SpatialOp::Gradient(Gradient::Dy),
            _ => return SpatialOp::Gradient(Gradient::Magnitude),
        };
        // Bias toward small kernels while retaining the full supported range.
        let r = if self.radius < 128 {
            self.radius % 3
        } else {
            self.radius % Radius::MAX
        };
        SpatialOp::Window {
            stat,
            radius: Radius::new(r + 1).unwrap(),
        }
    }

    fn pixel(&self, i: usize) -> f32 {
        let b = if self.pixels.is_empty() {
            i as u8
        } else {
            self.pixels[i % self.pixels.len()]
        };
        let v = (b as i8) as f32;
        // A common binary scale per plane keeps even cancelling sums exact in
        // f64 (at most 65² terms), including when every sample is subnormal.
        match self.pattern % 8 {
            0 => v,
            1 => f32::NAN,
            2 => self.pixels.first().copied().unwrap_or(1) as f32,
            3 if b % 4 == 0 => f32::NAN,
            4 => match b % 8 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => -0.0,
                _ => v,
            },
            5 => v * f32::from_bits(1),
            6 => 1.0 + v * f32::EPSILON,
            7 => v * f32::from_bits(247 << 23), // 2^120
            _ => v,
        }
    }
}

fn window(stat: WindowStat, samples: impl Iterator<Item = f32> + Clone) -> f32 {
    let finite = samples.clone().filter(|v| v.is_finite()).map(f64::from);
    match stat {
        WindowStat::Min => samples.fold(f32::NAN, f32::min),
        WindowStat::Max => samples.fold(f32::NAN, f32::max),
        WindowStat::Mean | WindowStat::Std => {
            let n = finite.clone().count() as f64;
            if n == 0.0 {
                return f32::NAN;
            }
            let mean = finite.clone().sum::<f64>() / n;
            if stat == WindowStat::Mean {
                return mean as f32;
            }
            let ss = finite.map(|v| (v - mean).powi(2)).sum::<f64>();
            (ss / n).sqrt() as f32
        }
        _ => unreachable!(),
    }
}

fn sobel(g: Gradient, src: &[f32], stride: usize) -> f32 {
    if src[stride + 1].is_nan() {
        return f32::NAN;
    }
    let dot = |weights: [i8; 9]| {
        let mut sum = 0.0;
        for (i, w) in weights.into_iter().enumerate() {
            if w != 0 {
                sum += f64::from(w) * f64::from(src[i / 3 * stride + i % 3]);
            }
        }
        sum / 8.0
    };
    let dx = dot([-1, 0, 1, -2, 0, 2, -1, 0, 1]);
    let dy = dot([-1, -2, -1, 0, 0, 0, 1, 2, 1]);
    match g {
        Gradient::Dx => dx as f32,
        Gradient::Dy => dy as f32,
        Gradient::Magnitude if dx.is_nan() || dy.is_nan() => f32::NAN,
        Gradient::Magnitude => dx.hypot(dy) as f32,
        _ => unreachable!(),
    }
}

fn check(case: &Case<'_>, w: usize, h: usize, offset: usize, scratch: &mut PlaneScratch) {
    let op = case.op();
    let k = 2 * op.halo() + 1;
    let stride = w + k - 1;
    let rows = h + k - 1;
    let src: Vec<_> = (0..stride * rows).map(|i| case.pixel(i + offset)).collect();
    let mut out = vec![0.0; w * h];
    let mut reused = vec![1.0; w * h];
    op.eval(&src, stride, rows, &mut out).unwrap();
    op.eval_with_scratch(&src, stride, rows, scratch, &mut reused)
        .unwrap();

    for (i, &got) in out.iter().enumerate() {
        assert_eq!(
            got.to_bits(),
            reused[i].to_bits(),
            "{op:?} {w}x{h} index {i}"
        );
        let start = i / w * stride + i % w;
        let patch = &src[start..];
        let expected = match op {
            SpatialOp::Window { stat, .. } => window(
                stat,
                (0..k).flat_map(|y| patch[y * stride..y * stride + k].iter().copied()),
            ),
            SpatialOp::Gradient(g) => sobel(g, patch, stride),
            _ => unreachable!(),
        };
        // Numeric equality treats tied signed zeros alike. Allow one rounding
        // step for reductions, never a change of NaN mask, infinity or sign.
        let exact = matches!(
            op,
            SpatialOp::Window {
                stat: WindowStat::Min | WindowStat::Max,
                ..
            }
        );
        assert!(
            got == expected
                || (got.is_nan() && expected.is_nan())
                || (!exact
                    && got.is_finite()
                    && expected.is_finite()
                    && got.to_bits().abs_diff(expected.to_bits()) <= 1),
            "{op:?} {w}x{h} index {i}: got {got}, expected {expected}"
        );
    }
}

fuzz_target!(|case: Case<'_>| {
    let w = 1 + usize::from(case.width % 33);
    let h = 1 + usize::from(case.height % 13);
    let other = if (w, h) == (1, 1) { (9, 4) } else { (1, 1) };
    let mut scratch = PlaneScratch::new();
    check(&case, w, h, 0, &mut scratch);
    check(&case, other.0, other.1, 1, &mut scratch);
    check(&case, w, h, 2, &mut scratch);
});
