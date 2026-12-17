//! Replay with `cargo test --test sobel_oracle`. Exhaustive placements, no seed or fixtures.
use rastermath::{PlaneSize, Program};

#[test]
fn sobel_preserves_small_taps_across_cancelling_rows_and_columns() {
    let programs = ["dx(b1)", "dy(b1)", "grad(b1)"].map(|expr| Program::compile(expr).unwrap());
    let mut errors = [0; 3];
    let mut first = None;
    let mut cases = 0;
    // Equal corner values cancel on one axis. Opposite corners cancel on both.
    // All inputs are exactly representable in binary32 and totals fit in i128.
    for power in [24, 52, 53, 54, 64, 90, 120] {
        for a in [0, 2, 6, 8] {
            for b in [0, 2, 6, 8] {
                if b <= a {
                    continue;
                }
                for c in 0..9 {
                    if [a, b, 4].contains(&c) {
                        continue;
                    }
                    for small in [-17, -1, 1, 17] {
                        let mut p = [0i128; 9];
                        p[a] = 1 << power;
                        p[b] = p[a];
                        p[c] = small;
                        let dot = |weights: [i128; 9]| {
                            p.iter().zip(weights).map(|(v, w)| v * w).sum::<i128>() as f64 / 8.0
                        };
                        let x = dot([-1, 0, 1, -2, 0, 2, -1, 0, 1]);
                        let y = dot([-1, -2, -1, 0, 0, 0, 1, 2, 1]);
                        let src = p.map(|v| v as f32);
                        for (i, want) in [x, y, x.hypot(y)].into_iter().enumerate() {
                            let mut out = [0.0];
                            programs[i]
                                .eval_plane(&[&src], PlaneSize::new(3, 3), &mut out)
                                .unwrap();
                            if out[0] != want as f32 {
                                errors[i] += 1;
                                first.get_or_insert((i, src, out[0], want));
                            }
                        }
                        cases += 1;
                    }
                }
            }
        }
    }
    assert_eq!(errors, [0; 3], "{cases} windows, first failure {first:?}");
}

#[test]
fn magnitude_across_binary32_range() {
    let p = Program::compile("grad(b1)").unwrap();
    // With only E and S populated the exact derivatives are E/4 and S/4.
    let values = [
        0.0,
        f32::from_bits(1),
        f32::from_bits(4),
        f32::MIN_POSITIVE,
        1e-30,
        -3.0,
        4.0,
        1e30,
        f32::MAX,
        f32::MIN,
    ];
    for e in values {
        for s in values {
            let mut patch = [0.0; 9];
            patch[5] = e;
            patch[7] = s;
            let mut out = [0.0];
            p.eval_plane(&[&patch], PlaneSize::new(3, 3), &mut out)
                .unwrap();
            let want = (f64::from(e).hypot(f64::from(s)) / 4.0) as f32;
            assert_eq!(out[0].to_bits(), want.to_bits(), "E={e}, S={s}");
        }
    }
}
