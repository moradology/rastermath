// Keep the proofs beside the private compiler and both target-feature entry points.
use super::*;

fn check_program(ops: &[Op], peak: u8, expected: f32) {
    let bands: [&[f32]; 2] = [&[0.; 4], &[2.; 4]];
    assert_eq!(validate_ops(ops, bands.len(), 0).unwrap(), peak);
    let plan = Plan::compile(ops);
    assert!((1..=usize::from(peak)).contains(&plan.depth));
    let mut out = [f32::NAN; 4];
    plan.run(&bands, &[], None, &mut out);
    for value in out {
        assert_eq!(value, expected);
    }
}

#[kani::proof]
#[kani::unwind(6)] // Four-pixel slice with <= 4 ops; avoids 32-lane tile register-file explosion.
fn kani_fused_compile_and_run_bounds() {
    use Op::*;
    let slot = u8::from(kani::any::<bool>());
    let load = LoadBand(slot);
    let x: f32 = if slot == 0 { 0. } else { 2. };
    if kani::any::<bool>() {
        check_program(&[load, LoadBand(1), Add], 2, x + 2.);
    } else {
        check_program(&[load, LoadBand(0), LoadBand(1), Where], 3, 2. - x);
    }
}

fn sample_f32() -> f32 {
    match kani::any::<u8>() & 3 {
        0 => 0.0,
        1 => -1.5,
        2 => 2.25,
        _ => f32::NAN,
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
#[kani::proof]
#[kani::unwind(6)]
fn kani_fused_avx2_matches_scalar() {
    let a = [sample_f32(), sample_f32()];
    let b = [sample_f32(), sample_f32()];
    let mut scalar = [0.; 2];
    let mut avx = [1.; 2];

    assert!(std::is_x86_feature_detected!("avx2"));
    let map = Map {
        lhs: None,
        rhs: None,
        op: Binary::Add,
        planes: [
            Plane::Band(0),
            Plane::Band(0),
            Plane::Band(1),
            Plane::Band(1),
        ],
    };
    let rows: [&[f32]; 4] = [&a, &a, &b, &b];
    map.kernel(rows, &mut scalar, None);
    // SAFETY: The verification target supports AVX2 as checked above.
    unsafe { map.avx2(rows, &mut avx, None) };
    for i in 0..2 {
        // Arithmetic may choose different NaN payloads.
        assert!(scalar[i].to_bits() == avx[i].to_bits() || (scalar[i].is_nan() && avx[i].is_nan()));
    }
}
