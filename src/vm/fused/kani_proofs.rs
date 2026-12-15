// Keep the proofs beside the private compiler and both target-feature entry points.
use super::*;

fn check_program(ops: &[Op], peak: u8, expected: f32) {
    let bands: [&[f32]; 2] = [&[0.; 8], &[2.; 8]];
    assert_eq!(validate_ops(ops, bands.len(), 0).unwrap(), peak);
    let plan = Plan::compile(ops);
    assert!((1..=usize::from(peak)).contains(&plan.depth));
    let mut out = [f32::NAN; 8];
    plan.run(&bands, &[], None, &mut out);
    for value in out {
        assert_eq!(value, expected);
    }
}

#[kani::proof]
#[kani::unwind(33)] // Eight pixels use the 32-lane tail register file.
fn kani_fused_compile_and_run_bounds() {
    use Op::*;
    // Branch before compilation so each path has a fixed instruction layout.
    let slot = u8::from(kani::any::<bool>());
    let load = LoadBand(slot);
    let x: f32 = if slot == 0 { 0. } else { 2. };
    match kani::any::<u8>() {
        0 => check_program(&[load, Neg], 1, -x),
        1 => check_program(&[load, LoadBand(1), Add], 2, x + 2.),
        2 => check_program(&[load, Neg, LoadBand(1), Add], 2, 2. - x),
        3 => check_program(&[load, LoadBand(0), LoadBand(1), Where], 3, 2. - x),
        _ => check_program(&[load, LoadBand(1), PushConst(1.), Clip], 3, x.max(1.)),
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
#[kani::unwind(33)]
fn kani_fused_avx2_matches_scalar() {
    let a = [sample_f32(), sample_f32(), sample_f32(), sample_f32()];
    let b = [sample_f32(), sample_f32(), sample_f32(), sample_f32()];
    let inputs = Inputs {
        bands: &[&a, &b],
        stages: &[],
        valid: None,
        len: 4,
    };
    let mut scalar = [0.; 4];
    let mut avx = [1.; 4];

    let plan = Plan::compile(&[Op::LoadBand(0), Op::Neg]);
    plan.dispatch(inputs, &mut scalar);
    assert!(std::is_x86_feature_detected!("avx2"));
    // SAFETY: The verification target supports AVX2 as checked above.
    unsafe { plan.avx2(inputs, &mut avx) };
    for i in 0..4 {
        assert_eq!(scalar[i].to_bits(), avx[i].to_bits());
    }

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
    // SAFETY: Same AVX2 verification target as above.
    unsafe { map.avx2(rows, &mut avx, None) };
    for i in 0..4 {
        // Arithmetic may choose different NaN payloads.
        assert!(scalar[i].to_bits() == avx[i].to_bits() || (scalar[i].is_nan() && avx[i].is_nan()));
    }
}
