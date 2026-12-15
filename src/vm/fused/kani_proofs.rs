// Keep the proofs beside the private compiler and target-feature entry point.
use super::*;

fn check_compiled_bounds(ops: &[Op], bands: usize, expected_peak: u8) {
    let Ok(peak) = validate_ops(ops, bands, 0) else {
        panic!("valid program rejected");
    };
    assert!(peak == expected_peak);
    let plan = Plan::compile(ops);
    assert!((1..=usize::from(peak)).contains(&plan.depth));
    for step in &plan.steps {
        assert!(usize::from(step.dst) < plan.depth);
    }
}

#[kani::proof]
#[kani::unwind(8)] // At most 4 ops and 4 emitted steps; does not pull in Plan::dispatch/apply.
fn kani_fused_compile_bounds() {
    use Op::*;
    let slot = u8::from(kani::any::<bool>());
    let load = LoadBand(slot);
    match kani::any::<u8>() & 3 {
        0 => check_compiled_bounds(&[load, Neg], 2, 1),
        1 => check_compiled_bounds(&[load, LoadBand(1), Add], 2, 2),
        2 => check_compiled_bounds(&[load, LoadBand(0), LoadBand(1), Where], 2, 3),
        _ => check_compiled_bounds(&[load, PushConst(0.0), PushConst(1.0), Clip], 2, 3),
    }
}

#[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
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
#[kani::unwind(10)] // 8-lane slice required by Map::kernel's `out.len() % 8 == 0` contract.
fn kani_fused_avx2_matches_scalar() {
    let a = [
        sample_f32(),
        0.0,
        -1.5,
        2.25,
        f32::NAN,
        1.0,
        -0.0,
        f32::INFINITY,
    ];
    let b = [sample_f32(), 2.25, 0.0, -1.5, 1.0, f32::NAN, -0.0, -1.0];
    let mut scalar = [0.; 8];
    let mut avx = [1.; 8];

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
    // SAFETY: Kani verifies the Rust/MIR semantics of `Map::avx2` without executing
    // AVX2 machine instructions; calling `is_x86_feature_detected!` would invoke
    // `cpuid` inline assembly, which Kani does not support.
    unsafe { map.avx2(rows, &mut avx, None) };
    for i in 0..8 {
        // Arithmetic may choose different NaN payloads.
        assert!(scalar[i].to_bits() == avx[i].to_bits() || (scalar[i].is_nan() && avx[i].is_nan()));
    }
}
