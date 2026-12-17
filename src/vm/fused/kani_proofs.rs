// Keep the proofs beside the private compiler and target-feature entry point.
use super::*;

fn check_compiled_bounds(ops: &[Op], bands: usize, expected_peak: u8) {
    let Ok(peak) = validate_ops(ops, bands, 0) else {
        panic!("valid program rejected");
    };
    assert!(peak == expected_peak);
    check_plan(ops, bands, 0, peak);
}

fn check_plan(ops: &[Op], bands: usize, stages: usize, peak: u8) {
    let check_plane = |plane| match plane {
        Plane::Band(b) => assert!(usize::from(b) < bands),
        Plane::Stage(s) => assert!(usize::from(s) < stages),
    };
    let plan = Plan::compile(ops);
    assert!((1..=usize::from(peak)).contains(&plan.depth));
    for step in &plan.steps {
        let dst = usize::from(step.dst);
        assert!(dst < plan.depth);
        match step.instruction {
            Instruction::Load(Source::Input(p)) => check_plane(p),
            Instruction::Load(Source::Literal(_)) | Instruction::IntegerPower(_) => {}
            Instruction::Load(_) => panic!("unresolved source"),
            Instruction::Map(map) => {
                for p in map.planes {
                    check_plane(p);
                }
            }
            Instruction::Apply(op) => {
                let (reads, _) = op_stack_effect(op);
                assert!(reads > 0 && dst + reads <= plan.depth);
            }
        }
    }
}

// Two bands and one stage. Slots 0..4 include valid and invalid indices for both.
fn symbolic_op() -> Op {
    let slot = kani::any::<u8>() & 3;
    match kani::any::<u8>() & 3 {
        0 => Op::LoadBand(slot),
        1 => Op::LoadStage(slot),
        2 => Op::Neg,
        _ => Op::Add,
    }
}

// For three ops from this alphabet, the only complete expressions are a twice-negated
// input (peak 1) and the sum of two inputs (peak 2). Check rejection as well.
#[kani::proof]
#[kani::unwind(4)] // Three validate_ops iterations and the exit test.
fn kani_validated_stack() {
    let ops = [symbolic_op(), symbolic_op(), symbolic_op()];
    let input = |op| matches!(op, Op::LoadBand(0..=1) | Op::LoadStage(0));
    let expected = match ops {
        [a, Op::Neg, Op::Neg] if input(a) => Some(1),
        [a, b, Op::Add] if input(a) && input(b) => Some(2),
        _ => None,
    };
    assert!(validate_ops(&ops, 2, 1).ok() == expected);
}

// Compile the two accepted shapes separately from validation so that stack
// indices and the number of emitted steps are concrete for each call.
#[kani::proof]
#[kani::unwind(8)] // At most three steps and four planes per Map.
fn kani_validated_plan() {
    use Op::*;
    let a = LoadBand(u8::from(kani::any::<bool>()));
    let b = LoadBand(u8::from(kani::any::<bool>()));
    let stage = LoadStage(0);
    match kani::any::<u8>() & 7 {
        0 => check_plan(&[a, Neg, Neg], 2, 1, 1),
        1 => check_plan(&[stage, Neg, Neg], 2, 1, 1),
        2 => check_plan(&[a, b, Add], 2, 1, 2),
        3 => check_plan(&[a, stage, Add], 2, 1, 2),
        4 => check_plan(&[stage, b, Add], 2, 1, 2),
        _ => check_plan(&[stage, stage, Add], 2, 1, 2),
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
