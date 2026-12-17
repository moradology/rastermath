use super::*;

// Check scaling at exact binary inputs for each reduced exponent. This does
// not verify range reduction, polynomial accuracy or arbitrary significands.
#[kani::proof]
fn kani_exp_normal_pow2() {
    let k: i32 = kani::any();
    kani::assume((-150..=128).contains(&k));
    if k == 128 {
        // 2^128 would overflow. A half-scale input must still give exactly 2^127.
        assert!(scale_exp_f32(0.5, k).to_bits() == 0x7f00_0000);
        return;
    }
    let bits = scale_exp_f32(1.0, k).to_bits();
    if k == -150 {
        // Halfway to the smallest subnormal rounds to positive zero (ties to even).
        assert!(bits == 0);
    } else if k < -126 {
        // A positive subnormal is an integer multiple of 2^-149.
        assert!(bits == 1u32 << (k + 149));
    } else {
        let exponent = (bits >> 23) & 0xff;
        assert!(bits >> 31 == 0);
        assert!((1..=254).contains(&exponent));
        assert!(exponent as i32 - 127 == k);
        assert!(bits & 0x007f_ffff == 0);
    }
}

// Compare checked area with the full product of two pointer-sized dimensions.
#[kani::proof]
fn kani_plane_area() {
    let size = PlaneSize::new(kani::any(), kani::any());
    let area = size.width as u128 * size.height as u128;
    assert!(size.len() == usize::try_from(area).ok());
}

// One pointwise input, arbitrary dimensions and buffer lengths 0..=8.
// Construct the identity directly to keep from_ops validation and literal
// collection out of the buffer-length proof.
#[kani::proof]
#[kani::unwind(8)] // One op, one emitted step and one band.
fn kani_check_plane() {
    let ops = vec![Op::LoadBand(0)];
    let program = Program::Pointwise(PointwiseProgram {
        plan: fused::Plan::compile(&ops),
        ops,
        literals: Box::default(),
        bands: vec![Band::new(1).unwrap()],
        depth: 1,
    });
    let size = PlaneSize::new(kani::any(), kani::any());
    let input: usize = kani::any();
    let output: usize = kani::any();
    kani::assume(input <= 8 && output <= 8);
    let row = [0.0; 8];
    let result = check_plane(&program, &[&row[..input]], size, &row[..output]);
    match size.len() {
        None => assert!(matches!(result, Err(EvalError::DimensionOverflow))),
        Some(n) => assert!(result.ok() == (input == n && output == n).then_some(size)),
    }
}

// Check the four-lane guard at any reachable index, including the scalar
// tail. This covers index and byte bounds, not SIMD loads or stores.
#[kani::proof]
fn kani_f32x4_bounds() {
    let len: usize = kani::any();
    let i: usize = kani::any();
    kani::assume(len <= isize::MAX as usize / size_of::<f32>());
    kani::assume(i <= len && i % 4 == 0);
    if has_f32x4(i, len) {
        assert!(i + 3 < len);
        assert!((i + 4) * size_of::<f32>() <= len * size_of::<f32>());
        assert!((i + 4) % 4 == 0);
    } else {
        assert!(len - i < 4);
    }
}

// In also consumes the needle. All four variable-arity operations must fit
// in the VM stack even at the largest accepted wire arity.
#[kani::proof]
fn kani_wire_operand_bounds() {
    let n: u8 = kani::any();
    let Some(arity) = crate::wire::Arity::new(n) else {
        return;
    };
    let (op, extra) = match kani::any::<u8>() & 3 {
        0 => (Op::In(arity), 1),
        1 => (Op::Median(arity), 0),
        2 => (Op::Std(arity), 0),
        _ => (Op::Var(arity), 0),
    };
    let (reads, writes) = op_stack_effect(op);
    assert!(reads == usize::from(n) + extra && writes == 1);
    assert!((1..=MAX_VM_STACK).contains(&reads));
}
