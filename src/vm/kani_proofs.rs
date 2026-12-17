use super::*;

#[kani::proof]
fn kani_exp_normal_pow2() {
    let k: i32 = kani::any();
    kani::assume((-126..=127).contains(&k));
    let bits = normal_pow2(k).to_bits();
    assert!(bits == ((k + 127) as u32) << 23);
    assert!(bits >> 31 == 0);
    let exponent = (bits >> 23) & 0xff;
    assert!((1..=254).contains(&exponent));
    assert!(exponent as i32 - 127 == k);
    assert!(bits & 0x007f_ffff == 0);
}

#[kani::proof]
fn kani_plane_area() {
    let size = PlaneSize::new(kani::any(), kani::any());
    let area = size.width as u128 * size.height as u128;
    assert!(size.len() == usize::try_from(area).ok());
}

#[kani::proof]
#[kani::unwind(5)]
fn kani_check_plane() {
    let program = Program::Pointwise(
        PointwiseProgram::from_ops(vec![Op::LoadBand(0)], vec![Band::new(1).unwrap()]).unwrap(),
    );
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

// One arbitrary loop iteration, including the exit test. A Rust slice spans
// at most isize::MAX bytes, so even the final failed guard cannot wrap.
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
