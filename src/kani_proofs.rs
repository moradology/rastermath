use crate::Band;
use crate::wire::{Arity, Pow2};

#[kani::proof]
fn kani_wire_arity_and_pow2() {
    let n: u8 = kani::any();
    assert_eq!(
        Arity::new(n).map(Arity::get),
        (1..=16).contains(&n).then_some(n)
    );

    let bits: u32 = kani::any();
    let exponent = (bits >> 23) & 0xff;
    let valid = bits >> 31 == 0
        && (1..=254).contains(&exponent)
        && bits & 0x007f_ffff == 0
        && (0x3580_0000..=0x7149_f2ca).contains(&bits);
    let divisor = Pow2::new(f32::from_bits(bits));
    assert_eq!(divisor.map(|p| p.get().to_bits()), valid.then_some(bits));
}

#[kani::proof]
#[kani::unwind(9)]
fn kani_band_view_u16_slice() {
    let len: usize = kani::any();
    kani::assume(len <= 8);
    let raw: [u16; 8] = kani::any();
    let mut bands = [Band::new(1).unwrap(); 8];
    for i in 0..len {
        kani::assume(raw[i] != 0);
        bands[i] = Band::new(raw[i]).unwrap();
    }

    let view = Band::as_u16_slice(&bands[..len]);
    assert_eq!(view.len(), len);
    assert_eq!(view.as_ptr(), bands.as_ptr().cast::<u16>());
    assert!(view.as_ptr().is_aligned());
    for i in 0..len {
        assert_eq!(view[i], raw[i]);
        assert_eq!(Band::new(view[i]), Some(bands[i]));
    }
}

// The wire IR exposes a dense opcode table, not a serialized byte parser.
#[kani::proof]
fn kani_wire_opcode_lookup() {
    use crate::wire::OPCODES;
    let code: u32 = kani::any();
    match OPCODES.get(code as usize) {
        Some((_, id)) => assert!(*id == code),
        None => assert!(code as usize >= OPCODES.len()),
    }
}
