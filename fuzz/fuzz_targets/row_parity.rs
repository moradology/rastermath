//! Scalar evaluator vs `eval_row` / `eval_row_with_scratch` parity across row widths 1–9
//! (plus 16 and 64) over arbitrary `f32` bit patterns (NaN payloads, ±0, subnormals).
//!
//! The decoding and invariants live in `tests/support/row_parity.rs` so the same check
//! replays this target's corpus in `tests/row_parity.rs`, including on `wasm32-wasip1`
//! with `simd128` under `wasmtime`.
#![no_main]

use std::sync::OnceLock;

use libfuzzer_sys::fuzz_target;

#[path = "../../tests/support/row_parity.rs"]
mod row_parity;

fuzz_target!(|data: &[u8]| {
    static EXPRS: OnceLock<Vec<String>> = OnceLock::new();
    let exprs = EXPRS.get_or_init(row_parity::exprs);
    row_parity::check(data, exprs);
});
