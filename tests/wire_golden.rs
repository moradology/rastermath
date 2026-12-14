//! Golden test for the GPU wire-opcode table.
//!
//! Wire opcodes are frozen across every 0.x release: a `(name, opcode)` pair is never changed
//! or removed, and new opcodes are only appended (with a `wire::VERSION` bump). If this test
//! fails, the change breaks every deployed GPU shader. Append to `GOLDEN` only when adding an
//! opcode, and bump `wire::VERSION` in the same change.

use rastermath::wire::{self, Arity, Op, Pow2};

const GOLDEN_VERSION: u32 = 1;

const GOLDEN: &[(&str, u32)] = &[
    ("PushConst", 0),
    ("LoadBand", 1),
    ("Add", 2),
    ("Sub", 3),
    ("Mul", 4),
    ("Div", 5),
    ("Pow", 6),
    ("Neg", 7),
    ("Log10", 8),
    ("Ln", 9),
    ("Log2", 10),
    ("Db", 11),
    ("Exp", 12),
    ("Sqrt", 13),
    ("Abs", 14),
    ("Sin", 15),
    ("Cos", 16),
    ("Tan", 17),
    ("Min", 18),
    ("Max", 19),
    ("Clip", 20),
    ("Lt", 21),
    ("Le", 22),
    ("Gt", 23),
    ("Ge", 24),
    ("Eq", 25),
    ("Ne", 26),
    ("Where", 27),
    ("Ceil", 28),
    ("Floor", 29),
    ("Round", 30),
    ("Mod", 31),
    ("ModPow2", 32),
    ("BitAnd", 33),
    ("BitOr", 34),
    ("BitNot", 35),
    ("Log1p", 36),
    ("Expm1", 37),
    ("Sign", 38),
    ("Arcsin", 39),
    ("Arccos", 40),
    ("Arctan", 41),
    ("Arctan2", 42),
    ("Sinh", 43),
    ("Cosh", 44),
    ("Tanh", 45),
    ("Trunc", 46),
    ("BitXor", 47),
    ("BitNotInt", 48),
    ("Shl", 49),
    ("Shr", 50),
    ("Bit", 51),
    ("In", 52),
];

#[test]
fn wire_table_matches_the_golden_list() {
    assert_eq!(wire::VERSION, GOLDEN_VERSION, "update GOLDEN with VERSION");
    assert_eq!(wire::OPCODES, GOLDEN);
}

#[test]
fn every_golden_opcode_is_reachable_from_its_op() {
    let pow2 = Pow2::new(4.0).unwrap();
    let two = Arity::new(2).unwrap();
    let ops = [
        Op::PushConst(0.0),
        Op::LoadBand(0),
        Op::Add,
        Op::Sub,
        Op::Mul,
        Op::Div,
        Op::Pow,
        Op::Neg,
        Op::Log10,
        Op::Ln,
        Op::Log2,
        Op::Db,
        Op::Exp,
        Op::Sqrt,
        Op::Abs,
        Op::Sin,
        Op::Cos,
        Op::Tan,
        Op::Min,
        Op::Max,
        Op::Clip,
        Op::Lt,
        Op::Le,
        Op::Gt,
        Op::Ge,
        Op::Eq,
        Op::Ne,
        Op::Where,
        Op::Ceil,
        Op::Floor,
        Op::Round,
        Op::Mod,
        Op::ModPow2(pow2),
        Op::BitAnd,
        Op::BitOr,
        Op::BitNot,
        Op::Log1p,
        Op::Expm1,
        Op::Sign,
        Op::Arcsin,
        Op::Arccos,
        Op::Arctan,
        Op::Arctan2,
        Op::Sinh,
        Op::Cosh,
        Op::Tanh,
        Op::Trunc,
        Op::BitXor,
        Op::BitNotInt,
        Op::Shl,
        Op::Shr,
        Op::Bit,
        Op::In(two),
    ];
    assert_eq!(ops.len(), GOLDEN.len());
    for (op, &(name, id)) in ops.iter().zip(GOLDEN) {
        assert!(format!("{op:?}").starts_with(name), "{op:?} vs {name}");
        assert_eq!(op.wire_opcode(), Some(id), "{name}");
        assert!(op.gpu_supported());
    }
    let three = Arity::new(3).unwrap();
    for cpu_only in [
        Op::FloorDiv,
        Op::IsFinite,
        Op::IsNan,
        Op::IsInf,
        Op::Median(three),
        Op::Std(three),
        Op::Var(three),
        Op::LoadStage(0),
    ] {
        assert_eq!(cpu_only.wire_opcode(), None, "{cpu_only:?}");
    }
}

#[test]
fn wgsl_switch_cases_name_their_wire_opcodes() {
    for line in wire::WGSL_SWITCH_CASES
        .lines()
        .filter(|l| l.trim_start().starts_with("case "))
    {
        let (num, name) = line
            .trim_start()
            .strip_prefix("case ")
            .and_then(|r| r.split_once("u: { // "))
            .unwrap_or_else(|| panic!("unexpected case line {line:?}"));
        let num: u32 = num.parse().unwrap();
        assert_eq!(GOLDEN[num as usize], (name, num), "{line}");
    }
}
