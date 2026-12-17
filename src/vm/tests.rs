use super::*;
use crate::wire::Arity;

fn band_numbers(bands: &[Band]) -> Vec<u16> {
    bands.iter().map(|b| b.number()).collect()
}

fn mk_bands(numbers: &[u16]) -> Vec<Band> {
    numbers.iter().map(|&n| Band::new(n).unwrap()).collect()
}

fn spatial(src: &str) -> SpatialProgram {
    match Program::compile(src).unwrap() {
        Program::Spatial(s) => s,
        Program::Pointwise(_) => panic!("{src} compiled point-wise"),
    }
}

fn has_where(prog: &Program) -> bool {
    prog.any_op(|op| *op == Op::Where)
}

#[test]
fn compile_options_are_hashable() {
    fn assert_hash<T: core::hash::Hash>() {}

    assert_hash::<Precision>();
    assert_hash::<OpBudget>();
    assert_hash::<CompileOptions>();
}

#[test]
fn exp_and_pow_rows_preserve_finite_exponent_extremes() {
    let mut out = [0.0; 4];
    let x = [88.5_f32, -90.0, 0.0, 1.0];
    PointwiseProgram::compile("exp(b1)")
        .unwrap()
        .eval_row(&[x], &mut RowScratch::new(), &mut out);
    assert_eq!(out, x.map(f32::exp));
    let y = [127.5_f32, -127.0, 0.0, 1.0];
    PointwiseProgram::compile("b1^b2").unwrap().eval_row(
        &[[2.0; 4], y],
        &mut RowScratch::new(),
        &mut out,
    );
    assert_eq!(out, y.map(|v| 2.0_f32.powf(v)));
}

#[test]
fn wide_scalar_preserves_all_uint32_bits() {
    let low_bit = PointwiseProgram::compile("bit(b1,0)").unwrap();
    assert_eq!(low_bit.eval_f64(&[f64::from(u32::MAX)]), 1.0);
    assert!(low_bit.eval_f64(&[f64::from(u32::MAX) + 1.0]).is_nan());
    let bitand_low = PointwiseProgram::compile("bitand(b1,1)").unwrap();
    assert_eq!(bitand_low.eval_f64(&[f64::from(u32::MAX)]), 1.0);
}

#[test]
fn integer_powers_preserve_subnormals_and_negative_zero() {
    let large = 2.0_f32.powi(65);
    let inv_square = PointwiseProgram::compile("b1^(-2)").unwrap();
    assert_eq!(inv_square.eval(&[large]), f32::from_bits(1 << 19)); // 2^-130
    let angle = PointwiseProgram::compile("atan2(b1^3,-1)").unwrap();
    assert_eq!(eval_pow_f32(-0.0, 3.0).to_bits(), (-0.0_f32).to_bits());
    assert!((angle.eval(&[-0.0]) + std::f32::consts::PI).abs() < 3e-7);
}

#[test]
fn median_midpoint_handles_large_bands_in_scalar_and_row() {
    let median = PointwiseProgram::compile("median(b1,b2)").unwrap();
    assert_eq!(median.eval(&[2e38; 2]), 2e38);
    let mut out = [0.0; 4];
    median.eval_row(&[[2e38; 4]; 2], &mut RowScratch::new(), &mut out);
    assert_eq!(out, [2e38; 4]);
}

#[test]
fn compiles_and_evaluates_titiler_expressions() {
    // Compiled programs sort `bands()` ascending by band number.
    let prog = PointwiseProgram::compile("(b4 - b3) / (b4 + b3)").unwrap();
    assert_eq!(band_numbers(prog.bands()), [3, 4]);
    let v = prog.eval(&[0.2, 0.6]);
    assert!((v - 0.5).abs() < 1e-6);

    let evi = PointwiseProgram::compile("2.5 * (b4 - b3) / (b4 + 6 * b3 - 7.5 * b1 + 1)").unwrap();
    assert_eq!(band_numbers(evi.bands()), [1, 3, 4]);
    let ev = evi.eval(&[0.05, 0.1, 0.5]);
    let expected = 2.5 * (0.5 - 0.1) / (0.5 + 0.6 - 0.375 + 1.0);
    assert!((ev - expected).abs() < 1e-5);

    let db = PointwiseProgram::compile("10 * log10(b1)").unwrap();
    assert!((db.eval(&[0.01]) - (-20.0)).abs() < 1e-4);
}

#[test]
fn tile_vm_safety_precedence_and_nan_propagation() {
    // -b1^2 must be -(b1^2) = -9, not (-3)^2 = +9; 2^-3 must be 0.125
    let p = PointwiseProgram::compile("-b1^2").unwrap();
    assert!((p.eval(&[3.0]) - (-9.0)).abs() < 1e-6);
    let p2 = PointwiseProgram::compile("2^-3").unwrap();
    assert!((p2.eval(&[]) - 0.125).abs() < 1e-6);

    // clip with inverted bounds (lo > hi) must not panic
    let pc = PointwiseProgram::compile("clip(b1, 10, 5)").unwrap();
    assert!((pc.eval(&[7.0]) - 7.0).abs() < 1e-6);
    assert!((pc.eval(&[2.0]) - 5.0).abs() < 1e-6);

    // Comparisons, where(cond, a, b), ceil/floor/round (scalar & row parity)
    let pw = PointwiseProgram::compile("where(b1 > 0.2, ceil(b1 * 10), floor(b2))").unwrap();
    assert!((pw.eval(&[0.25, 3.9]) - 3.0).abs() < 1e-6);
    assert!((pw.eval(&[0.1, 3.9]) - 3.0).abs() < 1e-6);
    assert!((pw.eval(&[0.1, 4.9]) - 4.0).abs() < 1e-6);
    let row_b1 = [0.25f32, 0.1, 0.5, f32::NAN];
    let row_b2 = [3.9f32, 4.9, 1.2, 2.0];
    let mut out = [0.0f32; 4];
    let mut scratch = RowScratch::new();
    pw.eval_row(&[row_b1, row_b2], &mut scratch, &mut out);
    assert!((out[0] - 3.0).abs() < 1e-6);
    assert!((out[1] - 4.0).abs() < 1e-6);
    assert!((out[2] - 5.0).abs() < 1e-6);
    assert!(out[3].is_nan());

    let pr = PointwiseProgram::compile("where(b1 == 2, round(b2), b1 != 3)").unwrap();
    assert!((pr.eval(&[2.0, 2.6]) - 3.0).abs() < 1e-6);
    assert!((pr.eval(&[3.0, 2.6]) - 0.0).abs() < 1e-6);
    assert!((pr.eval(&[4.0, 2.6]) - 1.0).abs() < 1e-6);

    // min/max/pow must propagate NaN instead of swallowing it
    let pm = PointwiseProgram::compile("min(b1 / (b1 - b1), 5.0)").unwrap();
    assert!(pm.eval(&[1.0]).is_nan());

    // >16 distinct bands must be rejected at compile time
    let many_bands = (1..=17)
        .map(|i| format!("b{i}"))
        .collect::<Vec<_>>()
        .join("+");
    assert!(PointwiseProgram::compile(&many_bands).is_err());

    // Deep nesting must be rejected cleanly instead of overflowing stack / VM
    let deep = format!("{}1{}", "(".repeat(100), ")".repeat(100));
    assert!(PointwiseProgram::compile(&deep).is_err());
}

#[test]
fn an_op_is_eight_bytes() {
    // The VM walks its ops for every pixel; a wider one makes all band math slower.
    assert_eq!(std::mem::size_of::<Op>(), 8);
}

#[test]
fn remainder_by_a_power_of_two_is_the_floored_remainder() {
    let fast = PointwiseProgram::compile("b1 % 256").unwrap();
    assert_eq!(
        fast.ops().last(),
        Some(&Op::ModPow2(Pow2::new(256.0).unwrap()))
    );
    let general = PointwiseProgram::compile("b1 % (b2 + 256)").unwrap();
    assert_eq!(
        PointwiseProgram::compile("b1 % 7").unwrap().ops().last(),
        Some(&Op::Mod)
    );
    let values = [
        0.0,
        300.0,
        -1.0,
        -300.7,
        255.9,
        256.0,
        -256.0,
        70_000.5,
        1e10,
        -1e10,
        16_777_215.0,
        -0.5,
    ];
    let mut row = [0.0f32; 12];
    fast.eval_row::<12>(&[values], &mut RowScratch::new(), &mut row);
    for (i, v) in values.into_iter().enumerate() {
        let want = general.eval(&[v, 0.0]);
        assert_eq!(fast.eval(&[v]), want, "{v} % 256");
        assert_eq!(row[i], want, "{v} % 256 over a row");
    }
    assert!(fast.eval(&[f32::NAN]).is_nan());
    assert!(fast.eval(&[f32::INFINITY]).is_nan());
    assert_eq!(
        PointwiseProgram::compile("b1 % 0.25").unwrap().eval(&[1.3]),
        1.3 - 1.25
    );
}

#[test]
fn eval_row_matches_scalar_eval_across_all_ops() {
    let exprs = [
        "(b1 - b2) / (b1 + b2)",
        "2.5 * (b1 - b2) / (b1 + 6 * b2 - 7.5 * b3 + 1)",
        "clip(db(b1) - min(b2, max(b3, 0.1)), -30, 10)",
        "sqrt(abs(b1 - b2)) + exp(-b3)",
        "median(b1, b2, b3, b1 + b2)",
        "std(b1, b2, b3)",
        "var(b1, b2, b3)",
        "std(b1)",
        "sin(b1) + cos(b2) + tan(b3)",
        "arcsin(clip(b1, -1, 1)) + arccos(clip(b2, -1, 1)) + arctan(b3)",
        "arctan2(b1, b2) + sinh(b1) + cosh(b2) + tanh(b3)",
        "log1p(b1) + expm1(b2) + sign(b1 - b2)",
        "(b1 * 100) % 7",
        "(b1 * 1000 - 300) % 256",
        "(b2 * 100) % 0.25 + b3 % 1",
        "trunc(b1 * 100 - 50) + trunc(-b2 * 7)",
        "where((b1 > 0.5) & (b2 < 1.0), 1, ~(b3 == 0) | 0)",
    ];
    // Verify exact 4-band median (differs from mean!) and 1-band std NaN masking
    let med4 = PointwiseProgram::compile("median(b1, b2, b3, b4)").unwrap();
    assert!((med4.eval(&[1.0, 2.0, 3.0, 100.0]) - 2.5).abs() < 1e-6);
    assert!(med4.eval(&[1.0, f32::NAN, 3.0, 4.0]).is_nan());
    let std1 = PointwiseProgram::compile("std(b1)").unwrap();
    assert_eq!(std1.eval(&[42.0]), 0.0);
    assert!(std1.eval(&[f32::NAN]).is_nan());
    // Population variance/stdev (ddof=0) matching numpy.var / numpy.std
    let var2 = PointwiseProgram::compile("var(b1, b2)").unwrap();
    let std2 = PointwiseProgram::compile("std(b1, b2)").unwrap();
    assert!((var2.eval(&[10.0, 20.0]) - 25.0).abs() < 1e-6);
    assert!((std2.eval(&[10.0, 20.0]) - 5.0).abs() < 1e-6);
    let mut r_out = [0.0f32; 4];
    var2.eval_row::<4>(&[[10.0; 4], [20.0; 4]], &mut RowScratch::new(), &mut r_out);
    assert!((r_out[0] - 25.0).abs() < 1e-6);
    std2.eval_row::<4>(&[[10.0; 4], [20.0; 4]], &mut RowScratch::new(), &mut r_out);
    assert!((r_out[0] - 5.0).abs() < 1e-6);
    let mut rows = [[0.0f32; 256]; 3];
    for i in 0..256 {
        rows[0][i] = if i % 17 == 0 {
            f32::NAN
        } else if i == 5 {
            0.0
        } else {
            (i as f32 + 1.0) * 0.01
        };
        rows[1][i] = if i % 23 == 0 {
            f32::NAN
        } else if i == 5 {
            0.0
        } else {
            (256 - i) as f32 * 0.005
        };
        rows[2][i] = (i as f32) * 0.002 + 0.01;
    }
    for expr in exprs {
        let prog = PointwiseProgram::compile(expr).unwrap();
        let nb = prog.bands().len();
        let mut out = [0.0f32; 256];
        prog.eval_row::<256>(&rows[..nb], &mut RowScratch::new(), &mut out);
        for i in 0..256 {
            let mut vals = [0.0f32; 3];
            for b in 0..nb {
                vals[b] = rows[b][i];
            }
            let expected = prog.eval(&vals[..nb]);
            if expected.is_nan() {
                assert!(
                    out[i].is_nan(),
                    "expr={expr} i={i} expected NaN, got {}",
                    out[i]
                );
            } else {
                assert!(
                    (out[i] - expected).abs() < 1e-5,
                    "expr={expr} i={i} mismatch: row={} vs scalar={}",
                    out[i],
                    expected
                );
            }
        }
    }
}

#[test]
fn wire_opcode_table_matches_every_op_variant() {
    let all_gpu_ops: [(&str, Op); 53] = [
        ("PushConst", Op::PushConst(0.0)),
        ("LoadBand", Op::LoadBand(0)),
        ("Add", Op::Add),
        ("Sub", Op::Sub),
        ("Mul", Op::Mul),
        ("Div", Op::Div),
        ("Pow", Op::Pow),
        ("Neg", Op::Neg),
        ("Log10", Op::Log10),
        ("Ln", Op::Ln),
        ("Log2", Op::Log2),
        ("Db", Op::Db),
        ("Exp", Op::Exp),
        ("Sqrt", Op::Sqrt),
        ("Abs", Op::Abs),
        ("Sin", Op::Sin),
        ("Cos", Op::Cos),
        ("Tan", Op::Tan),
        ("Min", Op::Min),
        ("Max", Op::Max),
        ("Clip", Op::Clip),
        ("Lt", Op::Lt),
        ("Le", Op::Le),
        ("Gt", Op::Gt),
        ("Ge", Op::Ge),
        ("Eq", Op::Eq),
        ("Ne", Op::Ne),
        ("Where", Op::Where),
        ("Ceil", Op::Ceil),
        ("Floor", Op::Floor),
        ("Round", Op::Round),
        ("Mod", Op::Mod),
        ("ModPow2", Op::ModPow2(Pow2::new(4.0).unwrap())),
        ("BitAnd", Op::BitAnd),
        ("BitOr", Op::BitOr),
        ("BitNot", Op::BitNot),
        ("Log1p", Op::Log1p),
        ("Expm1", Op::Expm1),
        ("Sign", Op::Sign),
        ("Arcsin", Op::Arcsin),
        ("Arccos", Op::Arccos),
        ("Arctan", Op::Arctan),
        ("Arctan2", Op::Arctan2),
        ("Sinh", Op::Sinh),
        ("Cosh", Op::Cosh),
        ("Tanh", Op::Tanh),
        ("Trunc", Op::Trunc),
        ("BitXor", Op::BitXor),
        ("BitNotInt", Op::BitNotInt),
        ("Shl", Op::Shl),
        ("Shr", Op::Shr),
        ("Bit", Op::Bit),
        ("In", Op::In(Arity::new(2).unwrap())),
    ];
    assert_eq!(all_gpu_ops.len(), crate::wire::OPCODES.len());
    for ((name, op), &(table_name, table_id)) in all_gpu_ops.iter().zip(crate::wire::OPCODES.iter())
    {
        assert_eq!(*name, table_name);
        assert_eq!(op.wire_opcode(), Some(table_id), "mismatch for {name}");
        assert!(op.gpu_supported(), "{name} should be gpu_supported");
    }
    for cpu_only in [
        Op::Median(Arity::new(3).unwrap()),
        Op::Std(Arity::new(3).unwrap()),
        Op::Var(Arity::new(3).unwrap()),
    ] {
        assert_eq!(cpu_only.wire_opcode(), None);
        assert!(!cpu_only.gpu_supported());
    }
}

#[test]
fn bitwise_shifts_qa_bit_and_in_parity_and_edge_cases() {
    // Caret stays exponentiation so existing TiTiler formulas don't silently break.
    assert_eq!(PointwiseProgram::compile("2^3").unwrap().eval(&[]), 8.0);
    // Precedence matches Python/numexpr: shifts > bitand > bitor > comparisons, '+' > '<<'.
    assert_eq!(
        PointwiseProgram::compile("1 << 2 + 1").unwrap().eval(&[]),
        8.0
    );
    assert_eq!(
        PointwiseProgram::compile("b1 & 8 == 0")
            .unwrap()
            .eval(&[21824.0]),
        1.0
    );
    assert_eq!(
        PointwiseProgram::compile("b1 & 8 == 0")
            .unwrap()
            .eval(&[21832.0]),
        0.0
    );
    assert_eq!(
        PointwiseProgram::compile("(b1 >> 8) & 3 == 1")
            .unwrap()
            .eval(&[16384.0 + 256.0]),
        1.0
    );
    assert_eq!(
        PointwiseProgram::compile("b1 >> 8 & 3 == 1")
            .unwrap()
            .eval(&[21824.0]),
        1.0
    );

    // `~` splits logically vs two's complement at compile time; `bit`/`in` behave as booleans.
    assert_eq!(PointwiseProgram::compile("~b1").unwrap().eval(&[8.0]), -9.0);
    assert_eq!(
        PointwiseProgram::compile("~b1 & 24").unwrap().eval(&[8.0]),
        16.0
    );
    assert_eq!(
        PointwiseProgram::compile("~(b1 > 0)").unwrap().eval(&[8.0]),
        0.0
    );
    assert_eq!(
        PointwiseProgram::compile("~(b1 > 0)").unwrap().eval(&[0.0]),
        1.0
    );
    assert_eq!(
        PointwiseProgram::compile("~~(b1 > 0)")
            .unwrap()
            .eval(&[8.0]),
        1.0
    );
    assert_eq!(
        PointwiseProgram::compile("bitnot(8)").unwrap().eval(&[]),
        -9.0
    );
    assert_eq!(
        PointwiseProgram::compile("~bit(b1, 3)")
            .unwrap()
            .eval(&[21824.0]),
        1.0
    );
    assert_eq!(
        PointwiseProgram::compile("~bit(b1, 3)")
            .unwrap()
            .eval(&[21832.0]),
        0.0
    );
    assert_eq!(
        PointwiseProgram::compile("~in(b1, 3, 8, 9, 10)")
            .unwrap()
            .eval(&[4.0]),
        1.0
    );
    assert_eq!(
        PointwiseProgram::compile("~in(b1, 3, 8, 9, 10)")
            .unwrap()
            .eval(&[9.0]),
        0.0
    );

    // Functional aliases (URL `&`-safe equivalents) match operators identically.
    assert_eq!(
        PointwiseProgram::compile("bitand(b1, 24) == 0")
            .unwrap()
            .eval(&[21824.0]),
        1.0
    );
    assert_eq!(
        PointwiseProgram::compile("xor(b1, b2)")
            .unwrap()
            .eval(&[0b1010 as f32, 0b1100 as f32]),
        0b0110 as f32
    );
    assert_eq!(
        PointwiseProgram::compile("bitxor(b1, b2)")
            .unwrap()
            .eval(&[0b1010 as f32, 0b1100 as f32]),
        0b0110 as f32
    );
    assert_eq!(
        PointwiseProgram::compile("bitor(b1, 4)")
            .unwrap()
            .eval(&[8.0]),
        12.0
    );
    assert_eq!(
        PointwiseProgram::compile("shl(3, 4)").unwrap().eval(&[]),
        48.0
    );
    assert_eq!(
        PointwiseProgram::compile("shr(48, 4)").unwrap().eval(&[]),
        3.0
    );

    // 16-candidate `in` pushes stack depth to 17 (handled cleanly by stack<=32 tier).
    let p_in16 =
        PointwiseProgram::compile("in(b1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)")
            .unwrap();
    assert_eq!(p_in16.eval(&[16.0]), 1.0);
    assert_eq!(p_in16.eval(&[0.0]), 0.0);
    assert!(p_in16.eval(&[f32::NAN]).is_nan());
    // 17 candidates (18 total args) rejected cleanly.
    assert!(
        PointwiseProgram::compile(
            "in(b1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)"
        )
        .is_err()
    );

    // Edge cases: NaN, +/-Inf, negative/fractional shift, out-of-range float->int.
    assert!(
        PointwiseProgram::compile("b1 & 8")
            .unwrap()
            .eval(&[f32::INFINITY])
            .is_nan()
    );
    assert!(
        PointwiseProgram::compile("b1 & 8")
            .unwrap()
            .eval(&[f32::NEG_INFINITY])
            .is_nan()
    );
    assert!(
        PointwiseProgram::compile("bit(b1, 3)")
            .unwrap()
            .eval(&[f32::NAN])
            .is_nan()
    );
    assert!(
        PointwiseProgram::compile("bit(b1, -1)")
            .unwrap()
            .eval(&[8.0])
            .is_nan()
    );
    assert!(
        PointwiseProgram::compile("bit(b1, 32)")
            .unwrap()
            .eval(&[8.0])
            .is_nan()
    );
    assert!(
        PointwiseProgram::compile("bit(b1, 1.5)")
            .unwrap()
            .eval(&[8.0])
            .is_nan()
    );
    assert!(
        PointwiseProgram::compile("b1 << -1")
            .unwrap()
            .eval(&[8.0])
            .is_nan()
    );
    assert!(
        PointwiseProgram::compile("b1 >> 1.5")
            .unwrap()
            .eval(&[8.0])
            .is_nan()
    );
    assert_eq!(
        PointwiseProgram::compile("b1 << 32").unwrap().eval(&[8.0]),
        0.0
    );
    assert_eq!(
        PointwiseProgram::compile("b1 >> 32").unwrap().eval(&[-8.0]),
        -1.0
    );
    assert_eq!(
        PointwiseProgram::compile("b1 & 4294967040")
            .unwrap()
            .eval(&[4294967040.0]),
        4294967040.0
    );
    assert!(
        PointwiseProgram::compile("b1 & 1")
            .unwrap()
            .eval(&[1e20])
            .is_nan()
    );

    // Landsat QA_PIXEL + Sentinel-2 SCL + row parity across SIMD/scratch.
    let qa_expr = "where(~bit(b2, 3) & ~bit(b2, 4), b1, 0/0)";
    let scl_expr = "where(~in(b2, 3, 8, 9, 10), (b1 - b3) / (b1 + b3), 0/0)";
    let parity_exprs = [
        qa_expr,
        scl_expr,
        "bitand(b1, 24) | xor(b2, b3)",
        "~b1",
        "bitnot(b1)",
        "(b1 << 2) + (b2 >> 1)",
        "in(b1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)",
    ];
    let mut r0 = [0.0f32; 32];
    let mut r1 = [0.0f32; 32];
    let mut r2 = [0.0f32; 32];
    for i in 0..32 {
        r0[i] = match i {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => -7.0,
            3 => 21824.0,
            4 => 21832.0,
            5 => 21840.0,
            _ => i as f32,
        };
        r1[i] = match i {
            0 => 21824.0,
            1 => 21832.0,
            2 => 21840.0,
            3 => 8.0,
            4 => 4.0,
            5 => f32::NAN,
            _ => (i % 12) as f32,
        };
        r2[i] = 0.25 + (i as f32) * 0.01;
    }
    let rows = [r0, r1, r2];
    let mut scratch = RowScratch::new();
    for expr in parity_exprs {
        let prog = PointwiseProgram::compile(expr).unwrap();
        let nb = prog.bands().len();
        let mut out = [0.0f32; 32];
        prog.eval_row(&rows[..nb], &mut scratch, &mut out);
        for i in 0..32 {
            let mut vals = [0.0f32; 3];
            for b in 0..nb {
                vals[b] = rows[b][i];
            }
            let want = prog.eval(&vals[..nb]);
            if want.is_nan() {
                assert!(out[i].is_nan(), "{expr} [{i}] want NaN, got {}", out[i]);
            } else {
                assert_eq!(out[i], want, "{expr} [{i}] row vs scalar");
            }
        }
    }
}

#[test]
fn focal_and_gradient_compile_validation_and_halo_bounds() {
    // Point-wise expressions stay at halo 0 and zero stages.
    let pw = Program::compile("(b1 - b2) / (b1 + b2)").unwrap();
    assert_eq!(pw.halo(), 0);
    assert!(matches!(pw, Program::Pointwise(_)));
    assert!(!has_where(&pw));

    // Single-stage halo and `contains_where` across stages.
    let cloud = spatial("where(focal_max(in(b2, 3, 8, 9), 4), nan, b1)");
    assert_eq!(cloud.halo(), 4);
    assert_eq!(cloud.stages.len(), 1);
    assert_eq!(cloud.stages[0].out_halo, 0);
    assert!(has_where(&Program::Spatial(cloud.clone())));
    assert_eq!(band_numbers(cloud.bands()), [1, 2]);
    assert_eq!(
        cloud.spatial_ops().collect::<Vec<_>>(),
        [SpatialOp::Window {
            stat: WindowStat::Max,
            radius: Radius::new(4).unwrap()
        }]
    );

    let inner_where = Program::compile("focal_max(where(b1 > 0, b1, 0), 2)").unwrap();
    assert_eq!(inner_where.halo(), 2);
    assert!(has_where(&inner_where));

    // Nested morphological closing/opening accumulates halo additively.
    let closing = spatial("focal_min(focal_max(b1 > 0.5, 3), 3)");
    assert_eq!(closing.halo(), 6);
    assert_eq!(closing.stages.len(), 2);
    assert_eq!(closing.stages[0].out_halo, 3);
    assert_eq!(closing.stages[1].out_halo, 0);

    // Parallel branches take max, not sum.
    let par = Program::compile("focal_max(b1, 20) + focal_min(b2, 20)").unwrap();
    assert_eq!(par.halo(), 20);

    // Combined parallel + downstream Sobel gradient (r=1).
    let grad_par = spatial("grad(focal_max(b1, 4) + focal_min(b2, 2))");
    assert_eq!(grad_par.halo(), 5);
    assert_eq!(grad_par.stages[0].out_halo, 1);
    assert_eq!(grad_par.stages[1].out_halo, 1);
    assert_eq!(grad_par.stages[2].out_halo, 0);

    // `LoadStage` has no GPU wire opcode.
    assert_eq!(Op::LoadStage(0).wire_opcode(), None);
    assert!(!Op::LoadStage(0).gpu_supported());

    // Invalid radii and halo > 32 chains must be rejected at compile time.
    for bad in [
        "focal_max(b1, 0)",
        "focal_max(b1, -1)",
        "focal_max(b1, 33)",
        "focal_min(b1, 1.5)",
        "focal_mean(b1, 1.0)",
        "focal_std(b1, b2)",
        "focal_max(b1, 1 + 1)",
        "focal_max(b1)",
        "focal_max(b1, 2, 3)",
        "dx()",
        "dx(b1, 1)",
        "focal_min(focal_max(b1, 20), 15)",
        "grad(focal_max(b1, 32))",
    ] {
        assert!(
            Program::compile(bad).is_err(),
            "expected compile error for invalid expr: {bad}"
        );
    }
}

#[test]
fn focal_ops_match_brute_force_reference_and_constant_10k_std_is_zero() {
    let out_w = 67usize; // intentionally not a multiple of 64 to exercise SIMD + tail
    let out_h = 29usize;

    let make_grid = |halo: usize| -> (usize, usize, Vec<f32>, Vec<f32>) {
        let fw = out_w + 2 * halo;
        let fh = out_h + 2 * halo;
        let mut b1 = vec![0.0f32; fw * fh];
        let mut b2 = vec![0.0f32; fw * fh];
        for y in 0..fh {
            for x in 0..fw {
                let idx = y * fw + x;
                // Mix smooth surface, sharp peak, and scattered NaN holes (plus an all-NaN 5x5 patch).
                let in_nan_patch = (10..15).contains(&y) && (12..17).contains(&x);
                if in_nan_patch || (x * 13 + y * 7) % 19 == 0 {
                    b1[idx] = f32::NAN;
                } else {
                    b1[idx] = 100.0 + (x as f32) * 1.25 - (y as f32) * 0.75 + ((x * y) % 11) as f32;
                }
                b2[idx] = if x == 20 && y == 15 { 8.0 } else { 4.0 };
            }
        }
        (fw, fh, b1, b2)
    };

    // 1. Brute-force reference comparison for focal_max, focal_min, focal_mean, focal_std (r=3).
    let r = 3usize;
    let (fw, fh, b1, _) = make_grid(r);
    let mut got = vec![0.0f32; out_w * out_h];

    let brute_window = |y: usize, x: usize, mode: &str| -> f32 {
        let mut vals = Vec::new();
        for dy in 0..=2 * r {
            for dx in 0..=2 * r {
                let v = b1[(y + dy) * fw + (x + dx)];
                if v.is_finite() {
                    vals.push(v as f64);
                }
            }
        }
        if vals.is_empty() {
            return f32::NAN;
        }
        match mode {
            "max" => vals.into_iter().fold(f64::NEG_INFINITY, f64::max) as f32,
            "min" => vals.into_iter().fold(f64::INFINITY, f64::min) as f32,
            "mean" => (vals.iter().sum::<f64>() / vals.len() as f64) as f32,
            "std" => {
                let n = vals.len() as f64;
                let mu = vals.iter().sum::<f64>() / n;
                let var = vals.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / n;
                var.sqrt() as f32
            }
            _ => unreachable!(),
        }
    };

    for (expr, mode) in [
        ("focal_max(b1, 3)", "max"),
        ("focal_min(b1, 3)", "min"),
        ("focal_mean(b1, 3)", "mean"),
        ("focal_std(b1, 3)", "std"),
    ] {
        let prog = Program::compile(expr).unwrap();
        prog.eval_plane(&[&b1], PlaneSize::new(fw, fh), &mut got)
            .unwrap();
        for y in 0..out_h {
            for x in 0..out_w {
                let g = got[y * out_w + x];
                let want = brute_window(y, x, mode);
                if want.is_nan() {
                    assert!(g.is_nan(), "{expr} ({x},{y}): expected NaN, got {g}");
                } else {
                    assert!(
                        (g - want).abs() < 1e-5,
                        "{expr} ({x},{y}): got {g} vs want {want}"
                    );
                }
            }
        }
    }

    // 2. Constant high-valued reflectance (10_000.0) focal_std must be exact 0.0 (never NaN).
    let (fw5, fh5, _, _) = make_grid(5);
    let mut const_plane = vec![10_000.0f32; fw5 * fh5];
    const_plane[12 * fw5 + 14] = f32::NAN; // even with a NaN hole
    let prog_std = Program::compile("focal_std(b1, 5)").unwrap();
    prog_std
        .eval_plane(&[&const_plane], PlaneSize::new(fw5, fh5), &mut got)
        .unwrap();
    for (i, &v) in got.iter().enumerate() {
        assert_eq!(v, 0.0, "constant 10_000.0 focal_std at {i} was {v}");
    }

    // 3. Sentinel-2 cloud-mask dilation: `where(focal_max(in(b2, 3, 8, 9), 4), nan, b1)`.
    let (fw4, fh4, b1_4, b2_4) = make_grid(4);
    let prog_cloud = Program::compile("where(focal_max(in(b2, 3, 8, 9), 4), nan, b1)").unwrap();
    // `bands()` is sorted ascending: `[b1, b2]`.
    prog_cloud
        .eval_plane(&[&b1_4, &b2_4], PlaneSize::new(fw4, fh4), &mut got)
        .unwrap();
    for y in 0..out_h {
        for x in 0..out_w {
            let fx = x + 4;
            let fy = y + 4;
            // Cloud pixel is at (20, 15) in full coords -> dilated to [16..=24] x [11..=19].
            let dilated = (16..=24).contains(&fx) && (11..=19).contains(&fy);
            let g = got[y * out_w + x];
            let expected = b1_4[fy * fw4 + fx];
            if dilated || expected.is_nan() {
                assert!(
                    g.is_nan(),
                    "cloud dilation ({x},{y}): expected NaN, got {g}"
                );
            } else {
                assert_eq!(g, expected, "cloud dilation ({x},{y})");
            }
        }
    }

    // 4. Nested morphological opening/closing `focal_min(focal_max(b1, 3), 3)` (halo = 6).
    let (fw6, fh6, mut b1_6, _) = make_grid(6);
    for v in &mut b1_6 {
        *v = if v.is_nan() { 0.0 } else { *v };
    }
    let prog_close = Program::compile("focal_min(focal_max(b1, 3), 3)").unwrap();
    prog_close
        .eval_plane(&[&b1_6], PlaneSize::new(fw6, fh6), &mut got)
        .unwrap();
    // Compare against explicit two-pass brute force.
    let mid_w = out_w + 6;
    let mid_h = out_h + 6;
    let mut mid = vec![0.0f32; mid_w * mid_h];
    for y in 0..mid_h {
        for x in 0..mid_w {
            let mut m = f32::NEG_INFINITY;
            for dy in 0..=6 {
                for dx in 0..=6 {
                    m = m.max(b1_6[(y + dy) * fw6 + (x + dx)]);
                }
            }
            mid[y * mid_w + x] = m;
        }
    }
    for y in 0..out_h {
        for x in 0..out_w {
            let mut m = f32::INFINITY;
            for dy in 0..=6 {
                for dx in 0..=6 {
                    m = m.min(mid[(y + dy) * mid_w + (x + dx)]);
                }
            }
            assert_eq!(got[y * out_w + x], m, "closing mismatch at ({x},{y})");
        }
    }

    // 5. Sobel dx / dy / grad on linear ramp + NaN hole propagation.
    let (fw1, fh1, _, _) = make_grid(1);
    let mut ramp = vec![0.0f32; fw1 * fh1];
    for y in 0..fh1 {
        for x in 0..fw1 {
            ramp[y * fw1 + x] = 3.0 * (x as f32) - 4.0 * (y as f32) + 50.0;
        }
    }
    ramp[5 * fw1 + 5] = f32::NAN;
    let p_dx = Program::compile("dx(b1)").unwrap();
    let p_dy = Program::compile("dy(b1)").unwrap();
    let p_grad = Program::compile("grad(b1)").unwrap();
    let mut g_dx = vec![0.0f32; out_w * out_h];
    let mut g_dy = vec![0.0f32; out_w * out_h];
    let mut g_gr = vec![0.0f32; out_w * out_h];
    p_dx.eval_plane(&[&ramp], PlaneSize::new(fw1, fh1), &mut g_dx)
        .unwrap();
    p_dy.eval_plane(&[&ramp], PlaneSize::new(fw1, fh1), &mut g_dy)
        .unwrap();
    p_grad
        .eval_plane(&[&ramp], PlaneSize::new(fw1, fh1), &mut g_gr)
        .unwrap();
    for y in 0..out_h {
        for x in 0..out_w {
            let fx = x + 1;
            let fy = y + 1;
            let touches_nan = (fx as isize - 5).abs() <= 1 && (fy as isize - 5).abs() <= 1;
            let idx = y * out_w + x;
            if !touches_nan {
                assert!((g_dx[idx] - 3.0).abs() < 1e-5);
                assert!((g_dy[idx] - (-4.0)).abs() < 1e-5);
                assert!((g_gr[idx] - 5.0).abs() < 1e-5);
            } else {
                assert!(g_gr[idx].is_nan(), "grad near NaN should propagate NaN");
            }
        }
    }
}

#[test]
fn round_uses_ties_to_even_scalar_and_row() {
    let prog = PointwiseProgram::compile("round(b1)").unwrap();
    let cases: [(f32, f32); 5] = [
        (-2.5, -2.0),
        (-1.5, -2.0),
        (0.5, 0.0),
        (1.5, 2.0),
        (2.5, 2.0),
    ];
    for (input, expected) in cases {
        assert_eq!(
            prog.eval(&[input]),
            expected,
            "scalar round({input}) expected {expected}"
        );
    }

    let row_in = [-2.5f32, -1.5, 0.5, 1.5, 2.5];
    let mut row_out = [0.0f32; 5];
    prog.eval_row(&[row_in], &mut RowScratch::new(), &mut row_out);
    assert_eq!(row_out, [-2.0, -2.0, 0.0, 2.0, 2.0]);
}

#[test]
fn eval_by_band_uses_1based_band_numbers_and_sorted_slots_match_contiguous_bands() {
    let prog = PointwiseProgram::compile("(b2-b1)/(b2+b1)").unwrap();
    assert_eq!(band_numbers(prog.bands()), [1, 2]);
    // Both `eval(&[b1, b2])` and `eval_by_band_number(&[b1, b2])` compute (30 - 10) / (30 + 10) == +0.5!
    let val = prog.eval_by_band_number(&[10.0, 30.0]);
    assert!((val - 0.5).abs() < 1e-6, "expected +0.5, got {val}");
    let slot_val = prog.eval(&[10.0, 30.0]);
    assert!((slot_val - 0.5).abs() < 1e-6);

    // Sparse bands: slots are sorted `[b1, b4]`, while `eval_by_band_number` indexes `[b1, b2, b3, b4]`.
    let p4 = PointwiseProgram::compile("b4 - b1").unwrap();
    assert_eq!(band_numbers(p4.bands()), [1, 4]);
    assert!((p4.eval(&[1.0, 10.0]) - 9.0).abs() < 1e-6);
    assert!(p4.eval_by_band_number(&[1.0, 2.0]).is_nan());
    assert!((p4.eval_by_band_number(&[1.0, 2.0, 3.0, 10.0]) - 9.0).abs() < 1e-6);
}

#[test]
fn fast_atan_and_atan2_match_ieee_within_half_microradian() {
    let mut max_atan_err = 0.0f64;
    for i in -50_000..=50_000 {
        let x = (i as f32) * 0.001_37;
        let got = fast_atan_f32(x) as f64;
        let want = (x as f64).atan();
        max_atan_err = max_atan_err.max((got - want).abs());
    }
    assert!(
        max_atan_err < 5e-7,
        "fast_atan_f32 max error {max_atan_err:.3e} >= 5e-7"
    );
    // Special values for atan
    assert!(fast_atan_f32(f32::NAN).is_nan());
    assert_eq!(fast_atan_f32(f32::INFINITY), f32::INFINITY.atan());
    assert_eq!(fast_atan_f32(f32::NEG_INFINITY), f32::NEG_INFINITY.atan());
    assert_eq!(fast_atan_f32(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(fast_atan_f32(-0.0).to_bits(), (-0.0f32).to_bits());

    let mut max_atan2_err = 0.0f64;
    for iy in -100..=100 {
        let y = (iy as f32) * 0.13;
        for ix in -100..=100 {
            let x = (ix as f32) * 0.17;
            let got = fast_atan2_f32(y, x) as f64;
            let want = (y as f64).atan2(x as f64);
            max_atan2_err = max_atan2_err.max((got - want).abs());
        }
    }
    assert!(
        max_atan2_err < 5e-7,
        "fast_atan2_f32 max error {max_atan2_err:.3e} >= 5e-7"
    );
    // IEEE-754 special values for atan2
    assert!(fast_atan2_f32(f32::NAN, 1.0).is_nan());
    assert!(fast_atan2_f32(1.0, f32::NAN).is_nan());
    for &y in &[0.0f32, -0.0, 1.0, -1.0, f32::INFINITY, f32::NEG_INFINITY] {
        for &x in &[0.0f32, -0.0, 1.0, -1.0, f32::INFINITY, f32::NEG_INFINITY] {
            let got = fast_atan2_f32(y, x);
            let want = y.atan2(x);
            assert!(
                (got - want).abs() < 5e-7 && got.is_sign_negative() == want.is_sign_negative(),
                "atan2({y}, {x}): got={got} want={want}"
            );
        }
    }
}

#[test]
fn stage_scratch_is_bounded_after_oversized_focal_eval() {
    let prog = Program::compile("focal_mean(b1, 3)").unwrap();
    let halo = prog.halo();
    // 1200 x 1200 interior -> a single f32 stage plane is ~5.76 MiB (> 4 MiB budget).
    let out_w = 1200usize;
    let out_h = 1200usize;
    let full_w = out_w + 2 * halo;
    let full_h = out_h + 2 * halo;
    let band = vec![1.0f32; full_w * full_h];
    let mut out = vec![0.0f32; out_w * out_h];
    prog.eval_plane(&[band.as_slice()], PlaneSize::new(full_w, full_h), &mut out)
        .unwrap();
    assert_eq!(out[out_w + 1], 1.0);
    let retained = STAGE_SCRATCH.with(|cell| cell.borrow().retained_bytes());
    assert!(
        retained <= MAX_STAGE_SCRATCH_BYTES,
        "STAGE_SCRATCH retained {retained} bytes, exceeding cap {MAX_STAGE_SCRATCH_BYTES}"
    );
}

#[test]
fn functional_bit_ops_propagate_returns_bool_for_unary_not() {
    use crate::numexpr::NumexprProgram as PointProgram;

    // Boolean operands: `~` must lower to logical NOT (`Op::BitNot`) and match `numexpr`.
    let logical_cases: &[(&str, [f32; 2], f32)] = &[
        ("~bitand(b1 > 0, b2 > 0)", [1.0, 1.0], 0.0),
        ("~bitand(b1 > 0, b2 > 0)", [1.0, 0.0], 1.0),
        ("~bitand(b1 > 0, b2 > 0)", [0.0, 0.0], 1.0),
        ("~bitor(b1 > 0, b2 > 0)", [1.0, 0.0], 0.0),
        ("~bitor(b1 > 0, b2 > 0)", [0.0, 0.0], 1.0),
        ("~xor(b1 > 0, b2 > 0)", [1.0, 1.0], 1.0),
        ("~xor(b1 > 0, b2 > 0)", [1.0, 0.0], 0.0),
        ("~xor(b1 > 0, b2 > 0)", [0.0, 0.0], 1.0),
        ("~bitxor(b1 > 0, b2 > 0)", [1.0, 0.0], 0.0),
        ("~bitxor(b1 > 0, b2 > 0)", [1.0, 1.0], 1.0),
    ];

    for &(expr, bands, expected) in logical_cases {
        let vm = PointwiseProgram::compile(expr).unwrap();
        assert_eq!(
            vm.ops().last(),
            Some(&Op::BitNot),
            "expected Op::BitNot for boolean `{expr}`, got {:?}",
            vm.ops
        );
        let vm_val = vm.eval(&bands);
        assert_eq!(
            vm_val, expected,
            "tile_vm mismatch for `{expr}` on {bands:?}"
        );

        let pt = PointProgram::compile(expr, 2).unwrap();
        let pt_val = pt
            .outputs()
            .next()
            .unwrap()
            .eval(&[f64::from(bands[0]), f64::from(bands[1])]);
        assert_eq!(
            f64::from(vm_val),
            pt_val,
            "numexpr parity mismatch for `{expr}` on {bands:?}"
        );
    }

    // Operator vs function-call equivalence.
    for bands in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
        assert_eq!(
            PointwiseProgram::compile("~bitand(b1 > 0, b2 > 0)")
                .unwrap()
                .eval(&bands),
            PointwiseProgram::compile("~((b1 > 0) & (b2 > 0))")
                .unwrap()
                .eval(&bands)
        );
        assert_eq!(
            PointwiseProgram::compile("~bitor(b1 > 0, b2 > 0)")
                .unwrap()
                .eval(&bands),
            PointwiseProgram::compile("~((b1 > 0) | (b2 > 0))")
                .unwrap()
                .eval(&bands)
        );
    }

    // Non-boolean (and mixed) operands: `~` must lower to bitwise integer NOT (`Op::BitNotInt`)
    // and match `numexpr`.
    let bitwise_cases: &[(&str, [f32; 2], f32)] = &[
        ("~bitand(b1, b2)", [6.0, 3.0], -3.0),     // ~(6 & 3) = ~2 = -3
        ("~bitor(b1, b2)", [6.0, 3.0], -8.0),      // ~(6 | 3) = ~7 = -8
        ("~xor(b1, b2)", [6.0, 3.0], -6.0),        // ~(6 ^ 3) = ~5 = -6
        ("~bitxor(b1, b2)", [6.0, 3.0], -6.0),     // ~(6 ^ 3) = ~5 = -6
        ("~bitand(b1 > 0, b2)", [1.0, 3.0], -2.0), // ~(1 & 3) = ~1 = -2
    ];

    for &(expr, bands, expected) in bitwise_cases {
        let vm = PointwiseProgram::compile(expr).unwrap();
        assert_eq!(
            vm.ops().last(),
            Some(&Op::BitNotInt),
            "expected Op::BitNotInt for non-boolean `{expr}`, got {:?}",
            vm.ops
        );
        let vm_val = vm.eval(&bands);
        assert_eq!(
            vm_val, expected,
            "tile_vm mismatch for `{expr}` on {bands:?}"
        );

        let pt = PointProgram::compile(expr, 2).unwrap();
        let pt_val = pt
            .outputs()
            .next()
            .unwrap()
            .eval(&[f64::from(bands[0]), f64::from(bands[1])]);
        assert_eq!(
            f64::from(vm_val),
            pt_val,
            "numexpr parity mismatch for `{expr}` on {bands:?}"
        );
    }
}

#[test]
fn tiny_pow2_mod_does_not_bypass_div_epsilon_guard() {
    // 2^-40 = 9.094947e-13 is a positive normal power of two, but < DIV_EPSILON (1e-12).
    // Lowering must NOT emit Op::ModPow2 (which skips the `< 1e-12` guard).
    let prog = PointwiseProgram::compile("b1 % 9.094947e-13").unwrap();
    assert_eq!(
        prog.ops().last(),
        Some(&Op::Mod),
        "tiny pow2 divisor < 1e-12 must lower to Op::Mod, got {:?}",
        prog.ops
    );
    assert!(prog.eval(&[1.5]).is_nan());
    let mut out = [0.0f32; 4];
    let b1 = [0.0f32, 1.5, -3.25, 42.0];
    prog.eval_row(&[b1], &mut RowScratch::new(), &mut out);
    assert!(
        out.iter().all(|v| v.is_nan()),
        "expected all NaN, got {out:?}"
    );

    // Constant `% c` must agree bit-for-bit with dynamic `b1 % b2` on both scalar and row
    // paths, including fractional powers of two (`0.25` via `ModPow2`, `2^-39` via `Mod`),
    // exact multiples (`-4 % 4` must agree on `+0.0` sign bit), and extreme floats up to `±3e32`.
    let dyn_prog = PointwiseProgram::compile("b1 % b2").unwrap();
    let samples = [
        0.0f32,
        -0.0,
        4.0,
        -4.0,
        -256.0,
        1.5,
        -1.5,
        1e30,
        -1e30,
        3e32,
        -3e32,
        f32::NAN,
        f32::INFINITY,
    ];
    for (expr, c, expect_pow2) in [
        ("b1 % 4", 4.0f32, true),
        ("b1 % 256", 256.0f32, true),
        ("b1 % 0.25", 0.25f32, true),
        ("b1 % 1.8189894e-12", 1.8189894e-12f32, false),
        ("b1 % 9.094947e-13", 9.094947e-13f32, false),
    ] {
        let cp = PointwiseProgram::compile(expr).unwrap();
        assert_eq!(
            matches!(cp.ops().last(), Some(Op::ModPow2(_))),
            expect_pow2,
            "{expr}: ops={:?}",
            cp.ops
        );
        let mut row_const = [0.0f32; 13];
        let mut row_dyn = [0.0f32; 13];
        let c_row = [c; 13];
        cp.eval_row::<13>(&[samples], &mut RowScratch::new(), &mut row_const);
        dyn_prog.eval_row::<13>(&[samples, c_row], &mut RowScratch::new(), &mut row_dyn);
        for (i, &a) in samples.iter().enumerate() {
            let sc = cp.eval(&[a]);
            let sd = dyn_prog.eval(&[a, c]);
            assert_eq!(
                sc.is_nan(),
                sd.is_nan(),
                "{expr} on {a}: const={sc} dyn={sd}"
            );
            assert_eq!(
                row_const[i].is_nan(),
                row_dyn[i].is_nan(),
                "{expr} row on {a}: const={} dyn={}",
                row_const[i],
                row_dyn[i]
            );
            if !sc.is_nan() {
                assert_eq!(
                    sc.to_bits(),
                    sd.to_bits(),
                    "{expr} scalar bits on {a}: const={sc} (0x{:08x}) vs dyn={sd} (0x{:08x})",
                    sc.to_bits(),
                    sd.to_bits()
                );
                assert_eq!(
                    row_const[i].to_bits(),
                    row_dyn[i].to_bits(),
                    "{expr} row bits on {a}: const={} vs dyn={}",
                    row_const[i],
                    row_dyn[i]
                );
            }
        }
    }
}

#[test]
fn backend_contract_and_modpow2_overflow_parity() {
    // Explicit capability table invariants across CPU-f32, CPU-f64, and GPU-WGSL.
    const {
        assert!(Backend::CpuF32.spatial_ops());
        assert!(!Backend::CpuF64.spatial_ops());
        assert!(!Backend::GpuWgsl.spatial_ops());
    }
    for (backend, max_bands, max_ops) in [
        (
            Backend::CpuF32,
            MAX_EXPR_BANDS,
            OpBudget::Default(CompileOptions::DEFAULT_MAX_OPS),
        ),
        (Backend::GpuWgsl, GPU_MAX_BANDS, OpBudget::Hard(GPU_MAX_OPS)),
    ] {
        assert_eq!(backend.dialect(), ExprDialect::TileF32);
        assert_eq!(backend.precision(), Precision::F32);
        assert_eq!(
            backend.arithmetic(),
            Arithmetic::Tile {
                div_epsilon: DIV_EPSILON
            }
        );
        assert_eq!(backend.bitwise_width(), 32);
        assert_eq!(backend.max_bands(), Some(max_bands));
        assert_eq!(backend.max_ops(), max_ops);
        assert!(backend.caret_pow());
        assert!(backend.nan_literal());
    }

    let cpu64 = Backend::CpuF64;
    assert_eq!(cpu64.dialect(), ExprDialect::PointF64);
    assert_eq!(cpu64.precision(), Precision::F64);
    assert_eq!(cpu64.arithmetic(), Arithmetic::IeeeNanToNum);
    assert_eq!(cpu64.bitwise_width(), 64);
    assert_eq!(cpu64.max_bands(), None);
    assert_eq!(cpu64.max_ops(), OpBudget::NoBytecode);
    assert!(!cpu64.caret_pow());
    assert!(!cpu64.nan_literal());

    // `gpu_supports_call` matches `Op::gpu_supported()` without a duplicate allowlist.
    let three = Arity::new(3).unwrap();
    assert!(gpu_supports_call(ResolvedCall::In(three)));
    assert!(gpu_supports_call(ResolvedCall::Sqrt));
    assert!(gpu_supports_call(ResolvedCall::Where));
    assert!(!gpu_supports_call(ResolvedCall::IsFinite));
    assert!(!gpu_supports_call(ResolvedCall::IsNan));
    assert!(!gpu_supports_call(ResolvedCall::IsInf));
    assert!(!gpu_supports_call(ResolvedCall::Median(three)));
    assert!(!gpu_supports_call(ResolvedCall::Dx));
    assert!(!gpu_supports_call(ResolvedCall::FocalMean));
    assert!(!gpu_supports_call(ResolvedCall::Fmod));

    // ModPow2 overflow parity: `±f32::MAX % 0.5` must return `+0.0` (matching dynamic `Mod`),
    // while non-finite inputs return `NaN` in both scalar and row VM.
    let fast = PointwiseProgram::compile("b1 % 0.5").unwrap();
    assert_eq!(
        fast.ops().last(),
        Some(&Op::ModPow2(Pow2::new(0.5).unwrap()))
    );
    let dyn_mod = PointwiseProgram::compile("b1 % b2").unwrap();
    let row_in = [
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.0,
        0.0,
        0.0,
    ];
    let row_c = [0.5f32; 8];
    let mut fast_row = [0.0f32; 8];
    let mut dyn_row = [0.0f32; 8];
    fast.eval_row::<8>(&[row_in], &mut RowScratch::new(), &mut fast_row);
    dyn_mod.eval_row::<8>(&[row_in, row_c], &mut RowScratch::new(), &mut dyn_row);
    for i in 0..2 {
        let fs = fast.eval(&[row_in[i]]);
        let ds = dyn_mod.eval(&[row_in[i], 0.5]);
        assert_eq!(
            fs.to_bits(),
            0.0f32.to_bits(),
            "scalar ModPow2({})",
            row_in[i]
        );
        assert_eq!(
            fast_row[i].to_bits(),
            0.0f32.to_bits(),
            "row ModPow2({})",
            row_in[i]
        );
        assert_eq!(ds.to_bits(), 0.0f32.to_bits(), "scalar Mod({})", row_in[i]);
        assert_eq!(
            dyn_row[i].to_bits(),
            0.0f32.to_bits(),
            "row Mod({})",
            row_in[i]
        );
    }
    for i in 2..5 {
        assert!(fast.eval(&[row_in[i]]).is_nan());
        assert!(fast_row[i].is_nan());
        assert!(dyn_mod.eval(&[row_in[i], 0.5]).is_nan());
        assert!(dyn_row[i].is_nan());
    }

    // ModPow2 underflow parity: tiny negative dividend with huge power-of-two divisor
    // (`-2^-100 % 2^90`) where `a / c` underflows to `-0.0` must return `a + c == 2^90`.
    let c_big = 2.0f32.powi(90);
    let a_tiny_neg = -(2.0f32.powi(-100));
    let fast_big = PointwiseProgram::compile(&format!("b1 % {c_big:e}")).unwrap();
    assert_eq!(
        fast_big.ops().last(),
        Some(&Op::ModPow2(Pow2::new(c_big).unwrap()))
    );
    let want_big = dyn_mod.eval(&[a_tiny_neg, c_big]);
    assert_eq!(fast_big.eval(&[a_tiny_neg]).to_bits(), want_big.to_bits());
    let mut big_row = [0.0f32; 4];
    fast_big.eval_row::<4>(&[[a_tiny_neg; 4]], &mut RowScratch::new(), &mut big_row);
    assert_eq!(big_row[0].to_bits(), want_big.to_bits());

    // Row VM division fast paths (band/band, computed numerator, literal denominator)
    // must all enforce the strict `< DIV_EPSILON` guard.
    let eps_below = f32::from_bits(DIV_EPSILON.to_bits() - 1);
    let p_bb = PointwiseProgram::compile("b1 / b2").unwrap();
    let p_comp = PointwiseProgram::compile("(b1 + 1) / b2").unwrap();
    let p_lit_nan = PointwiseProgram::compile(&format!("b1 / {eps_below:e}")).unwrap();
    let p_lit_ok = PointwiseProgram::compile("b1 / 1e-12").unwrap();
    let b1 = [1.0f32; 4];
    let b2 = [eps_below, -eps_below, DIV_EPSILON, -DIV_EPSILON];
    for prog in [&p_bb, &p_comp] {
        let mut out = [0.0f32; 4];
        prog.eval_row::<4>(&[b1, b2], &mut RowScratch::new(), &mut out);
        assert!(out[0].is_nan() && out[1].is_nan());
        assert!(out[2].is_finite() && out[3].is_finite());
    }
    let mut out_nan = [0.0f32; 4];
    let mut out_ok = [0.0f32; 4];
    p_lit_nan.eval_row::<4>(&[b1], &mut RowScratch::new(), &mut out_nan);
    p_lit_ok.eval_row::<4>(&[b1], &mut RowScratch::new(), &mut out_ok);
    assert!(out_nan.iter().all(|v| v.is_nan()));
    assert!(out_ok.iter().all(|v| v.is_finite()));
}

#[test]
fn fast_tan_asin_acos_hyperbolics_accuracy_and_edge_cases() {
    // 1. tan(x): dense sweep across [-100, 100] + special values
    let mut max_tan_rel = 0.0f64;
    for i in -20_000..=20_000 {
        let x = (i as f32) * 0.005_03;
        let want = (x as f64).tan();
        if want.abs() > 1e4 {
            continue;
        }
        let got = fast_tan_f32(x) as f64;
        let denom = want.abs().max(1.0);
        max_tan_rel = max_tan_rel.max((got - want).abs() / denom);
    }
    assert!(
        max_tan_rel < 2e-6,
        "fast_tan_f32 max relative error {max_tan_rel:.3e} >= 2e-6"
    );
    assert_eq!(fast_tan_f32(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(fast_tan_f32(-0.0).to_bits(), (-0.0f32).to_bits());
    assert!(fast_tan_f32(f32::NAN).is_nan());
    assert!(fast_tan_f32(f32::INFINITY).is_nan());
    assert!(fast_tan_f32(f32::NEG_INFINITY).is_nan());
    assert!((fast_tan_f32(10_000.0) - 10_000.0_f32.tan()).abs() < 1e-6);

    // Near-pole precision for tan(x): nearest f32 values on both sides of poles.
    let pole_cases = [
        core::f32::consts::FRAC_PI_2.next_down(),
        core::f32::consts::FRAC_PI_2,
        core::f32::consts::FRAC_PI_2.next_up(),
        (-core::f32::consts::FRAC_PI_2).next_down(),
        (-core::f32::consts::FRAC_PI_2).next_up(),
        252.898_21_f32.next_down(),
        252.898_21_f32, // 252.89820861816406_f32, ~4.19e-9 past 161*pi/2
        252.898_21_f32.next_up(),
        -252.898_21_f32,
    ];
    for x in pole_cases {
        let got = fast_tan_f32(x) as f64;
        let want = (x as f64).tan();
        let rel = (got - want).abs() / want.abs();
        assert!(
            rel < 1e-6,
            "fast_tan_f32({x:?}) near pole: got={got} want={want} rel={rel:.3e}"
        );
    }

    // 2. asin(x) and acos(x): dense sweep across [-1, 1] + domain/special values
    let mut max_asin_err = 0.0f64;
    let mut max_acos_err = 0.0f64;
    for i in -20_000..=20_000 {
        let x = (i as f32) / 20_000.0;
        let got_asin = fast_asin_f32(x) as f64;
        let want_asin = (x as f64).asin();
        max_asin_err = max_asin_err.max((got_asin - want_asin).abs());

        let got_acos = fast_acos_f32(x) as f64;
        let want_acos = (x as f64).acos();
        max_acos_err = max_acos_err.max((got_acos - want_acos).abs());
    }
    assert!(
        max_asin_err < 5e-7,
        "fast_asin_f32 max error {max_asin_err:.3e} >= 5e-7"
    );
    assert!(
        max_acos_err < 5e-7,
        "fast_acos_f32 max error {max_acos_err:.3e} >= 5e-7"
    );
    assert_eq!(fast_asin_f32(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(fast_asin_f32(-0.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(fast_asin_f32(1.0), core::f32::consts::FRAC_PI_2);
    assert_eq!(fast_asin_f32(-1.0), -core::f32::consts::FRAC_PI_2);
    assert_eq!(fast_acos_f32(1.0), 0.0);
    assert_eq!(fast_acos_f32(-1.0), core::f32::consts::PI);
    assert_eq!(fast_acos_f32(0.0), core::f32::consts::FRAC_PI_2);
    for oob in [
        -1.0001_f32,
        1.0001,
        -2.0,
        2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        assert!(fast_asin_f32(oob).is_nan(), "asin({oob}) should be NaN");
        assert!(fast_acos_f32(oob).is_nan(), "acos({oob}) should be NaN");
    }

    // 3. sinh(x) and cosh(x): sweep across [-89.4, 89.4] + overflow/special values
    let mut max_sinh_rel = 0.0f64;
    let mut max_cosh_rel = 0.0f64;
    for i in -17_880..=17_880 {
        let x = (i as f32) * 0.005;
        let got_s = fast_sinh_f32(x) as f64;
        let want_s = (x as f64).sinh();
        let denom_s = want_s.abs().max(1e-7);
        max_sinh_rel = max_sinh_rel.max((got_s - want_s).abs() / denom_s);

        let got_c = fast_cosh_f32(x) as f64;
        let want_c = (x as f64).cosh();
        max_cosh_rel = max_cosh_rel.max((got_c - want_c).abs() / want_c.abs());
    }
    assert!(
        max_sinh_rel < 2e-6,
        "fast_sinh_f32 max relative error {max_sinh_rel:.3e} >= 2e-6"
    );
    assert!(
        max_cosh_rel < 2e-6,
        "fast_cosh_f32 max relative error {max_cosh_rel:.3e} >= 2e-6"
    );
    assert_eq!(fast_sinh_f32(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(fast_sinh_f32(-0.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(fast_cosh_f32(0.0), 1.0);
    assert_eq!(fast_cosh_f32(-0.0), 1.0);
    assert!(fast_sinh_f32(89.0).is_finite());
    assert!(fast_cosh_f32(89.0).is_finite());
    assert_eq!(fast_sinh_f32(100.0), f32::INFINITY);
    assert_eq!(fast_sinh_f32(-100.0), f32::NEG_INFINITY);
    assert_eq!(fast_sinh_f32(f32::INFINITY), f32::INFINITY);
    assert_eq!(fast_sinh_f32(f32::NEG_INFINITY), f32::NEG_INFINITY);
    assert!(fast_sinh_f32(f32::NAN).is_nan());
    assert_eq!(fast_cosh_f32(100.0), f32::INFINITY);
    assert_eq!(fast_cosh_f32(-100.0), f32::INFINITY);
    assert_eq!(fast_cosh_f32(f32::INFINITY), f32::INFINITY);
    assert_eq!(fast_cosh_f32(f32::NEG_INFINITY), f32::INFINITY);
    assert!(fast_cosh_f32(f32::NAN).is_nan());

    // 4. tanh(x): sweep across [-20, 20] + saturation/special values
    let mut max_tanh_err = 0.0f64;
    for i in -20_000..=20_000 {
        let x = (i as f32) * 0.001;
        let got = fast_tanh_f32(x) as f64;
        let want = (x as f64).tanh();
        max_tanh_err = max_tanh_err.max((got - want).abs());
    }
    assert!(
        max_tanh_err < 5e-7,
        "fast_tanh_f32 max error {max_tanh_err:.3e} >= 5e-7"
    );
    assert_eq!(fast_tanh_f32(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(fast_tanh_f32(-0.0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(fast_tanh_f32(20.0), 1.0);
    assert_eq!(fast_tanh_f32(-20.0), -1.0);
    assert_eq!(fast_tanh_f32(f32::INFINITY), 1.0);
    assert_eq!(fast_tanh_f32(f32::NEG_INFINITY), -1.0);
    assert!(fast_tanh_f32(f32::NAN).is_nan());

    // Monotonicity of tanh(x) for adjacent f32 values approaching saturation around 8.5.
    let mut x = 8.4_f32;
    let mut prev = fast_tanh_f32(x);
    for _ in 0..200_000 {
        let next_x = x.next_up();
        let next_v = fast_tanh_f32(next_x);
        assert!(
            next_v >= prev,
            "fast_tanh_f32 non-monotonic: tanh({x:?})={prev:?} > tanh({next_x:?})={next_v:?}"
        );
        x = next_x;
        prev = next_v;
        if x > 9.1_f32 {
            break;
        }
    }
    assert_eq!(fast_tanh_f32(8.5_f32), 0.999_999_94_f32);
    assert_eq!(fast_tanh_f32(8.5_f32.next_up()), 0.999_999_94_f32);
}

#[test]
fn transcendental_rows_match_scalar_and_edge_cases() {
    let inputs: [f32; 17] = [
        0.0,
        -0.0,
        0.25,
        -0.25,
        0.5,
        -0.5,
        0.999,
        -0.999,
        1.0,
        -1.0,
        1.5,
        -1.5,
        89.0,
        100.0,
        -100.0,
        f32::INFINITY,
        f32::NAN,
    ];
    for expr in [
        "tan(b1)", "asin(b1)", "acos(b1)", "atan(b1)", "sinh(b1)", "cosh(b1)", "tanh(b1)",
    ] {
        let prog = PointwiseProgram::compile(expr).unwrap();
        let mut row_out = [0.0f32; 17];
        prog.eval_row::<17>(&[inputs], &mut RowScratch::new(), &mut row_out);
        for (i, &x) in inputs.iter().enumerate() {
            let scalar = prog.eval(&[x]);
            let row = row_out[i];
            if scalar.is_nan() {
                assert!(row.is_nan(), "{expr}({x}): expected NaN, got {row}");
            } else if scalar.is_infinite() {
                assert_eq!(row, scalar, "{expr}({x}): inf mismatch");
            } else {
                let tol = 2e-6 * scalar.abs().max(1.0);
                assert!(
                    (row - scalar).abs() <= tol
                        && row.is_sign_negative() == scalar.is_sign_negative(),
                    "{expr}({x}): row={row} vs scalar={scalar}"
                );
            }
        }
    }
}

fn bytecode_err(ops: Vec<Op>, band_numbers: &[u16]) -> CompileError {
    PointwiseProgram::from_ops(ops, mk_bands(band_numbers)).unwrap_err()
}

#[test]
fn from_ops_rejects_stack_underflow() {
    let two = Arity::new(2).unwrap();
    for ops in [
        vec![Op::Add],
        vec![Op::LoadBand(0), Op::Add],
        vec![Op::Neg],
        vec![Op::LoadBand(0), Op::LoadBand(0), Op::Where],
        vec![Op::LoadBand(0), Op::LoadBand(0), Op::In(two)],
        vec![Op::LoadBand(0), Op::Median(two)],
        vec![Op::LoadBand(0), Op::Arctan2],
    ] {
        let err = bytecode_err(ops.clone(), &[1]);
        assert_eq!(*err.kind(), CompileErrorKind::InvalidBytecode, "{ops:?}");
        assert!(err.message().contains("underflow"), "{ops:?}: {err}");
    }
}

#[test]
fn from_ops_rejects_stack_overflow_and_computes_depth() {
    let mut ops = vec![Op::PushConst(1.0); MAX_VM_STACK + 1];
    ops.extend(std::iter::repeat_n(Op::Add, MAX_VM_STACK));
    let err = bytecode_err(ops, &[]);
    assert_eq!(
        *err.kind(),
        CompileErrorKind::LimitExceeded {
            what: Limit::StackDepth,
            got: MAX_VM_STACK + 1,
            max: MAX_VM_STACK
        }
    );

    // Exactly MAX_VM_STACK deep is fine.
    let mut ops = vec![Op::PushConst(1.0); MAX_VM_STACK];
    ops.extend(std::iter::repeat_n(Op::Add, MAX_VM_STACK - 1));
    let prog = PointwiseProgram::from_ops(ops, vec![]).unwrap();
    assert_eq!(usize::from(prog.depth), MAX_VM_STACK);
    assert_eq!(prog.eval(&[]), MAX_VM_STACK as f32);
    let mut out = [0.0f32; 3];
    prog.eval_row::<3>(&[], &mut RowScratch::new(), &mut out);
    assert_eq!(out, [MAX_VM_STACK as f32; 3]);

    // (b1 + b2) * (b1 - b2) peaks at depth 3, computed rather than taken from the caller.
    let ops = vec![
        Op::LoadBand(0),
        Op::LoadBand(1),
        Op::Add,
        Op::LoadBand(0),
        Op::LoadBand(1),
        Op::Sub,
        Op::Mul,
    ];
    let prog = PointwiseProgram::from_ops(ops, mk_bands(&[1, 2])).unwrap();
    assert_eq!(prog.depth, 3);
    let mut out = [0.0f32; 4];
    prog.eval_row(&[[3.0; 4], [1.0; 4]], &mut RowScratch::new(), &mut out);
    assert_eq!(out, [8.0; 4]);
}

#[test]
fn from_ops_rejects_bad_band_and_stage_refs() {
    let err = bytecode_err(vec![Op::LoadBand(1)], &[1]);
    assert!(err.message().contains("LoadBand(1) out of range"), "{err}");
    let err = bytecode_err(vec![Op::LoadBand(0)], &[]);
    assert!(err.message().contains("out of range"), "{err}");
    let err = bytecode_err(vec![Op::LoadStage(0)], &[1]);
    assert_eq!(*err.kind(), CompileErrorKind::InvalidBytecode);
    assert!(err.message().contains("LoadStage"), "{err}");
    let err = bytecode_err(vec![Op::LoadBand(0)], &[2, 2]);
    assert_eq!(*err.kind(), CompileErrorKind::InvalidBytecode);
    assert!(err.message().contains("b2 is listed twice"), "{err}");
    let too_many: Vec<u16> = (1..=MAX_EXPR_BANDS as u16 + 1).collect();
    assert!(matches!(
        bytecode_err(vec![Op::LoadBand(0)], &too_many).kind(),
        CompileErrorKind::LimitExceeded {
            what: Limit::Bands,
            ..
        }
    ));
}

#[test]
fn from_ops_rejects_bad_final_depth() {
    for ops in [vec![], vec![Op::PushConst(1.0), Op::PushConst(2.0)]] {
        let err = bytecode_err(ops.clone(), &[1]);
        assert!(err.message().contains("exactly one"), "{ops:?}: {err}");
    }
}

#[test]
fn immediates_are_validated_by_their_types() {
    assert!(Arity::new(0).is_none());
    assert!(Arity::new(Arity::MAX + 1).is_none());
    assert_eq!(Arity::new(Arity::MAX).map(Arity::get), Some(16));
    for c in [
        41.0_f32,
        0.0,
        -2.0,
        f32::NAN,
        f32::INFINITY,
        1e-9,
        3.0,
        2.0e30,
        2.0f32.powi(-21),
    ] {
        assert!(Pow2::new(c).is_none(), "{c}");
    }
    for c in [8.0_f32, 0.5, 2.0f32.powi(-20), 2.0f32.powi(99)] {
        assert_eq!(Pow2::new(c).map(Pow2::get), Some(c));
    }
    let ops = vec![Op::LoadBand(0), Op::ModPow2(Pow2::new(8.0).unwrap())];
    let prog = PointwiseProgram::from_ops(ops, mk_bands(&[1])).unwrap();
    assert_eq!(prog.eval(&[19.0]), 3.0);
}

/// Re-derive every invariant the constructors establish.
fn check_invariants(prog: &Program) {
    match prog {
        Program::Pointwise(p) => {
            assert_eq!(validate_ops(&p.ops, p.bands.len(), 0).unwrap(), p.depth);
        }
        Program::Spatial(s) => {
            assert!(!s.stages.is_empty());
            assert_eq!(
                validate_ops(&s.ops, s.bands.len(), s.stages.len()).unwrap(),
                s.depth
            );
            let mut halo = 0;
            for (i, st) in s.stages.iter().enumerate() {
                assert_eq!(
                    validate_ops(&st.input_ops, s.bands.len(), i).unwrap(),
                    st.input_depth
                );
                let in_halo = usize::from(st.out_halo) + st.op.halo();
                halo = halo.max(in_halo);
                for op in &st.input_ops {
                    if let Op::LoadStage(dep) = op {
                        assert!(usize::from(s.stages[usize::from(*dep)].out_halo) >= in_halo);
                    }
                }
            }
            assert_eq!(s.halo(), halo);
            assert!((1..=Program::MAX_HALO).contains(&halo));
        }
    }
    let bands = prog.bands();
    for (i, b) in bands.iter().enumerate() {
        assert!(!bands[..i].contains(b));
    }
}

#[test]
fn compiled_programs_satisfy_their_invariants() {
    for expr in [
        "(b2 - b1) / (b2 + b1)",
        "where(b1 > 0, in(b2, 1, 2, 3), median(b1, b2, b3))",
        "focal_max(b1, 2) + grad(focal_mean(b2 * 2, 3))",
        "where(focal_max(in(b2, 3, 8, 9), 4), nan, b1)",
        "dx(dy(b1)) - focal_std(b1, 1)",
        "focal_max(b1, 1) + focal_max(focal_max(b2, 1) * 2, 5)",
    ] {
        check_invariants(&Program::compile(expr).unwrap());
    }
}

/// Copy the `w x h` window at `(x0, y0)` out of a `full_w`-wide plane.
fn crop(plane: &[f32], full_w: usize, x0: usize, y0: usize, w: usize, h: usize) -> Vec<f32> {
    (0..h)
        .flat_map(|y| plane[(y0 + y) * full_w + x0..][..w].iter().copied())
        .collect()
}

#[test]
fn unread_stages_with_less_halo_do_not_disturb_the_scalar_tail() {
    // Audit repro: evaluating stage 2's input (halo 5) walks every earlier stage, including
    // stage 0 (`focal_max(b1, 1)`, out_halo 0) which it never reads. The input rectangle is
    // 80 px wide (one 64-px chunk plus a 16-px scalar tail).
    let expr = "focal_max(b1, 1) + focal_max(focal_max(b2, 1) * 2, 5)";
    let prog = spatial(expr);
    assert_eq!(prog.halo(), 6);
    assert_eq!(prog.stages[0].out_halo, 0);
    let (out_w, out_h, halo) = (70usize, 3usize, 6usize);
    let (fw, fh) = (out_w + 2 * halo, out_h + 2 * halo);
    let b1: Vec<f32> = (0..fw * fh).map(|i| ((i * 37) % 101) as f32).collect();
    let b2: Vec<f32> = (0..fw * fh).map(|i| ((i * 53) % 97) as f32).collect();
    let mut got = vec![0.0f32; out_w * out_h];
    Program::Spatial(prog)
        .eval_plane(&[&b1, &b2], PlaneSize::new(fw, fh), &mut got)
        .unwrap();

    let lhs = Program::compile("focal_max(b1, 1)").unwrap();
    let rhs = Program::compile("focal_max(focal_max(b1, 1) * 2, 5)").unwrap();
    let mut want_l = vec![0.0f32; out_w * out_h];
    let mut want_r = vec![0.0f32; out_w * out_h];
    let b1_crop = crop(&b1, fw, 5, 5, out_w + 2, out_h + 2);
    lhs.eval_plane(
        &[&b1_crop],
        PlaneSize::new(out_w + 2, out_h + 2),
        &mut want_l,
    )
    .unwrap();
    rhs.eval_plane(&[&b2], PlaneSize::new(fw, fh), &mut want_r)
        .unwrap();
    for i in 0..out_w * out_h {
        assert_eq!(got[i], want_l[i] + want_r[i], "pixel {i}");
    }
}

#[test]
fn nan_strict_excludes_nan_observing_ops_and_windows() {
    for expr in [
        "focal_max(b1, 1)",
        "focal_min(b1, 1)",
        "focal_mean(b1, 1)",
        "focal_std(b1, 1)",
        "grad(focal_mean(b1, 1))",
        "where(b1 > 0, b1, 0)",
        "isnan(b1)",
        "isfinite(b1) + 1",
        "isinf(b1)",
        "in(b1, b2, 3)",
        "grad(where(b1 > 0, b1, 0))",
    ] {
        assert!(!Program::compile(expr).unwrap().nan_strict(), "{expr}");
    }
    for expr in [
        "b1 + 1",
        "grad(b1)",
        "dx(b1) * dy(b2)",
        "median(b1, b2) % 4",
    ] {
        assert!(Program::compile(expr).unwrap().nan_strict(), "{expr}");
    }
    // `in` really does see past a NaN candidate.
    let p = PointwiseProgram::compile("in(b1, b2, 3)").unwrap();
    assert_eq!(p.eval(&[3.0, f32::NAN]), 1.0);
}

#[test]
fn nan_strict_requires_every_declared_band_loaded() {
    let bands = |n: u16| (1..=n).map(|i| Band::new(i).unwrap()).collect::<Vec<_>>();
    let strict = |ops: Vec<Op>, n| {
        Program::from(PointwiseProgram::from_ops(ops, bands(n)).unwrap()).nan_strict()
    };

    // Issue #35: an unused declared band hides its NaN.
    let p = PointwiseProgram::from_ops(vec![Op::LoadBand(0)], bands(2)).unwrap();
    assert_eq!(p.eval(&[42.0, f32::NAN]), 42.0);
    assert!(!Program::from(p).nan_strict());
    assert!(!strict(vec![Op::LoadBand(1)], 2));
    assert!(!strict(vec![Op::PushConst(1.0)], 1));

    // Every band loaded, all ops strict.
    assert!(strict(vec![Op::LoadBand(0), Op::LoadBand(1), Op::Add], 2));
    assert!(strict(vec![Op::LoadBand(1), Op::LoadBand(0), Op::Sub], 2));
    // Loaded but through a NaN-observing op.
    assert!(!strict(vec![Op::LoadBand(0), Op::IsNan], 1));

    // No bands: no NaN input exists, so a constant is vacuously strict.
    assert!(strict(vec![Op::PushConst(1.0)], 0));
    assert!(Program::compile("1 + 2").unwrap().nan_strict());

    // Maximum band count (MAX_EXPR_BANDS = 16; slots are u8, and the check is sized by
    // `bands().len()`, so no fixed-width truncation).
    let n = crate::ast::MAX_EXPR_BANDS as u16;
    let mut all = vec![Op::LoadBand(0)];
    for s in 1..n as u8 {
        all.extend([Op::LoadBand(s), Op::Add]);
    }
    assert!(strict(all.clone(), n));
    all.truncate(all.len() - 2);
    all.push(Op::Neg);
    assert!(!strict(all, n), "last band unused");
    assert!(PointwiseProgram::from_ops(vec![Op::LoadBand(0)], bands(n + 1)).is_err());
}

#[test]
fn compile_options_are_exact() {
    let ops = |n| CompileOptions::new().with_max_ops(n);
    let limit = |src: &str, opts: &CompileOptions| match Program::compile_with(src, opts)
        .unwrap_err()
        .kind()
    {
        CompileErrorKind::LimitExceeded { what, got, max } => (*what, *got, *max),
        other => panic!("{src}: {other:?}"),
    };
    assert_eq!(ops(3).max_ops(), 3);
    assert_eq!(
        CompileOptions::default().max_source_bytes(),
        CompileOptions::DEFAULT_MAX_SOURCE_BYTES
    );
    assert_eq!(limit("b1", &ops(0)), (Limit::Ops, 1, 0));
    // `b1 + b2` lowers to 3 ops.
    assert!(Program::compile_with("b1 + b2", &ops(3)).is_ok());
    assert_eq!(limit("b1 + b2", &ops(2)), (Limit::Ops, 3, 2));
    // Below the default is enforced, not raised; above it is honoured.
    let long = ["b1"; 200].join("+");
    assert_eq!(limit(&long, &ops(256)), (Limit::Ops, 399, 256));
    assert!(Program::compile_with(&long, &ops(399)).is_ok());
    // The source limit is independent of the op limit.
    let src_limit = CompileOptions::new().with_max_source_bytes(4);
    assert_eq!(limit("b1 + b2", &src_limit), (Limit::SourceBytes, 7, 4));
    assert!(Program::compile_with("b1+1", &src_limit).is_ok());
    let wide = format!("b1{}", " ".repeat(CompileOptions::DEFAULT_MAX_SOURCE_BYTES));
    assert_eq!(
        limit(&wide, &CompileOptions::default()).0,
        Limit::SourceBytes
    );
}

#[test]
fn compile_errors_carry_kinds_and_spans() {
    let err = |src: &str| Program::compile(src).unwrap_err();
    let e = err("b1 + nope");
    assert_eq!(*e.kind(), CompileErrorKind::UnknownIdentifier);
    assert_eq!(e.span(), Some(5..9));
    let e = err("b0 * 2");
    assert_eq!(*e.kind(), CompileErrorKind::UnknownIdentifier);
    assert_eq!(e.span(), Some(0..2));
    let e = err("b1 + frob(b2)");
    assert_eq!(*e.kind(), CompileErrorKind::UnknownFunction);
    assert_eq!(e.span(), Some(5..9));
    let e = err("sqrt(b1, b2)");
    assert_eq!(
        *e.kind(),
        CompileErrorKind::Arity {
            expected: 1,
            got: 2
        }
    );
    assert_eq!(e.span(), Some(0..4));
    let e = err("median()");
    assert_eq!(
        *e.kind(),
        CompileErrorKind::Arity {
            expected: 1,
            got: 0
        }
    );
    let e = err("focal_max(b1, b2)");
    assert_eq!(*e.kind(), CompileErrorKind::InvalidArgument);
    assert_eq!(e.span(), Some(0..9));
    let e = err("focal_max(b1, 33)");
    assert_eq!(*e.kind(), CompileErrorKind::InvalidArgument);
    let e = err("focal_min(focal_max(b1, 20), 15)");
    assert!(matches!(
        e.kind(),
        CompileErrorKind::LimitExceeded {
            what: Limit::Halo,
            got: 35,
            max: 32
        }
    ));
    let many_bands = (1..=17)
        .map(|i| format!("b{i}"))
        .collect::<Vec<_>>()
        .join("+");
    let e = err(&many_bands);
    assert!(matches!(
        e.kind(),
        CompileErrorKind::LimitExceeded {
            what: Limit::Bands,
            got: 17,
            max: 16
        }
    ));
    assert_eq!(e.span(), Some(many_bands.len() - 3..many_bands.len()));
    let e = err("b1 +");
    assert_eq!(*e.kind(), CompileErrorKind::Syntax);
    assert_eq!(e.span(), Some(4..4));
    assert!(e.to_string().contains("(at bytes 4..4)"), "{e}");
}

#[test]
fn spatial_programs_are_not_pointwise() {
    let e = PointwiseProgram::compile("b1 + grad(b2)").unwrap_err();
    assert_eq!(
        *e.kind(),
        CompileErrorKind::SpatialNotAllowed { op: "grad" }
    );
    assert_eq!(e.span(), Some(5..9));
    let e = Program::compile("focal_std(b1, 2) - b1")
        .unwrap()
        .into_pointwise()
        .unwrap_err();
    assert_eq!(
        *e.kind(),
        CompileErrorKind::SpatialNotAllowed { op: "focal_std" }
    );
    let p = Program::compile("b1 * 2")
        .unwrap()
        .into_pointwise()
        .unwrap();
    assert_eq!(p.eval(&[2.0]), 4.0);
}

#[test]
fn eval_plane_checks_sizes_before_touching_data() {
    let pw = Program::compile("b1 + b2").unwrap();
    let plane = [1.0f32; 4];
    let mut out = [0.0f32; 4];
    assert_eq!(
        pw.eval_plane(&[&plane], PlaneSize::new(2, 2), &mut out),
        Err(EvalError::BandCount {
            expected: 2,
            got: 1
        })
    );
    assert_eq!(
        pw.eval_plane(&[&plane, &plane[..3]], PlaneSize::new(2, 2), &mut out),
        Err(EvalError::BufferLen {
            role: BufferRole::Input {
                slot: 1,
                band: Some(Band::new(2).unwrap()),
            },
            needed: 4,
            got: 3
        })
    );
    let size = PlaneSize::new(2, 2);
    assert_eq!(
        pw.eval_plane(&[&plane, &[1.; 5]], size, &mut out),
        Err(EvalError::BufferLen {
            role: BufferRole::Input {
                slot: 1,
                band: Band::new(2)
            },
            needed: 4,
            got: 5
        })
    );
    assert_eq!(out, [0.; 4]);
    let mut oversized = [42.; 5];
    assert_eq!(
        pw.eval_plane_with_scratch(
            &[&plane, &plane],
            size,
            &mut PlaneScratch::new(),
            &mut oversized
        ),
        Err(EvalError::BufferLen {
            role: BufferRole::Output,
            needed: 4,
            got: 5
        })
    );
    assert_eq!(oversized, [42.; 5]);
    let err_in = pw
        .eval_plane(&[&plane, &plane[..3]], PlaneSize::new(2, 2), &mut out)
        .unwrap_err();
    assert!(err_in.to_string().contains("slot 1 (b2)"), "{err_in}");
    assert_eq!(
        pw.eval_plane(&[&plane, &plane], PlaneSize::new(2, 2), &mut out[..3]),
        Err(EvalError::BufferLen {
            role: BufferRole::Output,
            needed: 4,
            got: 3
        })
    );
    let err_out = pw
        .eval_plane(&[&plane, &plane], PlaneSize::new(2, 2), &mut out[..3])
        .unwrap_err();
    assert!(err_out.to_string().contains("output buffer"), "{err_out}");
    pw.eval_plane(&[&plane, &plane], PlaneSize::new(2, 2), &mut out)
        .unwrap();
    assert_eq!(out, [2.0; 4]);

    let sp = Program::compile("focal_mean(b1, 2)").unwrap();
    assert_eq!(
        sp.eval_plane(&[&plane], PlaneSize::new(3, 5), &mut out),
        Err(EvalError::PlaneTooSmall {
            width: 3,
            height: 5,
            halo: 2
        })
    );
    // Exactly twice the halo: an empty output, nothing to do.
    sp.eval_plane(&[&[0.; 16]], PlaneSize::new(4, 4), &mut [])
        .unwrap();
    assert_eq!(
        sp.eval_plane(&[&[]], PlaneSize::new(usize::MAX, 5), &mut out),
        Err(EvalError::DimensionOverflow)
    );
}

#[test]
fn missing_slots_return_nan() {
    let p = PointwiseProgram::compile("isnan(b3)").unwrap();
    assert!(p.eval(&[]).is_nan());
    assert!(p.eval_f64(&[]).is_nan());
    assert!(p.eval_by_band_number(&[1.]).is_nan());
    assert!(p.eval(&[1., 2.]).is_nan());
    let mut out = [0.; 4];
    p.eval_row(&[], &mut RowScratch::new(), &mut out);
    assert!(out.iter().all(|x| x.is_nan()));
    out.fill(0.);
    p.eval_row_slices(&[], &mut RowScratch::new(), &mut out);
    assert!(out.iter().all(|x| x.is_nan()));
}

#[test]
fn eval_by_band_number_treats_absent_bands_as_nodata() {
    let prog = PointwiseProgram::compile("b3 - b1").unwrap();
    assert_eq!(prog.eval_by_band_number(&[1.0, 2.0, 5.0]), 4.0);
    assert!(prog.eval_by_band_number(&[1.0, 2.0]).is_nan());
}

#[test]
fn check_gpu_reports_why() {
    PointwiseProgram::compile("(b2 - b1) / (b2 + b1)")
        .unwrap()
        .check_gpu()
        .unwrap();
    assert_eq!(
        PointwiseProgram::compile("isnan(b1)").unwrap().check_gpu(),
        Err(GpuUnsupported::Op(Op::IsNan))
    );
    let nine = (1..=9)
        .map(|i| format!("b{i}"))
        .collect::<Vec<_>>()
        .join("+");
    assert_eq!(
        PointwiseProgram::compile(&nine).unwrap().check_gpu(),
        Err(GpuUnsupported::TooManyBands { got: 9, max: 8 })
    );
    let long = ["b1"; 200].join("+");
    let opts = CompileOptions::new().with_max_ops(1024);
    let prog = Program::compile_with(&long, &opts)
        .unwrap()
        .into_pointwise()
        .unwrap();
    assert_eq!(
        prog.check_gpu(),
        Err(GpuUnsupported::TooManyOps { got: 399, max: 256 })
    );
}

#[test]
fn bitor_compiles_through_resolved_call_and_evaluates() {
    let prog = PointwiseProgram::compile("b1 | b2").unwrap();
    assert_eq!(
        prog.ops().last(),
        pointwise_op(ResolvedCall::BitOr).as_ref()
    );
    assert_eq!(prog.eval(&[12.0, 10.0]), 14.0);
}

#[test]
fn var_std_of_huge_finite_bands_do_not_overflow() {
    let var = PointwiseProgram::compile("var(b1, b2)").unwrap();
    let std = PointwiseProgram::compile("std(b1, b2)").unwrap();
    let m = f64::MAX;
    assert_eq!(var.eval_f64(&[m, m]), 0.0);
    assert_eq!(std.eval_f64(&[m, m]), 0.0);
    assert_eq!(std.eval_f64(&[m, -m]), m);
    assert_eq!(std.eval_f64(&[m, m / 2.0]), m / 4.0);
    assert_eq!(var.eval_f64(&[1.0, 3.0]), 1.0);
    assert!(std.eval_f64(&[f64::INFINITY, 0.0]).is_nan());
    assert!(std.eval_f64(&[f64::INFINITY, f64::INFINITY]).is_nan());
    assert!(var.eval_f64(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
}

#[test]
fn std_and_var_of_constant_and_extreme_magnitude_bands_are_accurate() {
    let std2 = PointwiseProgram::compile("std(b1, b2)").unwrap();
    let var2 = PointwiseProgram::compile("var(b1, b2)").unwrap();
    let std3 = PointwiseProgram::compile("std(b1, b2, b3)").unwrap();
    let var3 = PointwiseProgram::compile("var(b1, b2, b3)").unwrap();
    let std4 = PointwiseProgram::compile("std(b1, b2, b3, b4)").unwrap();

    // Constant inputs must not pick up rounding noise from summing before dividing.
    assert_eq!(std3.eval_f64(&[1e99; 3]), 0.0);
    assert_eq!(var3.eval_f64(&[1e99; 3]), 0.0);
    assert_eq!(std3.eval_f64(&[f64::MAX; 3]), 0.0);
    assert_eq!(std3.eval(&[1e30_f32; 3]), 0.0);
    let mut row_out = [0.0f32; 4];
    std3.eval_row::<4>(&[[1e30_f32; 4]; 3], &mut RowScratch::new(), &mut row_out);
    assert_eq!(row_out, [0.0; 4]);

    // Tiny centered deviations whose squares underflow f64 must still produce exact std.
    assert_eq!(std2.eval_f64(&[1e-200, -1e-200]), 1e-200);
    assert_eq!(var2.eval_f64(&[1e-200, -1e-200]), 0.0);
    let tiny = f64::from_bits(1);
    assert_eq!(std2.eval_f64(&[tiny, -tiny]), tiny);

    // Overflowing differences and centered deviations must fall back cleanly without overflow.
    let m = f64::MAX;
    let got3 = std3.eval_f64(&[m, -m, -m]);
    let want3 = (8.0 / 9.0_f64).sqrt() * m;
    assert!(got3.is_finite());
    assert!((got3 - want3).abs() <= want3 * 1e-14);

    let got4 = std4.eval_f64(&[0.0, m, -m, -m]);
    let want4 = 0.6875_f64.sqrt() * m;
    assert!(got4.is_finite());
    assert!((got4 - want4).abs() <= want4 * 1e-14);
}

#[test]
fn eval_f64_std_and_var_conditioned_subnormal_normal_constant_and_large_offset() {
    let std2 = PointwiseProgram::compile("std(b1, b2)").unwrap();
    let var2 = PointwiseProgram::compile("var(b1, b2)").unwrap();
    let std3 = PointwiseProgram::compile("std(b1, b2, b3)").unwrap();
    let var3 = PointwiseProgram::compile("var(b1, b2, b3)").unwrap();
    let std4 = PointwiseProgram::compile("std(b1, b2, b3, b4)").unwrap();
    let var4 = PointwiseProgram::compile("var(b1, b2, b3, b4)").unwrap();

    // Subnormal deviations: must not prematurely round mean_delta or overflow reciprocals.
    let t = f64::from_bits(1);
    let t2 = f64::from_bits(2);
    let t3 = f64::from_bits(3);
    assert_eq!(std3.eval_f64(&[0.0, 0.0, t]).to_bits(), 0);
    assert_eq!(var3.eval_f64(&[0.0, 0.0, t]).to_bits(), 0);
    assert_eq!(std3.eval_f64(&[0.0, 0.0, t2]).to_bits(), 1);
    assert_eq!(std3.eval_f64(&[0.0, t, t2]).to_bits(), 1);
    assert_eq!(std2.eval_f64(&[0.0, t]).to_bits(), 0);
    assert_eq!(std2.eval_f64(&[0.0, t2]).to_bits(), 1);
    assert_eq!(std2.eval_f64(&[0.0, t3]).to_bits(), 2);

    // Normal inputs whose anchor-relative deviations are subnormal.
    let min_pos = f64::MIN_POSITIVE;
    assert_eq!(std3.eval_f64(&[min_pos, min_pos, min_pos + t]).to_bits(), 0);
    assert_eq!(
        std3.eval_f64(&[min_pos, min_pos, min_pos + t2]).to_bits(),
        1
    );

    // Largest subnormal input.
    let max_sub = f64::from_bits((1u64 << 52) - 1);
    let got_sub = std3.eval_f64(&[0.0, 0.0, max_sub]);
    let want_sub = (2.0 / 9.0_f64).sqrt() * max_sub;
    assert!((got_sub - want_sub).abs() <= t2);

    // Normal inputs and extreme-but-finite variance boundaries.
    assert!((var3.eval_f64(&[1.0, 2.0, 3.0]) - 2.0 / 3.0).abs() <= 1e-15);
    assert!((std3.eval_f64(&[1.0, 2.0, 3.0]) - (2.0 / 3.0_f64).sqrt()).abs() <= 1e-15);
    assert_eq!(var4.eval_f64(&[2.0, 4.0, 4.0, 4.0]), 0.75);
    assert_eq!(std4.eval_f64(&[2.0, 4.0, 4.0, 4.0]), 0.75_f64.sqrt());
    assert_eq!(var2.eval_f64(&[-10.0, 10.0]), 100.0);
    assert_eq!(std2.eval_f64(&[-10.0, 10.0]), 10.0);
    let p_neg510 = f64::from_bits(((-510 + 1023) as u64) << 52);
    assert_eq!(var2.eval_f64(&[0.0, p_neg510]), f64::MIN_POSITIVE);
    let p_512 = f64::from_bits(((512 + 1023) as u64) << 52);
    let p_1022 = f64::from_bits(((1022 + 1023) as u64) << 52);
    assert_eq!(var2.eval_f64(&[0.0, p_512]), p_1022);

    // Constant inputs across subnormal, zero, normal, and max scales must be exact 0.0.
    for c in [0.0, -0.0, t, max_sub, 1e-300, 1e15, f64::MAX] {
        assert_eq!(std3.eval_f64(&[c, c, c]), 0.0);
        assert_eq!(var3.eval_f64(&[c, c, c]), 0.0);
    }
    assert_eq!(std3.eval_f64(&[-0.0, 0.0, -0.0]), 0.0);
    assert_eq!(var3.eval_f64(&[-0.0, 0.0, -0.0]), 0.0);

    // Large-offset inputs must preserve full deviation precision.
    let base = 1e15_f64;
    assert!((var3.eval_f64(&[base, base + 1.0, base + 2.0]) - 2.0 / 3.0).abs() <= 1e-15);
    assert!(
        (std3.eval_f64(&[base, base + 1.0, base + 2.0]) - (2.0 / 3.0_f64).sqrt()).abs() <= 1e-15
    );
    let huge = f64::from_bits(((1000 + 1023) as u64) << 52);
    let delta = f64::from_bits(((950 + 1023) as u64) << 52);
    let got_huge = std3.eval_f64(&[huge, huge, huge + delta]);
    let want_huge = (2.0 / 9.0_f64).sqrt() * delta;
    assert!((got_huge - want_huge).abs() <= want_huge * 1e-14);
}

#[test]
fn band_as_u16_slice_is_zero_cost_transparent_view() {
    let bands = mk_bands(&[1, 3, 7, 16]);
    let view = Band::as_u16_slice(&bands);
    assert_eq!(view, &[1, 3, 7, 16]);
    assert_eq!(view.as_ptr() as usize, bands.as_ptr() as usize);
    assert_eq!(Band::as_u16_slice(&[]), &[] as &[u16]);
}

#[test]
fn eval_slices_and_eval_row_slices_match_scalar_across_widths() {
    let prog = PointwiseProgram::compile("(b1 - b2) / (b1 + b2) + sqrt(abs(b3))").unwrap();
    let mut scratch = RowScratch::new();
    for len in [0usize, 1, 5, 63, 64, 65, 130] {
        let b1: Vec<f32> = (0..len)
            .map(|i| {
                if i % 13 == 0 {
                    f32::NAN
                } else {
                    i as f32 + 1.0
                }
            })
            .collect();
        let b2: Vec<f32> = (0..len).map(|i| (i as f32) * 0.5 - 2.0).collect();
        let b3: Vec<f32> = (0..len).map(|i| (i as f32) * 0.25 - 10.0).collect();
        let mut out = vec![0.0f32; len];
        prog.eval_slices(&[&b1, &b2, &b3], &mut scratch, &mut out)
            .unwrap();
        for i in 0..len {
            let want = prog.eval(&[b1[i], b2[i], b3[i]]);
            if want.is_nan() {
                assert!(out[i].is_nan(), "len={len} i={i}: expected NaN");
            } else {
                assert_eq!(out[i].to_bits(), want.to_bits(), "len={len} i={i}");
            }
        }
    }

    // Error checking before touching output
    let a = [1.0f32; 4];
    let mut out = [0.0f32; 4];
    assert_eq!(
        prog.eval_slices(&[&a, &a], &mut scratch, &mut out),
        Err(EvalError::BandCount {
            expected: 3,
            got: 2
        })
    );
    assert_eq!(
        prog.eval_slices(&[&a, &a[..3], &a], &mut scratch, &mut out),
        Err(EvalError::BufferLen {
            role: BufferRole::Input {
                slot: 1,
                band: Some(Band::new(2).unwrap()),
            },
            needed: 4,
            got: 3
        })
    );

    // eval_row_slices zero-copy fixed-width
    let r1 = [1.0f32, 2.0, 3.0, 4.0];
    let r2 = [0.5f32, 1.5, 2.5, 3.5];
    let r3 = [4.0f32, 9.0, 16.0, 25.0];
    let mut row_out = [0.0f32; 4];
    let mut rscratch = RowScratch::new();
    prog.eval_row_slices(&[&r1, &r2, &r3], &mut rscratch, &mut row_out);
    for i in 0..4 {
        assert_eq!(
            row_out[i].to_bits(),
            prog.eval(&[r1[i], r2[i], r3[i]]).to_bits()
        );
    }
}

#[test]
fn plane_scratch_matches_tls_and_reports_retained_memory() {
    let mut scratch = PlaneScratch::new();
    assert_eq!(scratch.retained_bytes(), 0);
    assert!(format!("{scratch:?}").contains("PlaneScratch"));

    // Spatial program with nested stages
    let sp = Program::compile("focal_mean(b1 + 1, 2) - grad(b2)").unwrap();
    let (out_w, out_h, halo) = (70usize, 12usize, sp.halo());
    let (fw, fh) = (out_w + 2 * halo, out_h + 2 * halo);
    let b1: Vec<f32> = (0..fw * fh).map(|i| (i % 37) as f32).collect();
    let b2: Vec<f32> = (0..fw * fh).map(|i| ((i * 3) % 29) as f32).collect();

    let mut tls_out = vec![0.0f32; out_w * out_h];
    let mut sc_out = vec![0.0f32; out_w * out_h];
    sp.eval_plane(&[&b1, &b2], PlaneSize::new(fw, fh), &mut tls_out)
        .unwrap();
    sp.eval_plane_with_scratch(
        &[&b1, &b2],
        PlaneSize::new(fw, fh),
        &mut scratch,
        &mut sc_out,
    )
    .unwrap();
    assert_eq!(sc_out, tls_out);
    assert!(scratch.retained_bytes() > 0);

    // Pointwise program also reuses the same PlaneScratch cleanly
    let pw = Program::compile("b1 * 2 + b2").unwrap();
    let mut pw_tls = vec![0.0f32; fw * fh];
    let mut pw_sc = vec![0.0f32; fw * fh];
    pw.eval_plane(&[&b1, &b2], PlaneSize::new(fw, fh), &mut pw_tls)
        .unwrap();
    pw.eval_plane_with_scratch(
        &[&b1, &b2],
        PlaneSize::new(fw, fh),
        &mut scratch,
        &mut pw_sc,
    )
    .unwrap();
    assert_eq!(pw_sc, pw_tls);

    // Standalone SpatialOp with explicit scratch (padded dims match Program::eval_plane)
    let op = SpatialOp::Window {
        stat: WindowStat::Max,
        radius: Radius::new(2).unwrap(),
    };
    let mut op_tls = vec![0.0f32; out_w * out_h];
    let mut op_sc = vec![0.0f32; out_w * out_h];
    op.eval(&b1, fw, fh, &mut op_tls).unwrap();
    op.eval_with_scratch(&b1, fw, fh, &mut scratch, &mut op_sc)
        .unwrap();
    assert_eq!(op_sc, op_tls);

    scratch.clear();
    assert_eq!(scratch.retained_bytes(), 0);
}

#[test]
fn ergonomic_constructors_accessors_traits_and_by_band_number_planes() {
    // PointwiseProgram::compile_with
    let opts = CompileOptions::new().with_max_ops(2);
    assert!(PointwiseProgram::compile_with("b1 + b2", &opts).is_err());
    let pw =
        PointwiseProgram::compile_with("b3 - b1", &CompileOptions::new().with_max_ops(3)).unwrap();
    assert_eq!(band_numbers(pw.bands()), [1, 3]);

    // Program accessors and From impls
    let prog: Program = pw.clone().into();
    assert!(!prog.is_spatial());
    assert_eq!(prog.as_pointwise(), Some(&pw));
    assert!(prog.as_spatial().is_none());

    let sp: Program = "focal_mean(b3 - b1, 1)".parse().unwrap();
    assert!(sp.is_spatial());
    assert!(sp.as_pointwise().is_none());
    let sp_inner = sp.as_spatial().unwrap().clone();
    let sp_roundtrip: Program = sp_inner.into();
    assert_eq!(sp_roundtrip, sp);

    // FromStr on PointwiseProgram and Band; TryFrom / From / Display on Band, Radius, Arity, Pow2
    let parsed_pw: PointwiseProgram = "(b2 - b1) / (b2 + b1)".parse().unwrap();
    assert_eq!(
        parsed_pw.bands(),
        &[Band::try_from(1).unwrap(), Band::try_from(2).unwrap()]
    );
    assert_eq!("b3".parse::<Band>().unwrap(), Band::new(3).unwrap());
    assert_eq!("B12".parse::<Band>().unwrap(), Band::new(12).unwrap());
    assert_eq!(u16::from(Band::new(7).unwrap()), 7);
    assert!(Band::try_from(0).is_err());
    for bad_band in ["", "b", "b0", "b+1", "b-1", "x1", "b99999"] {
        assert!(
            bad_band.parse::<Band>().is_err(),
            "should reject {bad_band:?}"
        );
    }

    let r = Radius::try_from(4).unwrap();
    assert_eq!(r.to_string(), "4");
    assert_eq!(u8::from(r), 4);
    assert_eq!(usize::from(r), 4);
    assert!(Radius::try_from(0).is_err());
    assert!(Radius::try_from(33).is_err());

    let a = Arity::try_from(5).unwrap();
    assert_eq!(a.to_string(), "5");
    assert_eq!(u8::from(a), 5);
    assert!(Arity::try_from(0).is_err());
    assert!(Arity::try_from(17).is_err());

    let p2 = Pow2::try_from(8.0).unwrap();
    assert_eq!(p2.to_string(), "8");
    assert_eq!(f32::from(p2), 8.0);
    assert!(Pow2::try_from(3.0).is_err());

    let b1 = [1.0f32; 16];
    let b2 = [99.0f32; 16];
    let b3 = [5.0f32; 16];
    let b4 = [42.0f32; 16];
    let mut out_pw = [0.0f32; 16];
    let stack: [&[f32]; 4] = [&b1, &b2, &b3, &b4];
    prog.eval_plane_from(
        PlaneSize::new(4, 4),
        |b| stack.get(b.index0()).copied(),
        &mut PlaneScratch::new(),
        &mut out_pw,
    )
    .unwrap();
    assert_eq!(out_pw, [4.0; 16]);
    let mut out_slices = [0.0f32; 16];
    pw.eval_slices_by_band_number(
        &[&b1, &b2, &b3, &b4],
        &mut RowScratch::new(),
        &mut out_slices,
    )
    .unwrap();
    assert_eq!(out_slices, [4.0; 16]);

    let mut out_sp = [0.0f32; 4];
    let mut scratch = PlaneScratch::new();
    sp.eval_plane(&[&b1, &b3], PlaneSize::new(4, 4), &mut out_sp)
        .unwrap();
    assert_eq!(out_sp, [4.0; 4]);
    let mut out_sp_sc = [0.0f32; 4];
    sp.eval_plane_with_scratch(
        &[&b1, &b3],
        PlaneSize::new(4, 4),
        &mut scratch,
        &mut out_sp_sc,
    )
    .unwrap();
    assert_eq!(out_sp_sc, [4.0; 4]);

    assert_eq!(
        pw.eval_slices_by_band_number(&stack[..2], &mut RowScratch::new(), &mut out_pw),
        Err(EvalError::MissingBand(Band::new(3).unwrap()))
    );
    assert_eq!(
        prog.eval_plane(&[&b1], PlaneSize::new(4, 4), &mut out_pw),
        Err(EvalError::BandCount {
            expected: 2,
            got: 1
        })
    );

    // PlaneSize helpers on Program
    assert_eq!(
        sp.padded_size(PlaneSize::new(2, 2)),
        Ok(PlaneSize::new(4, 4))
    );
    assert_eq!(
        sp.output_size(PlaneSize::new(4, 4)),
        Ok(PlaneSize::new(2, 2))
    );
}

#[test]
fn single_arg_var_std_inf_and_shr_sub_neg1_regression() {
    let var1 = PointwiseProgram::compile("var(b1)").unwrap();
    let std1 = PointwiseProgram::compile("std(b1)").unwrap();
    for x in [f32::INFINITY, f32::NEG_INFINITY] {
        assert!(var1.eval(&[x]).is_nan());
        assert!(std1.eval(&[x]).is_nan());
        assert!(var1.eval_f64(&[f64::from(x)]).is_nan());
        assert!(std1.eval_f64(&[f64::from(x)]).is_nan());
        let mut out = [0.0f32; 4];
        var1.eval_row(&[[x; 4]], &mut RowScratch::new(), &mut out);
        assert!(out.iter().all(|v| v.is_nan()));
        std1.eval_row(&[[x; 4]], &mut RowScratch::new(), &mut out);
        assert!(out.iter().all(|v| v.is_nan()));
    }

    let shr = PointwiseProgram::compile("b1 >> b2").unwrap();
    assert_eq!(shr.eval(&[-0.5, 32.0]), 0.0);
    assert_eq!(shr.eval_f64(&[-0.5, 32.0]), 0.0);
    assert_eq!(shr.eval(&[-1.0, 32.0]), -1.0);
    let mut out = [0.0f32; 4];
    shr.eval_row(
        &[[-0.5, -0.999_999_94, -1.0, -1.5], [32.0; 4]],
        &mut RowScratch::new(),
        &mut out,
    );
    assert_eq!(out, [0.0, 0.0, -1.0, -1.0]);
}

#[test]
fn atan2_scalar_row_and_eval_slices_parity_across_chunk_boundaries() {
    let cmp_prog = PointwiseProgram::compile("atan2(b1, b1) < 0.7853982").unwrap();
    let where_prog = PointwiseProgram::compile("where(atan2(b1, b1) < 0.7853982, 10, 20)").unwrap();
    let raw_prog = PointwiseProgram::compile("atan2(b1, b2)").unwrap();

    // Scalar f32 matches row f32 bit-for-bit on atan2(1.0, 1.0).
    let scalar_raw = raw_prog.eval(&[1.0_f32, 1.0_f32]);
    let mut row_raw = [0.0_f32; 4];
    raw_prog.eval_row(&[[1.0; 4], [1.0; 4]], &mut RowScratch::new(), &mut row_raw);
    assert_eq!(scalar_raw.to_bits(), row_raw[0].to_bits());

    // eval_f64 continues to use IEEE f64::atan2.
    assert_eq!(raw_prog.eval_f64(&[1.0, 1.0]), 1.0_f64.atan2(1.0));

    // eval / eval_row / eval_slices agree at lengths 63, 64, and 65 for comparisons and where().
    for prog in [&cmp_prog, &where_prog] {
        let expected = prog.eval(&[1.0_f32]);
        let mut scratch = RowScratch::<64>::new();
        for len in [63usize, 64, 65] {
            let band = vec![1.0_f32; len];
            let mut out = vec![0.0_f32; len];
            prog.eval_slices(&[&band[..]], &mut scratch, &mut out)
                .unwrap();
            assert!(
                out.iter().all(|&v| v == expected),
                "len={len}: expected all {expected}, got first={} last={}",
                out[0],
                out[len - 1]
            );
        }
    }
}

fn ulp_dist(a: f32, b: f32) -> u32 {
    let key = |x: f32| {
        let i = x.to_bits() as i32;
        if i < 0 { i32::MIN.wrapping_sub(i) } else { i }
    };
    key(a).abs_diff(key(b))
}

fn eval_row4(p: &PointwiseProgram, xs: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    p.eval_row(&[xs], &mut RowScratch::new(), &mut out);
    out
}

#[test]
fn constant_integer_pow_peephole_matches_scalar_bits() {
    let xs = [
        0.0,
        -0.0,
        1.5,
        -2.5,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        2.0_f32.powi(65),
        1e-20,
        -3.0,
        f32::MIN_POSITIVE / 4.0,
        7.0,
    ];
    for expr in [
        "b1 ** 2",
        "b1 ** 3",
        "b1 ** -2",
        "b1 ** 0",
        "b1 ** 16",
        "b1 ** -16",
    ] {
        let p = PointwiseProgram::compile(expr).unwrap();
        for chunk in xs.chunks(4) {
            let row = eval_row4(&p, [chunk[0], chunk[1], chunk[2], chunk[3]]);
            for (i, &x) in chunk.iter().enumerate() {
                let want = p.eval(&[x]);
                assert_eq!(row[i].to_bits(), want.to_bits(), "{expr} at {x:?}");
            }
        }
    }
    let n: f32 = 3.0;
    let p = PointwiseProgram::compile("b1 ** 3").unwrap();
    assert_eq!(p.eval(&[1.5]).to_bits(), eval_pow_f32(1.5, n).to_bits());
}

#[test]
fn tan_stays_within_4_ulp_at_regression_points() {
    for x in [90.32136_f32, 3.919_855_8] {
        let want = f64::from(x).tan() as f32;
        let got = fast_tan_f32(x);
        assert!(ulp_dist(got, want) <= 4, "tan({x}) = {got}, want {want}");
        let p = PointwiseProgram::compile("tan(b1)").unwrap();
        let row = eval_row4(&p, [x; 4]);
        assert!(ulp_dist(row[0], want) <= 4, "row tan({x}) = {}", row[0]);
    }
}

#[test]
fn branch_free_floor_is_bit_identical() {
    let b = 8_388_608.0_f32;
    let mut cases = vec![
        0.0,
        -0.0,
        0.3,
        -0.3,
        1.0,
        -1.0,
        0.999_999_94,
        -0.999_999_94,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        b,
        -b,
        f32::from_bits(b.to_bits() - 1),
        -f32::from_bits(b.to_bits() - 1),
        b + 1.0,
        f32::MAX,
        f32::MIN,
        2.5,
        -2.5,
    ];
    let mut s = 0x1234_5678_u32;
    for _ in 0..20_000 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        cases.push(f32::from_bits(s));
        cases.push((s >> 8) as f32 / 4096.0 - 2048.0);
    }
    for x in cases {
        let (got, want) = (floor_f32(x), x.floor());
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "floor({x:?}): {got:?} vs {want:?}"
        );
    }
    let p = PointwiseProgram::compile("floor(b1)").unwrap();
    let row = eval_row4(&p, [-0.0, f32::NAN, -0.5, f32::NEG_INFINITY]);
    assert_eq!(row[0].to_bits(), (-0.0_f32).to_bits());
    assert!(row[1].is_nan());
    assert_eq!(row[2], -1.0);
    assert_eq!(row[3], f32::NEG_INFINITY);
}

#[test]
fn pow_row_is_lane_independent_and_preserves_nodata() {
    let p_const = PointwiseProgram::compile("1 / (b1 ** 1 - b1)").unwrap();
    assert!(p_const.eval(&[6.0]).is_nan());
    assert!(eval_row4(&p_const, [6.0, 6.0, 6.0, 6.0])[0].is_nan());
    assert!(eval_row4(&p_const, [6.0, 6.0, 6.0, 0.0])[0].is_nan());

    let mut scratch = RowScratch::<4>::new();
    let p_dyn = PointwiseProgram::compile("1 / (b1 ** b2 - b1)").unwrap();
    for (b1, b2) in [
        ([6.0, 6.0, 6.0, 6.0], [1.0, 1.0, 1.0, 1.0]),
        ([6.0, 6.0, 6.0, 0.0], [1.0, 1.0, 1.0, 1.0]),
        ([6.0, 6.0, 6.0, 6.0], [1.0, 1.0, 1.0, 1.5]),
        ([6.0, 6.0, 6.0, f32::NAN], [1.0, 1.0, 1.0, 1.5]),
    ] {
        let mut out = [0.0_f32; 4];
        p_dyn.eval_row(&[b1, b2], &mut scratch, &mut out);
        assert!(
            out[0].is_nan(),
            "expected NaN in lane 0 for b1={b1:?}, b2={b2:?}, got {}",
            out[0]
        );
    }

    // Non-small-integer powers must not change lane 0 when neighboring lanes trigger
    // scalar fallbacks (zero, negative, NaN, Inf, overflow, or mixed small integer).
    let p_pow = PointwiseProgram::compile("b1 ** b2").unwrap();
    for exp in [0.5_f32, 1.5, 17.0] {
        let mut baseline = [0.0_f32; 4];
        p_pow.eval_row(&[[6.0; 4], [exp; 4]], &mut scratch, &mut baseline);
        let neighbor_cases = [
            ([6.0, 6.0, 6.0, 0.0], [exp, exp, exp, exp]),
            ([6.0, 6.0, 6.0, -2.0], [exp, exp, exp, exp]),
            ([6.0, 6.0, 6.0, f32::NAN], [exp, exp, exp, exp]),
            ([6.0, 6.0, 6.0, f32::INFINITY], [exp, exp, exp, exp]),
            ([6.0, 6.0, 6.0, 1e38], [exp, exp, exp, 2.5]),
            ([6.0, 6.0, 6.0, 6.0], [exp, exp, exp, 2.0]),
            ([6.0, 6.0, 6.0, 6.0], [exp, exp, exp, f32::NAN]),
        ];
        for (b1, b2) in neighbor_cases {
            let mut out = [0.0_f32; 4];
            p_pow.eval_row(&[b1, b2], &mut scratch, &mut out);
            assert_eq!(
                out[0].to_bits(),
                baseline[0].to_bits(),
                "lane 0 drifted for exp={exp}, b1={b1:?}, b2={b2:?}: {} vs {}",
                out[0],
                baseline[0]
            );
        }
    }
}

#[test]
fn tile_f32_literals_avoid_double_rounding() {
    // 16777217.000000001 rounds to 16777217.0 in f64, which would then round-to-even
    // down to 16777216.0f32 if converted via f64 instead of parsed directly as f32.
    let mut scratch = RowScratch::<4>::new();
    let cases = [
        ("16777217.000000001", 16_777_218.0_f32, false),
        ("-16777217.000000001", -16_777_218.0_f32, false),
        ("16777217.0", 16_777_216.0_f32, false),
        ("16777216.999999999", 16_777_216.0_f32, false),
        ("b1 + 16777217.000000001", 16_777_218.0_f32, true),
    ];
    for (expr, want, has_band) in cases {
        let p = PointwiseProgram::compile(expr).unwrap();
        let scalar = if has_band {
            p.eval(&[0.0])
        } else {
            p.eval(&[])
        };
        assert_eq!(
            scalar.to_bits(),
            want.to_bits(),
            "scalar {expr}: got {scalar:?}, want {want:?}"
        );
        let mut row = [0.0_f32; 4];
        if has_band {
            p.eval_row(&[[0.0; 4]], &mut scratch, &mut row);
        } else {
            p.eval_row(&[], &mut scratch, &mut row);
        }
        assert_eq!(
            row[0].to_bits(),
            want.to_bits(),
            "row {expr}: got {:?}, want {want:?}",
            row[0]
        );
    }
}

#[test]
fn power_of_two_bit_encoding_and_wire_constructors_exhaustively() {
    // Every normal binary32 power of two 2^k for k in -126..=127 matches `((k + 127) as u32) << 23`.
    for k in -126_i32..=127 {
        let bits = ((k + 127) as u32) << 23;
        assert_eq!(bits >> 31, 0, "sign bit for k={k}");
        assert_eq!((bits >> 23) & 0xff, (k + 127) as u32, "exponent for k={k}");
        assert_eq!(bits & 0x7f_ffff, 0, "fraction for k={k}");
        let f = f32::from_bits(bits);
        assert_eq!(f.to_bits(), 2.0_f32.powi(k).to_bits(), "2^{k} bits");

        // wire::Pow2 accepts exactly the 120 encodings 2^-20 ..= 2^99.
        let expected_valid = (-20..=99).contains(&k);
        let pow2 = crate::wire::Pow2::new(f);
        assert_eq!(pow2.is_some(), expected_valid, "Pow2::new(2^{k})");
        if let Some(p) = pow2 {
            assert_eq!(p.get().to_bits(), bits);
        }
        // Negative powers of two are always rejected.
        assert!(crate::wire::Pow2::new(-f).is_none());
    }

    // Special / non-power-of-two boundary floats are rejected by wire::Pow2.
    for bad in [
        0.0_f32,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
        f32::from_bits(0x3580_0000 - 1),
        f32::from_bits(0x3580_0000 + 1),
        1e30_f32,
        f32::from_bits(0x7149_f2ca),
    ] {
        assert!(
            crate::wire::Pow2::new(bad).is_none(),
            "expected None for {bad:?}"
        );
    }

    // wire::Arity accepts every u8 in 1..=16 and rejects all others.
    for n in 0u8..=255 {
        let arity = crate::wire::Arity::new(n);
        assert_eq!(arity.is_some(), (1..=16).contains(&n), "Arity::new({n})");
        if let Some(a) = arity {
            assert_eq!(a.get(), n);
        }
    }
}
