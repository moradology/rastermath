use super::*;

/// Evaluate every output over one pixel; a band with no value is `None`, and so is a
/// non-finite result. Also returns each output's source.
fn run(
    expr: &str,
    values: &[Option<f64>],
) -> Result<(Vec<Option<f64>>, Vec<String>), CompileError> {
    let program = NumexprProgram::compile(expr, values.len())?;
    let bands: Vec<f64> = values.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let out = program
        .outputs()
        .map(|o| Some(o.eval(&bands)).filter(|v| v.is_finite()))
        .collect();
    let sources = program.outputs().map(|o| o.source().to_string()).collect();
    Ok((out, sources))
}

fn parse(expr: &str, bands: usize) -> NumexprProgram {
    NumexprProgram::compile(expr, bands).unwrap()
}

#[test]
fn cloned_program_evaluates_identically() {
    let program = parse("b1 + b2; b1 * b2", 2);
    let cloned = program.clone();
    let bands = [3.0, 4.0];
    assert_eq!(cloned.eval_all(&bands), program.eval_all(&bands));
}

#[test]
fn large_modulo_and_arithmetic_nan_comparisons() {
    assert_eq!(run("b1%3", &[Some(1e16)]).unwrap().0, [Some(1.0)]);
    let expr = "where(sqrt(b1)>0,7,9);sqrt(b1)!=0";
    assert_eq!(run(expr, &[Some(-1.0)]).unwrap().0, [Some(9.0), Some(1.0)]);
    assert_eq!(run(expr, &[None]).unwrap().0, [None, None]);
    assert_eq!(
        run("where(b1>0,7,b2)", &[Some(1.0), None]).unwrap().0,
        [Some(7.0)]
    );
}

#[test]
fn band_math_matches_titiler() {
    // Values and descriptions titiler-pgstac returned for red=1060, nir=2386.
    let v = [Some(1060.0), Some(2386.0)];
    let (out, sources) = run("(b2-b1)/(b2+b1)", &v).unwrap();
    assert_eq!(out, [Some(0.3847939640162507)]);
    assert_eq!(sources, ["(b2-b1)/(b2+b1)"]);
    let (out, sources) = run("b1+b2; b2-b1", &v).unwrap();
    assert_eq!(out, [Some(3446.0), Some(1326.0)]);
    assert_eq!(sources, ["b1+b2", "b2-b1"]);
    assert_eq!(run("b1*2", &v).unwrap().0, [Some(2120.0)]);
}

#[test]
fn whole_numbers_as_numexpr_types_them() {
    // Read from numexpr itself, over uint16 bands.
    let kind = |e: &str| parse(e, 2).kind();
    for e in [
        "b1*2",
        "b1+b2;b2-b1",
        "-b1",
        "b1%3",
        "b1//2",
        "b1**2",
        "where(b1>5,b1,0)",
        "where(b1>1.5,b1,0)",
        "b1&3",
        "b1>5;b1*2",
    ] {
        assert_eq!(kind(e), Kind::Whole, "{e}");
    }
    for e in [
        "b1/1",
        "abs(b1)",
        "b1*2.0",
        "b1*1e1",
        ".5*b1",
        "minimum(b1,b2)",
        "b1*2;b1/2",
        "where(b1>5,b1,0.5)",
    ] {
        assert_eq!(kind(e), Kind::Double, "{e}");
    }
    for e in ["b1>5", "(b1>5)&(b2<3)", "~(b1>5);b2==1"] {
        assert_eq!(kind(e), Kind::Bool, "{e}");
    }
}

#[test]
fn precedence_functions_and_numbers() {
    let v = [Some(2.0), Some(3.0), Some(4.0)];
    let one = |e: &str| run(e, &v).unwrap().0[0].unwrap();
    assert_eq!(one("b1 + b2 * b3"), 14.0);
    assert_eq!(one("-b1 ** 2"), -4.0);
    assert_eq!(one("b1 ** b2 ** 2"), 512.0);
    assert_eq!(one("(b1 + b2) * -b3"), -20.0);
    assert_eq!(one("sqrt(b3) + abs(-b1) + 1e1 + .5"), 14.5);
    assert_eq!(one("b3 % b2"), 1.0);
    // As numexpr: the sign of the divisor.
    assert_eq!(one("(-b2) % b3"), 1.0);
    assert_eq!(one("b2 % (-b3)"), -1.0);
    // b10 is not b1 followed by a zero.
    let err = run("b10", &v).unwrap_err();
    assert_eq!(err.message(), "Invalid band/asset name 'b10'");
    assert_eq!(*err.kind(), CompileErrorKind::UnknownIdentifier);
    assert_eq!(err.span(), Some(0..3));
}

#[test]
fn numexpr_beyond_arithmetic() {
    // Values titiler-pgstac returned for a pixel of 77, 81 (visual_b1, visual_b2).
    let v = [Some(77.0), Some(81.0)];
    let one = |e: &str| run(e, &v).unwrap().0[0].unwrap();
    assert_eq!(one("b1>=b2"), 0.0);
    assert_eq!(one("b1!=b2"), 1.0);
    assert_eq!(one("~(b1>100)"), 1.0);
    assert_eq!(one("(b1>1)&(b2<9000)"), 1.0);
    assert_eq!(one("b1//7"), 11.0);
    assert_eq!(one("round(b1/7)"), 11.0);
    assert_eq!(one("log1p(b1)"), 4.356708826689592);
    assert_eq!(one("where(b1>b2,b1,b2)"), 81.0);
    assert_eq!(one("arctan2(b1,b2)"), 0.7600871142546);
    assert_eq!(one("minimum(b1,b2)"), 77.0);
    assert_eq!(one("fmod(b1,7)"), 0.0);
    assert_eq!(one("B1+B2"), 158.0);
    assert_eq!(one("ones_like(b1)"), 1.0);
    // Bits over whole numbers, as numexpr's integers.
    assert_eq!(one("b1&b2"), f64::from(77 & 81));
    assert_eq!(one("b1|b2"), f64::from(77 | 81));
    assert_eq!(one("~b1"), -78.0);
    // numpy rounds a half to the even neighbour.
    assert_eq!(one("round(2.5)+b1*0"), 2.0);
    // A comparison binds looser than `|`, so this is `b1 > (100|b2) > 5`: a chain, which
    // numexpr fails on too.
    assert!(run("b1>100|b2>5", &v).is_err());
    assert!(run("b1<b2<3", &v).is_err());
    assert_eq!(one("(b1>100)|(b2>5)"), 1.0);
    let err = run("where(b1,b2)", &v).unwrap_err();
    assert_eq!(
        *err.kind(),
        CompileErrorKind::Arity {
            expected: 3,
            got: 2
        }
    );
    assert!(err.message().contains("takes 3 arguments"), "{err}");
    assert_eq!(err.span(), Some(0..5));
    let err = run("minimum(b1)", &v).unwrap_err();
    assert!(err.message().contains("takes 2 arguments"), "{err}");
    let err = run("f(b1,b2,b1,b2)", &v).unwrap_err();
    assert_eq!(*err.kind(), CompileErrorKind::UnknownFunction);
    // Bit shifts over whole numbers (`<<` and `>>`), with precedence between `&` and `+`.
    assert_eq!(one("b1<<2"), f64::from(77 << 2));
    assert_eq!(one("b1>>2"), f64::from(77 >> 2));
    assert_eq!(one("b1<<0"), 77.0);
    assert_eq!(one("b1<<2>>1"), f64::from((77 << 2) >> 1));
    assert_eq!(one("1+2<<1"), 6.0);
    assert_eq!(one("b1&(3<<2)"), f64::from(77 & (3 << 2)));
    assert_eq!(one("b1&3<<2"), f64::from(77 & (3 << 2)));
    assert_eq!(one("b1<<1<1000"), 1.0);
    assert_eq!(one("b1<1<<7"), 1.0);
    assert_eq!(one("b1<<1<=154"), 1.0);
    assert_eq!(one("~(b1<<1)"), f64::from(!(77 << 1)));
    assert_eq!(one("(b1>0)<<1"), 2.0);
    assert_eq!(one("b1<<64"), 0.0);
    assert_eq!(one("b1>>64"), 0.0);
    assert_eq!(one("(-b1)>>64"), -1.0);
    // Negative / fractional shift count produces NaN -> 0.0 via nan_to_num when all bands are present.
    assert_eq!(one("b1<<(-1)"), 0.0);
    assert_eq!(one("b1<<1.5"), 0.0);
    assert!(NumexprProgram::compile("b1<<2", 2).unwrap().kind() == Kind::Whole);
    assert_eq!(
        NumexprProgram::compile("(b1>0)<<1", 2).unwrap().kind(),
        Kind::Whole
    );
    assert!(
        !NumexprProgram::compile("b1<<2", 2)
            .unwrap()
            .arithmetic_only()
    );
    // Functional bitwise aliases, bit(x, k), and in(x, v1..v16) QA helpers.
    let qa = [Some(21824.0), Some(21832.0), Some(9.0)];
    let one_qa = |e: &str| run(e, &qa).unwrap().0[0];
    assert_eq!(one_qa("bitand(b1, 24) == 0"), Some(1.0));
    assert_eq!(one_qa("bitand(b2, 24) == 0"), Some(0.0));
    assert_eq!(one_qa("bitor(8, 4)"), Some(12.0));
    assert_eq!(one_qa("xor(10, 12)"), Some(6.0));
    assert_eq!(one_qa("bitxor(b1, b2)"), Some(f64::from(21824 ^ 21832)));
    assert_eq!(one_qa("bitnot(8)"), Some(-9.0));
    assert_eq!(one_qa("shl(3, 4)"), Some(48.0));
    assert_eq!(one_qa("shr(b1, 8) & 3"), Some(1.0));
    assert_eq!(one_qa("~bit(b1, 3)"), Some(1.0));
    assert_eq!(one_qa("~bit(b2, 3)"), Some(0.0));
    assert_eq!(one_qa("in(b3, 1, 2, 3, 8, 9, 10)"), Some(1.0));
    assert_eq!(one_qa("~in(b3, 3, 8, 9, 10)"), Some(0.0));
    assert_eq!(
        one_qa("in(b3, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17)"),
        Some(0.0)
    );
    assert_eq!(
        NumexprProgram::compile("bit(b1, 3)", 2).unwrap().kind(),
        Kind::Bool
    );
    assert_eq!(
        NumexprProgram::compile("in(b1, 3, 8, 9)", 2)
            .unwrap()
            .kind(),
        Kind::Bool
    );
    assert_eq!(
        NumexprProgram::compile("bitand(b1, 24)", 2).unwrap().kind(),
        Kind::Whole
    );
    assert_eq!(
        NumexprProgram::compile("bitnot(b1)", 2).unwrap().kind(),
        Kind::Whole
    );
    // A band with no value is no value through all of it.
    assert_eq!(
        run("where(b1>0,1,0);~(b1>0)", &[None, Some(1.0)])
            .unwrap()
            .0,
        [None, None]
    );
    // Who reads what: plain arithmetic, or more.
    assert!(
        NumexprProgram::compile("(b2-b1)/(b2+b1)*sqrt(b1)", 2)
            .unwrap()
            .arithmetic_only()
    );
    for e in [
        "b1>1",
        "b1//2",
        "~b1",
        "where(b1>1,b1,0)",
        "log1p(b1)",
        "b1&b2",
        "minimum(b1,b2)",
    ] {
        assert!(
            !NumexprProgram::compile(e, 2).unwrap().arithmetic_only(),
            "{e}"
        );
    }
    assert_eq!(run("B1+b2", &v).unwrap().1, ["B1+b2"]);
}

#[test]
fn empty_bands_and_bad_input() {
    // A band with no value empties the results that use it, and only those.
    let (out, _) = run("b1+b2;b2*2", &[None, Some(3.0)]).unwrap();
    assert_eq!(out, [None, Some(6.0)]);
    // Arithmetic with no answer is a number all the same, as numpy's nan_to_num makes it.
    assert_eq!(
        run("b1/b2", &[Some(1.0), Some(0.0)]).unwrap().0,
        [Some(f64::MAX)]
    );
    assert_eq!(
        run("-b1/b2;b2/b2;sqrt(b2-b1)", &[Some(1.0), Some(0.0)])
            .unwrap()
            .0,
        [Some(f64::MIN), Some(0.0), Some(0.0)]
    );
    // Not where a band it reads has no value, whatever the other bands hold.
    assert_eq!(
        run("b1/b2;b3/b3", &[None, Some(0.0), Some(0.0)]).unwrap().0,
        [None, Some(0.0)]
    );
    // Unselected where() branches with missing/NaN bands must not contaminate non-finite
    // arithmetic results from the selected branch, while selected missing branches still yield NaN.
    assert_eq!(
        run(
            "where(b1>0, 1/0, b2); where(b1>0, -1/0, b2); where(b1>0, sqrt(-1), b2)",
            &[Some(1.0), None]
        )
        .unwrap()
        .0,
        [Some(f64::MAX), Some(f64::MIN), Some(0.0)]
    );
    assert_eq!(
        run(
            "where(b1>0, b2, 1/0); where(b1>0, b2, sqrt(-1))",
            &[Some(0.0), None]
        )
        .unwrap()
        .0,
        [Some(f64::MAX), Some(0.0)]
    );
    assert_eq!(
        run(
            "where(b1>0, b2, 1/0); where(b1>0, 1/0 + b2, 7)",
            &[Some(1.0), None]
        )
        .unwrap()
        .0,
        [None, None]
    );
    assert_eq!(
        run("where(b1>0, 1/0, b2)", &[Some(0.0), None]).unwrap().0,
        [None]
    );
    assert_eq!(
        run("where(b1>0, 1/0, b2)", &[None, Some(5.0)]).unwrap().0,
        [None]
    );
    assert_eq!(
        run("where(isnan(b2), 1/0, 7)", &[Some(1.0), None])
            .unwrap()
            .0,
        [Some(f64::MAX)]
    );
    // Missing candidates in `in(x, ...)` do not match (matching tile VM `Op::In`),
    // while a missing needle `x` still propagates nodata.
    assert_eq!(
        run("in(b1, b2); 1 / in(b1, b2); in(b2, b1)", &[Some(1.0), None])
            .unwrap()
            .0,
        [Some(0.0), Some(f64::MAX), None]
    );
    // Absent band in a shorter slice behaves identically to NaN in unselected vs selected branch.
    let prog = NumexprProgram::compile("where(b1>0, 1/0, b2)", 2).unwrap();
    assert_eq!(prog.output(0).unwrap().eval(&[1.0]), f64::MAX);
    assert!(prog.output(0).unwrap().eval(&[0.0]).is_nan());
    let err = run("nir-red", &[Some(1.0)]).unwrap_err();
    assert_eq!(err.message(), "Invalid band/asset name 'nir'");
    assert_eq!(err.span(), Some(0..3));
    // Spans point into the whole expression, past earlier parts.
    let err = run("b1; b1 + red", &[Some(1.0)]).unwrap_err();
    assert_eq!(err.span(), Some(9..12));
    let err = run("b1; (b1", &[Some(1.0)]).unwrap_err();
    assert_eq!(*err.kind(), CompileErrorKind::Syntax);
    assert_eq!(err.span(), Some(7..7));
    assert!(run("b1 +", &[Some(1.0)]).is_err());
    assert!(run("(b1", &[Some(1.0)]).is_err());
    assert!(run("b1 b1", &[Some(1.0)]).is_err());
    assert!(run("where(b1)", &[Some(1.0)]).is_err());
    assert_eq!(
        *run(";", &[Some(1.0)]).unwrap_err().kind(),
        CompileErrorKind::Syntax
    );
    let many = ["b1"; MAX_RESULTS + 1].join(";");
    assert!(matches!(
        run(&many, &[Some(1.0)]).unwrap_err().kind(),
        CompileErrorKind::LimitExceeded {
            what: Limit::Results,
            ..
        }
    ));
    let long = "b1+".repeat(MAX_EXPRESSION_BYTES / 3) + "b1";
    assert!(matches!(
        run(&long, &[Some(1.0)]).unwrap_err().kind(),
        CompileErrorKind::LimitExceeded {
            what: Limit::SourceBytes,
            ..
        }
    ));
}

#[test]
fn round_uses_ties_to_even() {
    for (input, expected) in [
        (-2.5, -2.0),
        (-1.5, -2.0),
        (0.5, 0.0),
        (1.5, 2.0),
        (2.5, 2.0),
    ] {
        let (out, _) = run("round(b1)", &[Some(input)]).unwrap();
        assert_eq!(
            out,
            vec![Some(expected)],
            "numexpr round({input}) expected {expected}"
        );
    }
}

#[test]
fn logical_not_over_predicates_and_boolean_where() {
    // `~` over isnan/isfinite/isinf and boolean where() must be logical NOT,
    // matching the tile VM instead of returning bitwise integer NOT (!1 = -2, !0 = -1).
    let valid = [Some(5.0), Some(2.0)];
    let one_valid = |e: &str| run(e, &valid).unwrap().0[0];
    assert_eq!(one_valid("where(~isfinite(b1),0,b1)"), Some(5.0));
    assert_eq!(one_valid("~isnan(b1)"), Some(1.0));
    assert_eq!(one_valid("~(b1>3)"), Some(0.0));
    assert_eq!(one_valid("~isfinite(b1)"), Some(0.0));
    assert_eq!(one_valid("~isinf(b1)"), Some(1.0));
    assert_eq!(one_valid("~~isfinite(b1)"), Some(1.0));
    assert_eq!(one_valid("~(isnan(b1)|isinf(b1))"), Some(1.0));
    assert_eq!(one_valid("~(isfinite(b1)&(b1>3))"), Some(0.0));
    assert_eq!(one_valid("~where(b1>3,isfinite(b2),isnan(b2))"), Some(0.0));
    assert_eq!(one_valid("~where(b1>10,isfinite(b2),isnan(b2))"), Some(1.0));
    // Numeric `where` remains bitwise NOT.
    assert_eq!(one_valid("~where(b1>3,b1,b2)"), Some(-6.0));
    assert_eq!(one_valid("~where(b1>3,isfinite(b2),0)"), Some(-2.0));

    // NaN (missing) band: predicates still return finite 0/1 and `~` inverts logically.
    let missing = [None, Some(2.0)];
    let one_missing = |e: &str| run(e, &missing).unwrap().0[0];
    assert_eq!(one_missing("where(~isfinite(b1),0,b1)"), Some(0.0));
    assert_eq!(one_missing("~isnan(b1)"), Some(0.0));
    assert_eq!(one_missing("~isfinite(b1)"), Some(1.0));
    assert_eq!(one_missing("~isinf(b1)"), Some(1.0));

    // Non-finite (+/-inf) band evaluated directly via Program::eval.
    let prog = parse(
        "~isfinite(b1);~isnan(b1);~isinf(b1);where(~isfinite(b1),0,b1)",
        1,
    );
    let out: Vec<Output<'_>> = prog.outputs().collect();
    assert_eq!(out[0].eval(&[f64::INFINITY]), 1.0);
    assert_eq!(out[1].eval(&[f64::INFINITY]), 1.0);
    assert_eq!(out[2].eval(&[f64::INFINITY]), 0.0);
    assert_eq!(out[3].eval(&[f64::NEG_INFINITY]), 0.0);

    // Predicates and boolean `where` have Kind::Bool.
    for e in [
        "isfinite(b1)",
        "isnan(b1)",
        "isinf(b1)",
        "~isnan(b1)",
        "~isfinite(b1)",
        "~isinf(b1)",
        "where(b1>0,isfinite(b1),isnan(b2))",
        "~where(b1>0,isfinite(b1),isnan(b2))",
    ] {
        assert_eq!(
            NumexprProgram::compile(e, 2).unwrap().kind(),
            Kind::Bool,
            "{e}"
        );
    }
}

#[test]
fn case_insensitive_functions_preserve_sources() {
    let v = [Some(16.0), Some(81.0)];
    let (out, sources) = run("sQrT(B1);MINIMUM(b1, b2);WhErE(B1 < B2, B1, B2)", &v).unwrap();
    assert_eq!(out, [Some(4.0), Some(16.0), Some(16.0)]);
    assert_eq!(
        sources,
        ["sQrT(B1)", "MINIMUM(b1, b2)", "WhErE(B1 < B2, B1, B2)"]
    );

    let prog = parse("sQrT(B1);MINIMUM(b1, b2)", 2);
    assert_eq!(prog.outputs().len(), 2);
    let srcs: Vec<&str> = prog.outputs().map(|o| o.source()).collect();
    assert_eq!(srcs, ["sQrT(B1)", "MINIMUM(b1, b2)"]);
    assert_eq!(prog.kind(), Kind::Double);

    // Mixed-case predicates and logical NOT resolve identically to lowercase.
    assert_eq!(
        run("~ISNAN(B1);ISFINITE(b1)", &v).unwrap().0,
        [Some(1.0), Some(1.0)]
    );
    assert_eq!(
        NumexprProgram::compile("~ISNAN(B1)", 2).unwrap().kind(),
        Kind::Bool
    );

    // Mixed-case spatial operators are still rejected with the spatial diagnostic.
    let err = run("FOCAL_MAX(b1, 2)", &v).unwrap_err();
    assert_eq!(
        *err.kind(),
        CompileErrorKind::SpatialNotAllowed { op: "focal_max" }
    );
    assert_eq!(err.span(), Some(0..9));
    assert!(err.message().contains("spatial operator"), "{err}");
    assert_eq!(
        *run("Grad(B1)", &v).unwrap_err().kind(),
        CompileErrorKind::SpatialNotAllowed { op: "grad" }
    );
}

#[test]
fn indexing_and_batch_eval_helpers() {
    let prog = NumexprProgram::compile("b1 + b2; b1 * b2; b1 > b2", 2).unwrap();
    assert_eq!(prog.len(), 3);
    assert!(!prog.is_empty());
    assert_eq!(prog.output(0).unwrap().source(), "b1 + b2");
    assert_eq!(prog.output(1).unwrap().source(), "b1 * b2");
    assert_eq!(prog.output(2).unwrap().kind(), Kind::Bool);
    assert!(prog.output(3).is_none());

    assert_eq!(prog.eval_all(&[3.0, 4.0]), vec![7.0, 12.0, 0.0]);
    let mut buf = [0.0f64; 3];
    prog.eval_all_into(&[5.0, 2.0], &mut buf);
    assert_eq!(buf, [7.0, 10.0, 1.0]);
}

#[test]
fn chained_64bit_shifts_and_bitwise_intermediates_preserve_bits_above_2_53() {
    let eval1 = |expr: &str, b1: f64| NumexprProgram::compile(expr, 1).unwrap().eval_all(&[b1])[0];
    // Regression cases from #36.
    assert_eq!(eval1("(b1 << 54) >> 54", 1.0), 1.0);
    assert_eq!(eval1("(b1 << 63) >> 63", 1.0), -1.0);
    // Low bits survive alongside bits > 2^53 (which f64 cannot represent simultaneously).
    assert_eq!(eval1("((b1 << 54) | 1) & 1", 1.0), 1.0);
    assert_eq!(eval1("((b1 << 54) | 1) >> 54", 1.0), 1.0);
    assert_eq!(eval1("xor((b1 << 54) | 5, 1) & 7", 1.0), 4.0);
    // Unary bitwise NOT, unary negation, bit(), and where() preserve i64 intermediates.
    assert_eq!(eval1("(~((b1 << 54) | 1)) >> 54", 1.0), -2.0);
    assert_eq!(eval1("(-(b1 << 54)) >> 54", 1.0), -1.0);
    assert_eq!(eval1("bit((b1 << 54) | 8, 3)", 1.0), 1.0);
    assert_eq!(eval1("bit((b1 << 54) | 8, 2)", 1.0), 0.0);
    assert_eq!(eval1("where(b1 > 0, b1 << 54, 0) >> 54", 1.0), 1.0);
    // Missing/NaN bands still propagate as NaN (not 0.0), and unselected where branches do not.
    let prog_nodata = NumexprProgram::compile("(b1 << 54) >> b2", 2).unwrap();
    assert!(prog_nodata.eval_all(&[f64::NAN, 54.0])[0].is_nan());
    assert!(prog_nodata.eval_all(&[1.0, f64::NAN])[0].is_nan());
    let prog_where = NumexprProgram::compile("where(b1 > 0, b1 << 54, b2) >> 54", 2).unwrap();
    assert_eq!(prog_where.eval_all(&[1.0, f64::NAN]), vec![1.0]);
}

/// Independent oracle for the kind of `lhs ** rhs` over whole-number bands: `rhs_const` is
/// the exponent's value when it is a constant integer, `None` when it is dynamic.
fn expected_pow_kind(lhs: Kind, rhs: Kind, rhs_const: Option<i64>) -> Kind {
    match (lhs, rhs) {
        (Kind::Double, _) | (_, Kind::Double) => Kind::Double,
        (_, Kind::Bool) => Kind::Whole,
        _ => match rhs_const {
            Some(v) if v >= 0 => Kind::Whole,
            _ => Kind::Double,
        },
    }
}

#[test]
fn negative_and_dynamic_integer_powers_are_doubles() {
    use Kind::{Bool, Double, Whole};
    // (expr, lhs kind, rhs kind, rhs constant value)
    let cases: &[(&str, Kind, Kind, Option<i64>)] = &[
        ("b1 ** 0", Whole, Whole, Some(0)),
        ("b1 ** 1", Whole, Whole, Some(1)),
        ("b1 ** 2", Whole, Whole, Some(2)),
        ("b1 ** +3", Whole, Whole, Some(3)),
        ("b1 ** (-(-2))", Whole, Whole, Some(2)),
        ("b1 ** --2", Whole, Whole, Some(2)),
        ("b1 ** (3 - 1)", Whole, Whole, Some(2)),
        ("b1 ** -1", Whole, Whole, Some(-1)),
        ("b1 ** -2", Whole, Whole, Some(-2)),
        ("b1 ** (-1)", Whole, Whole, Some(-1)),
        ("b1 ** (0 - 1)", Whole, Whole, Some(-1)),
        ("b1 ** (1 - 3)", Whole, Whole, Some(-2)),
        ("b1 ** b2", Whole, Whole, None),
        ("b1 ** (b2 - 1)", Whole, Whole, None),
        ("b1 ** -b2", Whole, Whole, None),
        ("b1 ** 2.0", Whole, Double, None),
        ("b1 ** 0.5", Whole, Double, None),
        ("b1 ** (b2 > 0)", Whole, Bool, None),
        ("(b1 > 0) ** 2", Bool, Whole, Some(2)),
        ("(b1 > 0) ** -1", Bool, Whole, Some(-1)),
        ("2 ** 3", Whole, Whole, Some(3)),
        ("2 ** -1", Whole, Whole, Some(-1)),
        ("sqrt(b1) ** 2", Double, Whole, Some(2)),
        ("sqrt(b1) ** -1", Double, Whole, Some(-1)),
        // Intermediate arithmetic leaving [-2^53, 2^53] must not overflow or
        // disagree with runtime f64 rounding (which turns 2^53 + 1 into 2^53).
        (
            "b1 ** -(-4398046511104 * 4398046511104 * 8796093022208)",
            Whole,
            Whole,
            None,
        ),
        (
            "b1 ** (9007199254740992 + 1 - 9007199254740992 - 1)",
            Whole,
            Whole,
            None,
        ),
    ];
    for &(e, lk, rk, c) in cases {
        assert_eq!(parse(e, 2).kind(), expected_pow_kind(lk, rk, c), "{e}");
    }
    // Promotion carries through enclosing expressions.
    for e in [
        "(b1 ** -1) + 1",
        "where(b1 > 0, b1 ** -1, 0)",
        "b1 ** b2 * 2",
        "b1 * 2; b1 ** -1",
    ] {
        assert_eq!(parse(e, 2).kind(), Double, "{e}");
    }
    assert_eq!(parse("where(b1 > 0, b1 ** 2, 0)", 2).kind(), Whole);

    // Values against an independent f64 oracle.
    let eval = |e: &str, b: [f64; 2]| parse(e, 2).output(0).unwrap().eval(&b);
    for (e, want) in [
        ("b1 ** -1", 0.5),
        ("b1 ** -2", 0.25),
        ("b1 ** 3", 8.0),
        ("b1 ** (0 - 1)", 0.5),
        ("b1 ** (-(-2))", 4.0),
        ("(b1 ** -1) + 1", 1.5),
        ("where(b1 > 0, b1 ** -1, 0)", 0.5),
        ("b1 ** (9007199254740992 + 1 - 9007199254740992 - 1)", 0.5),
    ] {
        assert_eq!(eval(e, [2.0, 0.0]), want, "{e}");
    }
    for b2 in [-2_i32, -1, 0, 1, 2] {
        assert_eq!(
            eval("b1 ** b2", [2.0, f64::from(b2)]),
            2f64.powi(b2),
            "b2={b2}"
        );
    }
}

#[test]
fn i64_comparisons_and_in_preserve_precision_above_2_to_53() {
    let eval1 = |e: &str, b1: f64| parse(e, 1).output(0).unwrap().eval(&[b1]);
    let eval2 = |e: &str, b: [f64; 2]| parse(e, 2).output(0).unwrap().eval(&b);

    // 2^54 + 1 vs 2^54: both round to 18014398509481984.0 in f64, so exact i64
    // comparison is required for all relational operators and `in(...)`.
    for (e, want) in [
        ("((b1 << 54) | 1) == (b1 << 54)", 0.0),
        ("((b1 << 54) | 1) != (b1 << 54)", 1.0),
        ("((b1 << 54) | 1) > (b1 << 54)", 1.0),
        ("((b1 << 54) | 1) >= (b1 << 54)", 1.0),
        ("((b1 << 54) | 1) < (b1 << 54)", 0.0),
        ("((b1 << 54) | 1) <= (b1 << 54)", 0.0),
        // Constant-folded shift on the right-hand side (`Node::Int`).
        ("((b1 << 54) | 1) == (1 << 54)", 0.0),
        ("((b1 << 54) | 1) > (1 << 54)", 1.0),
        ("(b1 << 54) == (1 << 54)", 1.0),
        // Exact i64 vs f64 comparison (both operand orders).
        ("((b1 << 54) | 1) == 18014398509481984.0", 0.0),
        ("((b1 << 54) | 1) > 18014398509481984.0", 1.0),
        ("18014398509481984.0 < ((b1 << 54) | 1)", 1.0),
        ("18014398509481984.0 == ((b1 << 54) | 1)", 0.0),
        ("(b1 << 54) == 18014398509481984.0", 1.0),
        // Bitwise NOT, unary negation, and `where` preserve exact i64.
        ("~((b1 << 54) | 1) == ~(b1 << 54)", 0.0),
        ("~((b1 << 54) | 1) < ~(b1 << 54)", 1.0),
        ("-((b1 << 54) | 1) == -(b1 << 54)", 0.0),
        ("-((b1 << 54) | 1) < -(b1 << 54)", 1.0),
        ("where(b1 > 0, (b1 << 54) | 1, 0) == (b1 << 54)", 0.0),
        ("where(b1 > 0, (b1 << 54) | 1, 0) > (b1 << 54)", 1.0),
        // `in(...)` membership above 2^53.
        ("in((b1 << 54) | 1, b1 << 54, (b1 << 54) | 2)", 0.0),
        ("in((b1 << 54) | 1, b1 << 54, (b1 << 54) | 1)", 1.0),
        ("in((b1 << 54) | 1, 18014398509481984.0)", 0.0),
        ("in(b1 << 54, 18014398509481984.0)", 1.0),
    ] {
        assert_eq!(eval1(e, 1.0), want, "{e}");
    }

    // Mixed i64 / f64 boundary cases: fractions, -0.0, +/-Inf, +/-2^63, and NaN.
    for (e, b, want) in [
        ("(b1 << 0) == -0.0", [0.0, 0.0], 1.0),
        ("(b1 << 0) < 0.5", [0.0, 0.0], 1.0),
        ("(b1 << 0) > -0.5", [0.0, 0.0], 1.0),
        ("(-b1 << 0) < -0.5", [1.0, 0.0], 1.0),
        ("(-b1 << 0) > -1.5", [1.0, 0.0], 1.0),
        ("(b1 << 62) < b2", [1.0, f64::INFINITY], 1.0),
        ("(b1 << 62) > b2", [1.0, f64::NEG_INFINITY], 1.0),
        ("(b1 << 62) < 1e20", [1.0, 0.0], 1.0),
        ("(b1 << 62) > -1e20", [1.0, 0.0], 1.0),
        ("(b1 << 63) == -9223372036854775808.0", [1.0, 0.0], 1.0),
        ("-(b1 << 63) == 9223372036854775808.0", [1.0, 0.0], 1.0),
    ] {
        assert_eq!(eval2(e, b), want, "{e} with {b:?}");
    }

    // Missing/NaN propagation still matches existing semantics.
    assert!(eval2("((b1 << 54) | 1) == b2", [1.0, f64::NAN]).is_nan());
    assert!(eval2("in(b2, b1 << 54, (b1 << 54) | 1)", [1.0, f64::NAN]).is_nan());
    assert_eq!(
        eval2("in((b1 << 54) | 1, b2, b1 << 54)", [1.0, f64::NAN]),
        0.0
    );

    // Numexpr literals remain f64 (16777217.000000001 -> 16777217.0f64).
    assert_eq!(eval1("16777217.000000001", 0.0), 16_777_217.0_f64);
}

#[test]
fn constant_shift_arithmetic_stays_exact_until_band_promotion() {
    for (expr, expected) in [
        ("(1 << (63 // 1)) + b1", 2_f64.powi(63)),
        ("(1 << (64 % 65)) + b1", 2_f64.powi(64)),
        ("((1 << 53) + 1 - (1 << 53)) + b1", 1.),
        ("(((1 << 63) + 0) >> 63) + b1", 1.),
        ("((1 << 63) >> 63) + b1", 1.),
        ("(((1 << 100) - 1) >> 99) + b1", 1.),
        ("((1 << 100) * 3 + 7) % 16 + b1", 7.),
        ("((1 << 90) ** 2 >> 180) + b1", 1.),
        ("shr(shl(3, 200) + shl(1, 201), 200) + b1", 5.),
        ("(((-3 << 1000000) + 0) >> 1000001) + b1", -2.),
        ("(((3 << 300) // -6) >> 299) + b1", -1.),
        ("(((3 << 300) % -6) + 1) + b1", 1.),
        ("((1 << 127) >> 127) + b1", 1.),
        ("(((-1 << 127) // -1) >> 127) + b1", 1.),
        ("((-1 << 127) % -1) + b1", 0.),
        ("((1 << 1024) >> 1024) + b1", 1.),
        ("(1 << 1024) + b1", f64::MAX),
        ("(1 << (65 + (-5 // 3))) + b1", 2_f64.powi(63)),
        ("(1 << (65 + (5 // -3))) + b1", 2_f64.powi(63)),
        ("(1 << (62 + (-5 // -3))) + b1", 2_f64.powi(63)),
        ("(1 << (62 + (-5 % 3))) + b1", 2_f64.powi(63)),
        ("(1 << (64 + (5 % -3))) + b1", 2_f64.powi(63)),
        ("(1 << (65 + (-5 % -3))) + b1", 2_f64.powi(63)),
        ("(1 << (63 + (6 % -3))) + b1", 2_f64.powi(63)),
    ] {
        let program = parse(expr, 1);
        assert_eq!(program.eval_all(&[0.]), [expected], "{expr}");
        assert!(!program.arithmetic_only());
    }
}

#[test]
fn computed_shift_counts_above_signed_i64() {
    for n in 63..=100 {
        for count in [format!("{} // 3", 3 * n + 2), format!("{} % 101", n + 101)] {
            let expr = format!("(1 << ({count})) + b1");
            assert_eq!(parse(&expr, 1).eval_all(&[0.]), [2_f64.powi(n)], "{expr}");
        }
    }
}

#[test]
fn invalid_or_unrepresentable_shift_constants_decline_folding() {
    for expr in [
        "1 << (63 // 0)",
        "1 << (63 % 0)",
        "1 << (1 // -2)",
        "1 << (1 % -2)",
        "1 << (1 << 100)",
        "(1 << 200) + 1",
        "((1 << 126) + 1) * 3",
        "(3 ** 100) << 1",
        "((1 << 126) + 1) + (1 << 126)",
        "(1 << 63.0)",
        "b1 << 63",
    ] {
        let ast = parse_expr(expr, ExprDialect::PointF64.parse_options()).unwrap();
        assert!(constant::shifted(&ast).is_none(), "{expr}");
        assert!(parse(expr, 1).eval_all(&[1.])[0].is_finite(), "{expr}");
    }
    // Integer zero division still yields zero at runtime.
    for expr in ["1 << (63 // 0)", "1 << (63 % 0)"] {
        assert_eq!(parse(expr, 1).eval_all(&[0.]), [1.]);
    }
}

#[test]
fn boolean_arithmetic_preserves_kind_and_truth_table() {
    let p = parse(
        "(b1>0)+(b2>0); (b1>0)*(b2>0); ~((b1>0)+(b2>0)); ~((b1>0)*(b2>0))",
        2,
    );
    assert!(p.outputs().all(|o| o.kind() == Kind::Bool));
    for (x, y, sum, product) in [
        (0., 0., 0., 0.),
        (0., 1., 1., 0.),
        (1., 0., 1., 0.),
        (1., 1., 1., 1.),
    ] {
        assert_eq!(p.eval_all(&[x, y]), [sum, product, 1. - sum, 1. - product]);
    }
    assert_eq!(
        parse(
            "((b1>0)+(b2>0))/1; ((b1>0)+(b2>0))>1; (b1>0)+1; (b1>0)-(b2>0)",
            2
        )
        .eval_all(&[1., 1.]),
        [1., 0., 2., 0.]
    );
    let literals = parse("(1>0)+(2>0); (1>0)*(2>0); ~((1>0)+(2>0))", 0);
    assert_eq!(literals.eval_all(&[]), [2., 1., -3.]);
    assert!(literals.outputs().all(|o| o.kind() == Kind::Whole));

    let mixed = parse("(b1>0) + (1>0)", 1);
    assert!(mixed.outputs().all(|o| o.kind() == Kind::Bool));
    assert_eq!(mixed.eval_all(&[1.]), [1.]);
}

#[test]
fn large_inverse_hyperbolics() {
    let p = parse(
        "arcsinh(b1); arcsinh(-b1); arccosh(b1); arcsinh(1e308); arccosh(1e308)",
        1,
    );
    for (x, want) in [(1e308, 709.889355822726), (f64::MAX, 710.475860073944)] {
        let values = p.eval_all(&[x]);
        for (got, expected) in
            values
                .into_iter()
                .zip([want, -want, want, 709.889355822726, 709.889355822726])
        {
            assert!((got - expected).abs() < 5e-13, "{x}: {got}");
        }
    }
    let special = parse(
        "isinf(arcsinh(b1)); arcsinh(-b1); isinf(arccosh(b1));
         isnan(arccosh(-b1)); isnan(arccosh(0)); isnan(arcsinh(0/0));
         isnan(arccosh(0/0)); arccosh(1)",
        1,
    );
    assert_eq!(
        special.eval_all(&[f64::INFINITY]),
        [1., f64::MIN, 1., 1., 1., 1., 1., 0.]
    );
}

#[test]
fn integer_zero_is_positive_before_float_consumers() {
    let p = parse("arctan2(-where(b1>0,0,1),-1); 1 / -where(b1>0,0,1)", 1);
    assert_eq!(p.eval_all(&[1.]), [std::f64::consts::PI, f64::MAX]);
    for expr in [
        "-0",
        "0 * -1",
        "-where(b1>0,0,1)",
        "where(b1>0,0,1)*-2",
        "-0 - 0",
        "0 // -1",
        "0 % -2",
        "abs(-0)",
        "(-0)**3",
        "-(b1<0)",
    ] {
        assert_eq!(parse(expr, 1).eval_all(&[1.])[0].to_bits(), 0, "{expr}");
    }
    for expr in ["-0.0", "0.0 * -1", "-b1", "-where(b1==0,0.0,1)"] {
        assert_eq!(
            parse(expr, 1).eval_all(&[0.])[0].to_bits(),
            (-0.0f64).to_bits(),
            "{expr}"
        );
    }
}

#[test]
fn literal_floor_division_uses_python_divmod() {
    for (expr, want) in [
        ("1.0 // 0.1", 9.),
        ("3 // 0.1", 29.),
        ("(-1.0 // -0.1)+1", 10.),
        ("1.0 // -0.1", -10.),
        ("-1.0 // 0.1", -10.),
        ("6.0 // -2", -3.),
        ("0.0 // -2", -0.),
        ("1.0 // 0", f64::MAX),
        ("1.0 // -0.0", f64::MIN),
        ("1.0 // 1e-320", f64::MAX),
        ("-1e-320 // 1e308", -1.),
        ("isnan((0/0) // 2)", 1.),
        ("isnan((1/0) // 2)", 1.),
        ("-1.0 // (1/0)", -1.),
    ] {
        assert_eq!(
            parse(expr, 0).eval_all(&[])[0].to_bits(),
            want.to_bits(),
            "{expr}"
        );
    }
    assert_eq!(
        parse("b1 // 0.1; b1 + (1.0 // 0.1)", 1).eval_all(&[1.]),
        [10., 10.]
    );
}
