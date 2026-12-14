//! Arbitrary expression strings through every front end: the canonical parser in both
//! dialects, the tile VM compiler (default and raised op limits), and the `f64` point
//! evaluator. Inputs include raw strings and generated pathological shapes: long flat
//! chains (`a+b+c+...`, up to ~2M terms) and deep nesting.
//!
//! Invariants:
//! - no panic and no stack overflow;
//! - every accepted AST respects `MAX_AST_NODES` / `MAX_AST_DEPTH` (measured iteratively);
//! - every error is structured: a span, when present, lies within the source;
//! - point-wise bytecode round-trips through `PointwiseProgram::from_ops` with identical
//!   results, and spatial programs evaluate over a padded plane without error;
//! - front ends agree on equivalent expressions: both dialects parse caret-free input to the
//!   same AST, and on integer `+`/`-`/unary-minus expressions the `f32` VM and the `f64`
//!   numexpr evaluator return the same exact value.
#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use rastermath::conformance::{MAX_AST_DEPTH, MAX_AST_NODES, parse_shape};
use rastermath::{
    CompileError, CompileOptions, ExprDialect, NumexprProgram, PointwiseProgram, Program,
    RowScratch,
};

#[derive(Arbitrary, Debug)]
enum Input {
    /// Any string.
    Raw(String),
    /// `t op t op t ...` with `n` terms.
    FlatChain { term: Term, op: u8, n: u32 },
    /// `n` levels of one nesting construct around a leaf.
    Nested { kind: u8, n: u16 },
    /// Integer-exact linear expression for cross-front-end agreement.
    Linear(Lin),
}

#[derive(Arbitrary, Debug, Clone, Copy)]
enum Term {
    Band(u8),
    Int(u8),
    Nan,
}

#[derive(Arbitrary, Debug)]
enum Lin {
    Band(u8),
    Int(u8),
    Neg(Box<Lin>),
    Add(Box<Lin>, Box<Lin>),
    Sub(Box<Lin>, Box<Lin>),
}

const BANDS: [f32; 3] = [3.0, -7.0, 11.0];

fn term_str(t: Term) -> String {
    match t {
        Term::Band(b) => format!("b{}", 1 + b % 3),
        Term::Int(i) => i.to_string(),
        Term::Nan => "nan".into(),
    }
}

fn lin_str(l: &Lin, out: &mut String, depth: usize) {
    if depth > 48 {
        out.push('1');
        return;
    }
    match l {
        Lin::Band(b) => out.push_str(&format!("b{}", 1 + b % 3)),
        Lin::Int(i) => out.push_str(&(i % 10).to_string()),
        Lin::Neg(e) => {
            out.push_str("-(");
            lin_str(e, out, depth + 1);
            out.push(')');
        }
        Lin::Add(a, b) | Lin::Sub(a, b) => {
            out.push('(');
            lin_str(a, out, depth + 1);
            out.push_str(if matches!(l, Lin::Add(..)) {
                ") + ("
            } else {
                ") - ("
            });
            lin_str(b, out, depth + 1);
            out.push(')');
        }
    }
}

fn build(input: &Input) -> String {
    match input {
        Input::Raw(s) => s.clone(),
        Input::FlatChain { term, op, n } => {
            let ops = ["+", "-", "*", "/", "&", "|", "<<", "%", "**", "^"];
            let op = ops[*op as usize % ops.len()];
            let n = (*n as usize % 2_000_000).max(1);
            let t = term_str(*term);
            let mut s = String::with_capacity(n * (t.len() + op.len()));
            s.push_str(&t);
            for _ in 1..n {
                s.push_str(op);
                s.push_str(&t);
            }
            s
        }
        Input::Nested { kind, n } => {
            let n = *n as usize;
            let (open, leaf, close) = match kind % 6 {
                0 => ("(", "b1", ")"),
                1 => ("-", "b1", ""),
                2 => ("sqrt(", "b1", ")"),
                3 => ("b1**", "b1", ""),
                4 => ("where(b1,", "b2", ",b3)"),
                _ => ("focal_max(", "b1", ",1)"),
            };
            let mut s = open.repeat(n);
            s.push_str(leaf);
            s.push_str(&close.repeat(n));
            s
        }
        Input::Linear(l) => {
            let mut s = String::new();
            lin_str(l, &mut s, 0);
            s
        }
    }
}

fn same_value(a: f32, b: f32) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

fn check_error(err: &CompileError, s: &str) {
    if let Some(span) = err.span() {
        assert!(
            span.start <= span.end && span.end <= s.len(),
            "span {span:?} outside {} bytes for {s:?}: {err}",
            s.len()
        );
    }
}

fn check_program(prog: &Program, s: &str) {
    match prog {
        Program::Pointwise(p) => {
            let rebuilt = PointwiseProgram::from_ops(p.ops().to_vec(), p.bands().to_vec())
                .unwrap_or_else(|e| panic!("point-wise bytecode rejected for {s:?}: {e}"));
            // PushConst(NaN) is not equal to itself under Op's PartialEq.
            if p.ops()
                .iter()
                .any(|op| matches!(op, rastermath::wire::Op::PushConst(x) if x.is_nan()))
            {
                assert_eq!(rebuilt.bands(), p.bands(), "{s:?}");
                assert_eq!(
                    format!("{:?}", rebuilt.ops()),
                    format!("{:?}", p.ops()),
                    "{s:?}"
                );
            } else {
                assert_eq!(&rebuilt, p, "{s:?}");
            }
            let bands: Vec<f32> = (0..p.bands().len()).map(|i| BANDS[i % 3]).collect();
            assert!(same_value(p.eval(&bands), rebuilt.eval(&bands)), "{s:?}");
            let rows: Vec<[f32; 5]> = bands.iter().map(|&v| [v; 5]).collect();
            let mut out = [0.0f32; 5];
            rebuilt.eval_row(&rows, &mut RowScratch::new(), &mut out);
        }
        Program::Spatial(_) => {
            // Exercise the stage evaluator on a tiny padded plane.
            let halo = prog.halo();
            let (w, h) = (3 + 2 * halo, 2 + 2 * halo);
            let planes: Vec<Vec<f32>> = (0..prog.bands().len())
                .map(|i| (0..w * h).map(|p| BANDS[i % 3] + p as f32).collect())
                .collect();
            let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
            let mut out = vec![0.0f32; 6];
            prog.eval_plane(&refs, w, h, &mut out)
                .unwrap_or_else(|e| panic!("spatial eval failed for {s:?}: {e}"));
        }
    }
}

fuzz_target!(|input: Input| {
    let s = build(&input);

    // Canonical parser, both dialects.
    let tile = parse_shape(&s, ExprDialect::TileF32);
    let point = parse_shape(&s, ExprDialect::PointF64);
    for shape in [&tile, &point].into_iter().flatten() {
        assert!(
            shape.nodes <= MAX_AST_NODES,
            "{} nodes accepted",
            shape.nodes
        );
        assert!(
            shape.height <= MAX_AST_DEPTH,
            "height {} accepted",
            shape.height
        );
    }
    for err in [&tile, &point].into_iter().filter_map(|r| r.as_ref().err()) {
        check_error(err, &s);
    }
    if !s.contains('^') {
        match (&tile, &point) {
            (Ok(a), Ok(b)) => assert_eq!(a.tree, b.tree, "dialects disagree on {s:?}"),
            (Err(_), Err(_)) => {}
            _ => panic!("dialects disagree on acceptance of {s:?}: {tile:?} vs {point:?}"),
        }
    }

    // Tile VM compiler, default and raised limits.
    let vm = Program::compile(&s);
    match &vm {
        Ok(prog) => check_program(prog, &s),
        Err(e) => check_error(e, &s),
    }
    let raised = CompileOptions::new()
        .max_ops(1 << 16)
        .max_source_bytes(1 << 20);
    if let Ok(prog) = Program::compile_with(&s, &raised) {
        check_program(&prog, &s);
    }

    // f64 numexpr evaluator.
    let pt = NumexprProgram::parse(&s, 3);
    let bands: Vec<f64> = BANDS.iter().map(|&v| f64::from(v)).collect();
    match &pt {
        Ok(pt) => {
            for output in pt.outputs() {
                let _ = output.eval(&bands);
            }
        }
        Err(e) => check_error(e, &s),
    }

    // Exact agreement on integer linear expressions.
    if matches!(input, Input::Linear(_))
        && let (Ok(Program::Pointwise(vm)), Ok(pt)) = (vm, pt)
    {
        let got_vm = vm.eval_by_band_number(&BANDS);
        let got_pt = pt.outputs().next().unwrap().eval(&bands);
        assert_eq!(f64::from(got_vm), got_pt, "VM vs numexpr disagree on {s:?}");
    }
});
