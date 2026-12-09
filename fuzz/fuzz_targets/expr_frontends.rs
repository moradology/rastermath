//! Arbitrary expression strings through every front end: the canonical parser in both
//! dialects, the tile VM compiler (default and raised op limits), and the `f64` point
//! evaluator. Inputs include raw strings and generated pathological shapes: long flat
//! chains (`a+b+c+...`, up to ~2M terms) and deep nesting.
//!
//! Invariants:
//! - no panic and no stack overflow;
//! - every accepted AST respects `MAX_AST_NODES` / `MAX_AST_DEPTH` (measured iteratively);
//! - every compiled program passes `ExprProgram::validate`, and point-wise bytecode
//!   round-trips through `ExprProgram::try_from_pointwise_ops` with identical results;
//! - front ends agree on equivalent expressions: both dialects parse caret-free input to the
//!   same AST, and on integer `+`/`-`/unary-minus expressions the `f32` VM and the `f64`
//!   point evaluator return the same exact value.
#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use rastermath::ExprProgram;
use rastermath::ast::{
    self, Expr, ExprDialect, MAX_AST_DEPTH, MAX_AST_NODES, ParseOptions, parse_expr,
};
use rastermath::point::Program as PointProgram;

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

/// Node count and height of an AST, computed iteratively (no recursion on untrusted depth).
fn measure(root: &Expr<'_>) -> (usize, usize) {
    let mut nodes = 0usize;
    let mut height = 0usize;
    let mut stack = vec![(root, 1usize)];
    while let Some((e, d)) = stack.pop() {
        nodes += 1;
        height = height.max(d);
        match e {
            Expr::Num { .. } | Expr::Ident(_) => {}
            Expr::Unary { expr, .. } => stack.push((expr, d + 1)),
            Expr::Binary { lhs, rhs, .. } | Expr::Cmp { lhs, rhs, .. } => {
                stack.push((lhs, d + 1));
                stack.push((rhs, d + 1));
            }
            Expr::Call { args, .. } => stack.extend(args.iter().map(|a| (a, d + 1))),
        }
    }
    (nodes, height)
}

fn same_value(a: f32, b: f32) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

fn check_program(prog: &ExprProgram, s: &str) {
    prog.validate()
        .unwrap_or_else(|e| panic!("compiled program fails validation for {s:?}: {e}"));
    if prog.halo_pixels() == 0 && prog.stages.is_empty() {
        let rebuilt =
            ExprProgram::try_from_pointwise_ops(prog.ops.clone(), prog.used_bands.clone())
                .unwrap_or_else(|e| panic!("point-wise bytecode rejected for {s:?}: {e}"));
        assert_eq!(rebuilt.max_depth, prog.max_depth, "{s:?}");
        let bands: Vec<f32> = (0..prog.used_bands.len()).map(|i| BANDS[i % 3]).collect();
        assert!(same_value(prog.eval(&bands), rebuilt.eval(&bands)), "{s:?}");
        let rows: Vec<[f32; 5]> = bands.iter().map(|&v| [v; 5]).collect();
        let mut out = [0.0f32; 5];
        rebuilt.eval_row(&rows, &mut out);
    } else {
        // Exercise the stage evaluator on a tiny padded plane.
        let halo = prog.halo_pixels();
        let (w, h) = (3 + 2 * halo, 2 + 2 * halo);
        let planes: Vec<Vec<f32>> = (0..prog.used_bands.len())
            .map(|i| (0..w * h).map(|p| BANDS[i % 3] + p as f32).collect())
            .collect();
        let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.0f32; 6];
        prog.eval_plane_with_halo(&refs, w, h, &mut out);
    }
}

fuzz_target!(|input: Input| {
    let s = build(&input);

    // Canonical parser, both dialects.
    let tile = parse_expr(&s, ExprDialect::TileF32.parse_options());
    let point_opts = ParseOptions::point_expr();
    let point = parse_expr(&s, point_opts);
    for ast in [&tile, &point].into_iter().flatten() {
        let (nodes, height) = measure(ast);
        assert!(nodes <= MAX_AST_NODES, "{nodes} nodes accepted");
        assert!(height <= MAX_AST_DEPTH, "height {height} accepted");
    }
    if !s.contains('^') {
        match (&tile, &point) {
            (Ok(a), Ok(b)) => assert_eq!(a, b, "dialects disagree on {s:?}"),
            (Err(_), Err(_)) => {}
            _ => panic!("dialects disagree on acceptance of {s:?}: {tile:?} vs {point:?}"),
        }
    }
    let _ = ast::tokenize(&s);

    // Tile VM compiler, default and raised limits.
    let vm = ExprProgram::compile(&s);
    if let Ok(prog) = &vm {
        check_program(prog, &s);
    }
    if let Ok(prog) = ExprProgram::compile_with_limit(&s, 1 << 16) {
        check_program(&prog, &s);
    }

    // f64 point evaluator.
    let pt = PointProgram::parse(&s, 3);
    if let Ok(pt) = &pt {
        let bands: Vec<f64> = BANDS.iter().map(|&v| f64::from(v)).collect();
        for part in 0..pt.len() {
            let _ = pt.eval(part, &bands);
        }
    }

    // Exact agreement on integer linear expressions.
    if matches!(input, Input::Linear(_))
        && let (Ok(vm), Ok(pt)) = (vm, pt)
    {
        let got_vm = vm.eval_by_band(&BANDS);
        let bands: Vec<f64> = BANDS.iter().map(|&v| f64::from(v)).collect();
        let got_pt = pt.eval(0, &bands);
        assert_eq!(f64::from(got_vm), got_pt, "VM vs point disagree on {s:?}");
    }
});
