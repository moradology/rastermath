//! Cross-backend conformance data and parser probes, for differential tests and fuzzing.
//!
//! Enabled by the `conformance` feature. Nothing here is part of the evaluation API, and it
//! may change in any release.

pub use crate::ast::{MAX_AST_DEPTH, MAX_AST_NODES};
pub use crate::ops::cases::{PILOT_EXPR_CASES, PilotCase, PilotOpCases};

use crate::ExprDialect;
use crate::ast::{Expr, parse_expr};
use crate::error::CompileError;

/// The shape of a parsed expression tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseShape {
    /// Node count.
    pub nodes: usize,
    /// Tree height (a leaf has height 1).
    pub height: usize,
    /// A textual rendering of the tree, equal for equal trees.
    pub tree: String,
}

/// Parse `src` in `dialect` and measure the tree, iteratively (no recursion on untrusted
/// depth).
pub fn parse_shape(src: &str, dialect: ExprDialect) -> Result<ParseShape, CompileError> {
    let root = parse_expr(src, dialect.parse_options())?;
    let mut nodes = 0usize;
    let mut height = 0usize;
    let mut stack = vec![(&root, 1usize)];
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
    Ok(ParseShape {
        nodes,
        height,
        tree: format!("{root:?}"),
    })
}
