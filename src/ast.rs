//! Canonical tokenizer, recursive-descent parser, and AST for rastermath's
//! TiTiler / numexpr band-math expression language.
//!
//! Both evaluators in `rastermath` consume this single front-end:
//! - [`crate::vm`] lowers [`Expr`] to flat `f32` stack-VM bytecode (and optional spatial
//!   focal/gradient stages) for tile rendering and GPU execution.
//! - [`crate::numexpr`] lowers [`Expr`] to a double-precision (`f64`) numexpr-compatible
//!   evaluator for point/statistics/quality queries.
//!
//! Operator precedence (lowest to highest), matching Python / numexpr:
//! 1. Comparison (non-chaining): `<`, `<=`, `>`, `>=`, `==`, `!=`
//! 2. Bitwise OR: `|`
//! 3. Bitwise AND: `&`
//! 4. Bit shifts: `<<`, `>>`
//! 5. Additive: `+`, `-`
//! 6. Multiplicative: `*`, `/`, `//`, `%`
//! 7. Unary prefix: `-`, `+`, `~`
//! 8. Exponentiation (right-associative, binds tighter than unary on RHS): `**` (and `^` when enabled)
//! 9. Primary: numeric literals, `(expr)`, identifiers (`b1..bn`, `nan`), function calls `f(a, ...)`

use std::ops::Range;

use crate::error::{CompileError, CompileErrorKind, Limit};
use crate::wire::Arity;

/// Maximum expression nesting depth accepted by the canonical parser.
pub(crate) const MAX_PARSE_DEPTH: usize = 64;

/// Maximum total AST nodes produced by `parse_expr`.
///
/// Bounds parser memory and, together with [`MAX_AST_DEPTH`], the recursion depth of every
/// consumer that walks the tree (lowering, evaluation, `Drop`). Flat chains such as
/// `b1 + b1 + ... + b1` are rejected with an error rather than building an unbounded tree.
#[cfg_attr(not(feature = "conformance"), allow(unreachable_pub))]
pub const MAX_AST_NODES: usize = 16_384;

/// Maximum height of the AST produced by `parse_expr`.
///
/// The parser's nesting limit (64) only bounds *parser recursion* (parentheses, unary ops, calls, powers);
/// left-associative binary chains (`a + b + c + ...`) are parsed iteratively but still build a
/// left-deep tree. This limit bounds the resulting tree height so recursive lowering and
/// `Drop` cannot overflow the stack.
#[cfg_attr(not(feature = "conformance"), allow(unreachable_pub))]
pub const MAX_AST_DEPTH: usize = 512;

/// Maximum tokens accepted by `tokenize` (bounds memory before parsing begins).
pub(crate) const MAX_EXPR_TOKENS: usize = 8 * MAX_AST_NODES;

/// Maximum distinct bands in a tile program, and maximum operands of a multi-band reduction
/// (`median`, `std`, `var`) or candidates of `in`.
pub const MAX_EXPR_BANDS: usize = 16;

/// Expression dialect.
///
/// Both evaluators share one parser and function table, while differing in explicit,
/// documented ways:
/// - [`ExprDialect::TileF32`] ([`Program`](crate::Program) / WGSL): `f32` evaluation,
///   `^` exponentiation alias, `/` and `%` with `|denom| < 1e-12` -> `NaN`, NumPy-style
///   `//` (CPU only), 32-bit bitwise/shift widths, and tile-only spatial/reduction functions.
/// - [`ExprDialect::PointF64`] ([`NumexprProgram`](crate::NumexprProgram)): `f64` numexpr evaluation,
///   no `^` alias, IEEE-754 division + NumPy `nan_to_num`, 64-bit dynamic shifts
///   (`1 << 32 == 2^32`), and numexpr-only functions (`hypot`, `fmod`, `arcsinh`, `arccosh`,
///   `arctanh`, `real`, `ones_like`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExprDialect {
    /// Strict numexpr `f64` evaluator ([`NumexprProgram`](crate::NumexprProgram)).
    PointF64,
    /// Tile rendering `f32` stack-VM evaluator ([`Program`](crate::Program)).
    TileF32,
}

impl ExprDialect {
    /// Canonical parser options for this dialect.
    pub(crate) const fn parse_options(self) -> ParseOptions {
        match self {
            Self::PointF64 => ParseOptions::point_f64(),
            Self::TileF32 => ParseOptions::tile_f32(),
        }
    }

    /// Whether this dialect accepts the bare `nan` identifier literal.
    #[inline]
    pub const fn allows_nan_literal(self) -> bool {
        match self {
            Self::PointF64 => false,
            Self::TileF32 => true,
        }
    }

    /// Whether `lower` (already ASCII-lowercased) names a function of this dialect.
    ///
    /// A known function called with the wrong arity reports `Arity`, never `UnknownFunction`,
    /// so a single zero-argument probe tells known from unknown.
    pub(crate) fn is_function_name(self, lower: &str) -> bool {
        !matches!(
            self.resolve_call(lower, 0),
            Err(ref e) if matches!(e.kind(), CompileErrorKind::UnknownFunction)
        )
    }

    /// Resolve a function call `name` (ASCII case-insensitively) and `arity` for this dialect.
    pub(crate) fn resolve_call(
        self,
        name: &str,
        arity: usize,
    ) -> Result<ResolvedCall, CompileError> {
        let lower = name.to_ascii_lowercase();
        let arity_err = |expected: usize| {
            CompileError::new(
                CompileErrorKind::Arity {
                    expected: expected as u8,
                    got: arity,
                },
                format!(
                    "function '{lower}' takes {expected} argument{}, got {arity}",
                    if expected == 1 { "" } else { "s" }
                ),
            )
        };

        // Spatial neighborhood operators: TileF32-only, explicit diagnostic in PointF64.
        if let Some((spatial, canonical, expected)) = match lower.as_str() {
            "focal_max" => Some((ResolvedCall::FocalMax, "focal_max", 2)),
            "focal_min" => Some((ResolvedCall::FocalMin, "focal_min", 2)),
            "focal_mean" => Some((ResolvedCall::FocalMean, "focal_mean", 2)),
            "focal_std" => Some((ResolvedCall::FocalStd, "focal_std", 2)),
            "dx" => Some((ResolvedCall::Dx, "dx", 1)),
            "dy" => Some((ResolvedCall::Dy, "dy", 1)),
            "grad" => Some((ResolvedCall::Grad, "grad", 1)),
            _ => None,
        } {
            return match self {
                Self::PointF64 => Err(CompileError::new(
                    CompileErrorKind::SpatialNotAllowed { op: canonical },
                    format!(
                        "spatial operator '{name}' requires a 2D neighborhood and cannot be evaluated on point or profile queries"
                    ),
                )),
                Self::TileF32 if arity != expected => Err(arity_err(expected)),
                Self::TileF32 => Ok(spatial),
            };
        }

        // Variadic functions.
        match lower.as_str() {
            "in" => {
                const MAX_IN_ARGS: usize = MAX_EXPR_BANDS + 1;
                let candidates = arity
                    .checked_sub(1)
                    .and_then(|n| u8::try_from(n).ok())
                    .and_then(Arity::new);
                return match candidates {
                    Some(n) => Ok(ResolvedCall::In(n)),
                    None => Err(CompileError::new(
                        CompileErrorKind::Arity {
                            expected: if arity < 2 { 2 } else { MAX_IN_ARGS as u8 },
                            got: arity,
                        },
                        format!("function 'in' takes 2 to {MAX_IN_ARGS} arguments, got {arity}"),
                    )),
                };
            }
            "median" | "std" | "var" if self == Self::TileF32 => {
                return match u8::try_from(arity).ok().and_then(Arity::new) {
                    Some(n) => Ok(match lower.as_str() {
                        "median" => ResolvedCall::Median(n),
                        "std" => ResolvedCall::Std(n),
                        _ => ResolvedCall::Var(n),
                    }),
                    None => Err(CompileError::new(
                        CompileErrorKind::Arity {
                            expected: if arity == 0 { 1 } else { Arity::MAX },
                            got: arity,
                        },
                        format!(
                            "function '{lower}' takes 1 to {MAX_EXPR_BANDS} arguments, got {arity}"
                        ),
                    )),
                };
            }
            _ => {}
        }

        // Fixed-arity functions (pilot ops derived from `ops::with_pilot_expr_ops!`,
        // followed by remaining shared + dialect-specific ops).
        let fixed: Option<(ResolvedCall, usize)> = resolve_pilot_call(self, lower.as_str())
            .or_else(|| match lower.as_str() {
                // Shared unary
                "isfinite" => Some((ResolvedCall::IsFinite, 1)),
                "isnan" => Some((ResolvedCall::IsNan, 1)),
                "isinf" => Some((ResolvedCall::IsInf, 1)),
                // Shared binary
                "xor" => Some((ResolvedCall::BitXor, 2)),
                // Shared ternary
                "where" => Some((ResolvedCall::Where, 3)),
                // TileF32-only functions & aliases
                "clip" if self == Self::TileF32 => Some((ResolvedCall::Clip, 3)),
                // PointF64-only numexpr functions
                "hypot" if self == Self::PointF64 => Some((ResolvedCall::Hypot, 2)),
                "fmod" if self == Self::PointF64 => Some((ResolvedCall::Fmod, 2)),
                "arcsinh" if self == Self::PointF64 => Some((ResolvedCall::Arcsinh, 1)),
                "arccosh" if self == Self::PointF64 => Some((ResolvedCall::Arccosh, 1)),
                "arctanh" if self == Self::PointF64 => Some((ResolvedCall::Arctanh, 1)),
                "real" if self == Self::PointF64 => Some((ResolvedCall::Real, 1)),
                "ones_like" if self == Self::PointF64 => Some((ResolvedCall::OnesLike, 1)),
                _ => None,
            });

        match fixed {
            Some((call, expected)) if arity == expected => Ok(call),
            Some((_, expected)) => Err(arity_err(expected)),
            None => Err(CompileError::new(
                CompileErrorKind::UnknownFunction,
                format!("unknown function '{name}'"),
            )),
        }
    }
}

/// Canonical resolved function identity shared by [`crate::vm`] and [`crate::numexpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResolvedCall {
    // --- Shared unary math ---
    /// Square root.
    Sqrt,
    /// Absolute value.
    Abs,
    /// Natural exponential `e^x`.
    Exp,
    /// `e^x - 1`, accurate near zero.
    Expm1,
    /// Base-2 logarithm.
    Log2,
    /// Sign: `-1`, `0` or `1` (`NaN` stays `NaN`).
    Sign,
    /// Round toward zero.
    Trunc,
    /// Natural logarithm (`log` / `ln`).
    Ln,
    /// Base-10 logarithm.
    Log10,
    /// `ln(1 + x)`, accurate near zero.
    Log1p,
    /// Sine (radians).
    Sin,
    /// Cosine (radians).
    Cos,
    /// Tangent (radians).
    Tan,
    /// Inverse sine.
    Arcsin,
    /// Inverse cosine.
    Arccos,
    /// Inverse tangent.
    Arctan,
    /// Hyperbolic sine.
    Sinh,
    /// Hyperbolic cosine.
    Cosh,
    /// Hyperbolic tangent.
    Tanh,
    /// Round toward negative infinity.
    Floor,
    /// Round toward positive infinity.
    Ceil,
    /// Round to nearest, ties to even.
    Round,
    // --- Shared float predicates (boolean result) ---
    /// `1` if finite, else `0`.
    IsFinite,
    /// `1` if `NaN`, else `0`.
    IsNan,
    /// `1` if infinite, else `0`.
    IsInf,
    // --- Shared binary math ---
    /// Two-argument inverse tangent `arctan2(y, x)`.
    Arctan2,
    /// Element-wise minimum (`NaN` if either side is `NaN`).
    Minimum,
    /// Element-wise maximum (`NaN` if either side is `NaN`).
    Maximum,
    // --- Shared conditional & bitwise / QA helpers ---
    /// `where(cond, a, b)`: `a` where `cond` is non-zero, else `b`.
    Where,
    /// Bitwise AND (logical AND on booleans).
    BitAnd,
    /// Bitwise OR (logical OR on booleans).
    BitOr,
    /// Bitwise XOR of whole numbers (`xor`).
    BitXor,
    /// Bitwise two's-complement NOT of a whole number (`bitnot` / `~` on numbers).
    BitNotInt,
    /// Left bit shift `<<`.
    Shl,
    /// Right bit shift `>>`.
    Shr,
    /// `bit(x, n)`: bit `n` of whole number `x` (`0` or `1`).
    Bit,
    /// `in(x, v1, ..., vN)`: payload is the candidate count `N` (`1..=16`).
    In(Arity),
    // --- TileF32-only scalar & multi-band reductions ---
    /// Decibels from power: `10 * log10(x)`.
    Db,
    /// `clip(x, lo, hi)` intentionally swaps reversed bounds before clamping.
    /// For `lo > hi`, NumPy's `clip` instead returns `hi`.
    Clip,
    /// Median of the payload count of operands.
    Median(Arity),
    /// Population standard deviation of the payload count of operands.
    Std(Arity),
    /// Population variance of the payload count of operands.
    Var(Arity),
    // --- TileF32-only spatial neighborhood operators ---
    /// Windowed `NaN`-ignoring maximum over a `(2r+1)²` neighborhood.
    FocalMax,
    /// Windowed `NaN`-ignoring minimum over a `(2r+1)²` neighborhood.
    FocalMin,
    /// Windowed mean of finite samples over a `(2r+1)²` neighborhood.
    FocalMean,
    /// Windowed population standard deviation of finite samples over a `(2r+1)²` neighborhood.
    FocalStd,
    /// 3×3 Sobel derivative along x (pixel units).
    Dx,
    /// 3×3 Sobel derivative along y (pixel units).
    Dy,
    /// 3×3 Sobel gradient magnitude `hypot(dx, dy)`.
    Grad,
    // --- PointF64-only numexpr functions ---
    /// Euclidean norm of two arguments.
    Hypot,
    /// C `fmod` remainder (sign of the dividend).
    Fmod,
    /// Inverse hyperbolic sine.
    Arcsinh,
    /// Inverse hyperbolic cosine.
    Arccosh,
    /// Inverse hyperbolic tangent.
    Arctanh,
    /// Real part (identity for real inputs).
    Real,
    /// `1` with the shape of the operand.
    OnesLike,
}

impl ResolvedCall {
    /// Whether this call yields a boolean (`0.0` / `1.0`) result given whether its arguments
    /// are boolean. Shared by both lowerers so unary `~` resolves identically to logical NOT
    /// versus bitwise integer NOT in [`crate::vm`] and [`crate::numexpr`].
    pub(crate) const fn returns_bool(self, arg_bools: &[bool]) -> bool {
        if let Some(b) = pilot_returns_bool(self, arg_bools) {
            return b;
        }
        match self {
            Self::IsFinite | Self::IsNan | Self::IsInf | Self::In(_) => true,
            Self::Where => arg_bools.len() >= 3 && arg_bools[1] && arg_bools[2],
            _ => false,
        }
    }
}

macro_rules! pilot_result_kind_returns_bool {
    (SignKind, $arg_bools:ident) => {
        false
    };
    (AlwaysDouble, $arg_bools:ident) => {
        false
    };
    (AlwaysBool, $arg_bools:ident) => {
        true
    };
    (JoinWhole, $arg_bools:ident) => {
        false
    };
    (JoinWhole1, $arg_bools:ident) => {
        false
    };
    (JoinOperands, $arg_bools:ident) => {
        $arg_bools.len() >= 2 && $arg_bools[0] && $arg_bools[1]
    };
}

// The VM and its public wire names abbreviate these two resolved calls.
macro_rules! resolved_call {
    ($variant:ident as $call:ident) => {
        ResolvedCall::$call
    };
    ($variant:ident) => {
        ResolvedCall::$variant
    };
}
pub(crate) use resolved_call;

macro_rules! define_pilot_ast_bindings {
    (
        $($variant:ident $(as $call:ident)?: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        fn resolve_pilot_call(dialect: ExprDialect, lower: &str) -> Option<(ResolvedCall, usize)> {
            match lower {
                $(
                    $name $(| $alias)* if dialect == ExprDialect::TileF32
                        || (crate::ops::supports_point!($point_kind) && lower == $name) => {
                        Some((resolved_call!($variant $(as $call)?), crate::ops::pilot_arity_count!($arity)))
                    }
                )*
                _ => None,
            }
        }

        const fn pilot_returns_bool(call: ResolvedCall, arg_bools: &[bool]) -> Option<bool> {
            match call {
                $(
                    resolved_call!($variant $(as $call)?) => {
                        Some(pilot_result_kind_returns_bool!($result_kind, arg_bools))
                    }
                )*
                _ => None,
            }
        }
    };
}

crate::ops::with_pilot_expr_ops!(define_pilot_ast_bindings);

/// Dialect knobs for the canonical expression parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParseOptions {
    /// Accept `^` as an exponentiation alias for `**` (TiTiler tile formula compat).
    pub(crate) allow_caret_pow: bool,
    /// Maximum recursion depth for nested parentheses, unary ops, calls, and right-assoc powers.
    /// Values above [`MAX_AST_DEPTH`] are clamped to it.
    pub(crate) max_depth: usize,
}

impl Default for ParseOptions {
    fn default() -> Self {
        Self::tile_f32()
    }
}

impl ParseOptions {
    /// Options for the tile rendering VM.
    pub(crate) const fn tile_f32() -> Self {
        Self {
            allow_caret_pow: true,
            max_depth: MAX_PARSE_DEPTH,
        }
    }

    /// Options for the strict numexpr f64 evaluator.
    pub(crate) const fn point_f64() -> Self {
        Self {
            allow_caret_pow: false,
            max_depth: MAX_PARSE_DEPTH,
        }
    }
}

/// Lexical token produced by [`tokenize`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Token<'a> {
    /// Numeric literal.
    Num {
        /// Parsed value.
        value: f64,
        /// Parsed single-precision value (avoiding double rounding via `f64`).
        value_f32: f32,
        /// Whether the literal was written with `.` or an exponent.
        is_float: bool,
        /// The value as `u32` when written as a plain whole number that fits.
        int_val: Option<u32>,
    },
    /// Identifier (band name, `nan`, or function name).
    Ident(&'a str),
    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `*`
    Star,
    /// `/`
    Slash,
    /// `//` (floor division)
    SlashSlash,
    /// `%`
    Percent,
    /// `**`
    Pow,
    /// `^` (power alias in the tile dialect)
    Caret,
    /// `&`
    Amp,
    /// `|`
    Pipe,
    /// `~`
    Tilde,
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `,`
    Comma,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `==`
    EqEq,
    /// `!=`
    BangEq,
    /// `<<`
    Shl,
    /// `>>`
    Shr,
}

/// Prefix unary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnaryOp {
    /// Arithmetic negation `-x`.
    Neg,
    /// `~x`: logical NOT on booleans, bitwise NOT on whole numbers.
    Not,
}

/// Binary arithmetic / bitwise operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BinaryOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `//` (floor division)
    FloorDiv,
    /// `%` (floored remainder)
    Mod,
    /// `**` (or `^`)
    Pow,
    /// `&`
    BitAnd,
    /// `|`
    BitOr,
    /// `<<`
    Shl,
    /// `>>`
    Shr,
}

/// Comparison operator; comparisons yield `1` (true) or `0` (false).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CmpOp {
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `==`
    Eq,
    /// `!=`
    Ne,
}

impl CmpOp {
    /// Evaluate this comparison at the operands' native precision (caller handles NaN policy).
    #[inline(always)]
    pub(crate) fn eval<T: PartialOrd>(self, a: T, b: T) -> bool {
        match self {
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
            Self::Eq => a == b,
            Self::Ne => a != b,
        }
    }
}

/// Insert `item` into `list` in first-seen order if not already present, returning its index.
#[inline]
pub(crate) fn push_unique<T: PartialEq>(list: &mut Vec<T>, item: T) -> usize {
    if let Some(idx) = list.iter().position(|x| *x == item) {
        idx
    } else {
        let idx = list.len();
        list.push(item);
        idx
    }
}

/// Canonical expression tree produced by [`parse_expr`].
///
/// Size and height are bounded by [`MAX_AST_NODES`] and [`MAX_AST_DEPTH`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Expr<'a> {
    /// Numeric literal.
    Num {
        /// Parsed value.
        value: f64,
        /// Parsed single-precision value (avoiding double rounding via `f64`).
        value_f32: f32,
        /// Whether the literal was written with `.` or an exponent.
        is_float: bool,
        /// The value as `u32` when written as a plain whole number that fits.
        int_val: Option<u32>,
    },
    /// Identifier: a band (`b1`..), or `nan`.
    Ident(&'a str),
    /// Prefix unary operation.
    Unary {
        /// Operator.
        op: UnaryOp,
        /// Operand.
        expr: Box<Expr<'a>>,
    },
    /// Binary arithmetic or bitwise operation.
    Binary {
        /// Operator.
        op: BinaryOp,
        /// Left operand.
        lhs: Box<Expr<'a>>,
        /// Right operand.
        rhs: Box<Expr<'a>>,
    },
    /// Comparison (non-chaining).
    Cmp {
        /// Operator.
        op: CmpOp,
        /// Left operand.
        lhs: Box<Expr<'a>>,
        /// Right operand.
        rhs: Box<Expr<'a>>,
    },
    /// Function call `name(args...)`.
    Call {
        /// Function name as written.
        name: &'a str,
        /// Call arguments in order.
        args: Vec<Expr<'a>>,
    },
}

/// Byte span of `sub` within `src`, when `sub` is a sub-slice of `src`.
pub(crate) fn subspan(src: &str, sub: &str) -> Option<Range<usize>> {
    let start = (sub.as_ptr() as usize).checked_sub(src.as_ptr() as usize)?;
    let end = start.checked_add(sub.len())?;
    (end <= src.len()).then_some(start..end)
}

/// Tokens of an expression, each with its byte span.
pub(crate) type Tokens<'a> = Vec<(Token<'a>, Range<usize>)>;

/// Tokenize a single band-math expression (without `;` separators).
pub(crate) fn tokenize(s: &str) -> Result<Tokens<'_>, CompileError> {
    let bytes = s.as_bytes();
    let mut out: Tokens<'_> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if out.len() >= MAX_EXPR_TOKENS {
            // Span the whole next character so the range stays on UTF-8 boundaries.
            let width = s[i..].chars().next().map_or(1, char::len_utf8);
            return Err(
                CompileError::limit(Limit::Tokens, out.len() + 1, MAX_EXPR_TOKENS)
                    .with_span(Some(i..i + width)),
            );
        }
        let tok_start = i;
        let tok = tokenize_one(s, bytes, &mut i)?;
        out.push((tok, tok_start..i));
    }
    Ok(out)
}

/// Lex the token starting at `*i`, advancing `*i` past it.
fn tokenize_one<'a>(s: &'a str, bytes: &[u8], i: &mut usize) -> Result<Token<'a>, CompileError> {
    let start = *i;
    let next = bytes.get(start + 1).copied();
    let (tok, len) = match bytes[start] {
        b'+' => (Token::Plus, 1),
        b'-' => (Token::Minus, 1),
        b'*' if next == Some(b'*') => (Token::Pow, 2),
        b'*' => (Token::Star, 1),
        b'/' if next == Some(b'/') => (Token::SlashSlash, 2),
        b'/' => (Token::Slash, 1),
        b'%' => (Token::Percent, 1),
        b'&' => (Token::Amp, 1),
        b'|' => (Token::Pipe, 1),
        b'~' => (Token::Tilde, 1),
        b'^' => (Token::Caret, 1),
        b'(' => (Token::LParen, 1),
        b')' => (Token::RParen, 1),
        b',' => (Token::Comma, 1),
        b'<' if next == Some(b'=') => (Token::Le, 2),
        b'<' if next == Some(b'<') => (Token::Shl, 2),
        b'<' => (Token::Lt, 1),
        b'>' if next == Some(b'=') => (Token::Ge, 2),
        b'>' if next == Some(b'>') => (Token::Shr, 2),
        b'>' => (Token::Gt, 1),
        b'=' if next == Some(b'=') => (Token::EqEq, 2),
        b'!' if next == Some(b'=') => (Token::BangEq, 2),
        b'=' | b'!' => {
            let want = if bytes[start] == b'=' { "==" } else { "!=" };
            return Err(
                CompileError::syntax(format!("expected '{want}' in expression"))
                    .with_span(Some(start..start + 1)),
            );
        }
        b'0'..=b'9' | b'.' => {
            let mut j = start;
            while j < bytes.len() && (bytes[j].is_ascii_digit() || bytes[j] == b'.') {
                j += 1;
            }
            if bytes.get(j).is_some_and(|b| matches!(b, b'e' | b'E')) {
                let mark = j;
                j += 1;
                if bytes.get(j).is_some_and(|b| matches!(b, b'+' | b'-')) {
                    j += 1;
                }
                if bytes.get(j).is_some_and(u8::is_ascii_digit) {
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                } else {
                    j = mark;
                }
            }
            let tok_str = &s[start..j];
            let value = tok_str.parse::<f64>().map_err(|_| {
                CompileError::syntax(format!("invalid number '{tok_str}'"))
                    .with_span(Some(start..j))
            })?;
            let value_f32 = tok_str.parse::<f32>().map_err(|_| {
                CompileError::syntax(format!("invalid number '{tok_str}'"))
                    .with_span(Some(start..j))
            })?;
            let is_float = tok_str.bytes().any(|b| matches!(b, b'.' | b'e' | b'E'));
            let int_val = if !is_float
                && !tok_str.is_empty()
                && tok_str.bytes().all(|b| b.is_ascii_digit())
            {
                tok_str.parse::<u32>().ok()
            } else {
                None
            };
            (
                Token::Num {
                    value,
                    value_f32,
                    is_float,
                    int_val,
                },
                j - start,
            )
        }
        b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
            let mut j = start;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            (Token::Ident(&s[start..j]), j - start)
        }
        other => {
            let ch = s[start..].chars().next().unwrap_or(other as char);
            return Err(
                CompileError::syntax(format!("unexpected character '{ch}' in expression"))
                    .with_span(Some(start..start + ch.len_utf8())),
            );
        }
    };
    *i = start + len;
    Ok(tok)
}

/// Parse a single band-math expression into the canonical [`Expr`] AST.
pub(crate) fn parse_expr(input: &str, opts: ParseOptions) -> Result<Expr<'_>, CompileError> {
    let tokens = tokenize(input)?;
    let mut parser = AstParser {
        tokens: &tokens,
        src_len: input.len(),
        pos: 0,
        depth: 0,
        nodes: 0,
        opts,
    };
    let (expr, _) = parser.parse_comparison()?;
    if let Some((tok, _)) = parser.tokens.get(parser.pos) {
        return Err(parser.error_here(format!("unexpected {}", describe_token(tok))));
    }
    Ok(expr)
}

/// A token as a diagnostic names it.
fn describe_token(tok: &Token<'_>) -> String {
    match tok {
        Token::Num { value, .. } => format!("number {value}"),
        Token::Ident(name) => format!("identifier '{name}'"),
        other => format!("token {other:?}"),
    }
}

struct AstParser<'t, 'a> {
    tokens: &'t [(Token<'a>, Range<usize>)],
    src_len: usize,
    pos: usize,
    depth: usize,
    nodes: usize,
    opts: ParseOptions,
}

/// A parsed subtree together with its height (a leaf has height 1).
type Parsed<'a> = (Expr<'a>, usize);

impl<'a> AstParser<'_, 'a> {
    fn peek(&self) -> Option<Token<'a>> {
        self.tokens.get(self.pos).map(|(t, _)| *t)
    }

    /// Span of the current token, or an empty span at the end of input.
    fn span_here(&self) -> Range<usize> {
        self.tokens
            .get(self.pos)
            .map_or(self.src_len..self.src_len, |(_, span)| span.clone())
    }

    /// Span of the previous token (the one just consumed).
    fn span_prev(&self) -> Range<usize> {
        self.pos
            .checked_sub(1)
            .and_then(|p| self.tokens.get(p))
            .map_or(0..0, |(_, span)| span.clone())
    }

    fn error_here(&self, message: String) -> CompileError {
        CompileError::syntax(message).with_span(Some(self.span_here()))
    }

    /// Account for one new AST node whose children have maximum height `child_height`,
    /// returning the new node's height or an error if a size/height limit is exceeded.
    fn node(&mut self, child_height: usize) -> Result<usize, CompileError> {
        self.nodes += 1;
        if self.nodes > MAX_AST_NODES {
            return Err(
                CompileError::limit(Limit::AstNodes, self.nodes, MAX_AST_NODES)
                    .with_span(Some(self.span_prev())),
            );
        }
        let height = child_height + 1;
        if height > MAX_AST_DEPTH {
            return Err(CompileError::limit(Limit::AstDepth, height, MAX_AST_DEPTH)
                .with_span(Some(self.span_prev())));
        }
        Ok(height)
    }

    fn binary(
        &mut self,
        op: BinaryOp,
        (lhs, lh): Parsed<'a>,
        (rhs, rh): Parsed<'a>,
    ) -> Result<Parsed<'a>, CompileError> {
        let h = self.node(lh.max(rh))?;
        Ok((
            Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            h,
        ))
    }

    /// One comparison at most (non-chaining, matching Python numexpr): `a < b < c` is rejected.
    fn parse_comparison(&mut self) -> Result<Parsed<'a>, CompileError> {
        let lhs = self.parse_bitor()?;
        let op = match self.peek() {
            Some(Token::Lt) => CmpOp::Lt,
            Some(Token::Le) => CmpOp::Le,
            Some(Token::Gt) => CmpOp::Gt,
            Some(Token::Ge) => CmpOp::Ge,
            Some(Token::EqEq) => CmpOp::Eq,
            Some(Token::BangEq) => CmpOp::Ne,
            _ => return Ok(lhs),
        };
        self.pos += 1;
        let (rhs, rh) = self.parse_bitor()?;
        let (lhs, lh) = lhs;
        let h = self.node(lh.max(rh))?;
        Ok((
            Expr::Cmp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            h,
        ))
    }

    fn parse_bitor(&mut self) -> Result<Parsed<'a>, CompileError> {
        let mut lhs = self.parse_bitand()?;
        while matches!(self.peek(), Some(Token::Pipe)) {
            self.pos += 1;
            let rhs = self.parse_bitand()?;
            lhs = self.binary(BinaryOp::BitOr, lhs, rhs)?;
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Parsed<'a>, CompileError> {
        let mut lhs = self.parse_shift()?;
        while matches!(self.peek(), Some(Token::Amp)) {
            self.pos += 1;
            let rhs = self.parse_shift()?;
            lhs = self.binary(BinaryOp::BitAnd, lhs, rhs)?;
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Parsed<'a>, CompileError> {
        let mut lhs = self.parse_add_sub()?;
        loop {
            let op = match self.peek() {
                Some(Token::Shl) => BinaryOp::Shl,
                Some(Token::Shr) => BinaryOp::Shr,
                _ => return Ok(lhs),
            };
            self.pos += 1;
            let rhs = self.parse_add_sub()?;
            lhs = self.binary(op, lhs, rhs)?;
        }
    }

    fn parse_add_sub(&mut self) -> Result<Parsed<'a>, CompileError> {
        let mut lhs = self.parse_term()?;
        loop {
            let op = match self.peek() {
                Some(Token::Plus) => BinaryOp::Add,
                Some(Token::Minus) => BinaryOp::Sub,
                _ => return Ok(lhs),
            };
            self.pos += 1;
            let rhs = self.parse_term()?;
            lhs = self.binary(op, lhs, rhs)?;
        }
    }

    fn parse_term(&mut self) -> Result<Parsed<'a>, CompileError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Token::Star) => BinaryOp::Mul,
                Some(Token::Slash) => BinaryOp::Div,
                Some(Token::SlashSlash) => BinaryOp::FloorDiv,
                Some(Token::Percent) => BinaryOp::Mod,
                _ => return Ok(lhs),
            };
            self.pos += 1;
            let rhs = self.parse_unary()?;
            lhs = self.binary(op, lhs, rhs)?;
        }
    }

    /// Standard math/Python precedence: `-x**2 == -(x**2)` and `2**-3 == 2**(-3)`.
    /// Every recursive path passes through here, so nesting depth is guarded once.
    fn parse_unary(&mut self) -> Result<Parsed<'a>, CompileError> {
        self.depth += 1;
        // Unary `+` and parentheses create no AST node, so node/height limits cannot bound this
        // recursion; clamp the caller-supplied limit to a hard ceiling.
        let limit = self.opts.max_depth.min(MAX_AST_DEPTH);
        if self.depth > limit {
            let err = CompileError::limit(Limit::Nesting, self.depth, limit)
                .with_span(Some(self.span_here()));
            self.depth -= 1;
            return Err(err);
        }
        let res = match self.peek() {
            Some(Token::Minus) => {
                self.pos += 1;
                self.parse_unary().and_then(|p| self.unary(UnaryOp::Neg, p))
            }
            Some(Token::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(Token::Tilde) => {
                self.pos += 1;
                self.parse_unary().and_then(|p| self.unary(UnaryOp::Not, p))
            }
            _ => self.parse_power(),
        };
        self.depth -= 1;
        res
    }

    fn unary(&mut self, op: UnaryOp, (expr, h): Parsed<'a>) -> Result<Parsed<'a>, CompileError> {
        let h = self.node(h)?;
        Ok((
            Expr::Unary {
                op,
                expr: Box::new(expr),
            },
            h,
        ))
    }

    fn parse_power(&mut self) -> Result<Parsed<'a>, CompileError> {
        let base = self.parse_primary()?;
        let is_pow = match self.peek() {
            Some(Token::Pow) => true,
            Some(Token::Caret) if self.opts.allow_caret_pow => true,
            _ => false,
        };
        if is_pow {
            self.pos += 1;
            let rhs = self.parse_unary()?;
            return self.binary(BinaryOp::Pow, base, rhs);
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<Parsed<'a>, CompileError> {
        let tok = self
            .peek()
            .ok_or_else(|| self.error_here("unexpected end of expression".to_string()))?;
        match tok {
            Token::Num {
                value,
                value_f32,
                is_float,
                int_val,
            } => {
                self.pos += 1;
                let h = self.node(0)?;
                Ok((
                    Expr::Num {
                        value,
                        value_f32,
                        is_float,
                        int_val,
                    },
                    h,
                ))
            }
            Token::LParen => {
                self.pos += 1;
                let inner = self.parse_comparison()?;
                if !matches!(self.peek(), Some(Token::RParen)) {
                    return Err(self.error_here("expected ')'".to_string()));
                }
                self.pos += 1;
                Ok(inner)
            }
            Token::Ident(name) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.pos += 1;
                    let mut args = Vec::new();
                    let mut child_h = 0usize;
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            let (arg, h) = self.parse_comparison()?;
                            child_h = child_h.max(h);
                            args.push(arg);
                            if matches!(self.peek(), Some(Token::Comma)) {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        return Err(self.error_here(format!("expected ')' after {name}(...)")));
                    }
                    self.pos += 1;
                    let h = self.node(child_h)?;
                    Ok((Expr::Call { name, args }, h))
                } else {
                    let h = self.node(0)?;
                    Ok((Expr::Ident(name), h))
                }
            }
            other => Err(self.error_here(format!("unexpected {}", describe_token(&other)))),
        }
    }
}

#[cfg(test)]
mod tests;
