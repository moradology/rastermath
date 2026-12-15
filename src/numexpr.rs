//! numexpr-style band math on pixel values: expressions over `b1..bn`, the stacked bands of a
//! pixel, evaluated in double precision as numexpr does.
//!
//! `b1+b2;b2-b1` gives two [`Output`]s. Beyond arithmetic, numexpr's grammar is read as
//! numexpr reads it: comparisons (true is 1), `&`, `|` and `~` (on comparisons, logic; on
//! whole numbers, bits), `//`, `where(c, a, b)`, and its functions of one and two arguments.
//! [`NumexprProgram::arithmetic_only`] says whether a program stays within plain arithmetic
//! and the first math functions.
//!
//! Parsing shares the tile dialect's tokenizer and precedence grammar.
//!
//! ```
//! use rastermath::numexpr::{Kind, NumexprProgram};
//!
//! let prog = NumexprProgram::parse("b1 + b2; b1 > b2", 2).unwrap();
//! assert_eq!(prog.len(), 2);
//! let sum = prog.output(0).unwrap();
//! let gt = prog.output(1).unwrap();
//! assert_eq!((sum.source(), sum.eval(&[3.0, 4.0])), ("b1 + b2", 7.0));
//! assert_eq!((gt.kind(), gt.eval(&[3.0, 4.0])), (Kind::Bool, 0.0));
//! assert_eq!(prog.eval_all(&[3.0, 4.0]), vec![7.0, 0.0]);
//! ```

use crate::ast::{BinaryOp, CmpOp, Expr, ExprDialect, ResolvedCall, UnaryOp, parse_expr, subspan};
use crate::error::{CompileError, CompileErrorKind, Limit};
use crate::math_fast::nan_to_num_f64;
use crate::vm::{eval_sign, maximum, minimum};

/// The longest expression taken, in bytes.
pub const MAX_EXPRESSION_BYTES: usize = 4096;
/// The most `;`-separated results one expression may have.
pub const MAX_RESULTS: usize = 16;

/// A parsed numexpr expression: one [`Output`] per `;`-separated part.
#[derive(Clone)]
pub struct NumexprProgram {
    parts: Vec<Part>,
    /// Whether every part is plain arithmetic and the first math functions.
    arithmetic_only: bool,
}

/// One `;`-separated part.
#[derive(Clone)]
struct Part {
    node: Node,
    source: String,
    kind: Kind,
}

impl std::fmt::Debug for NumexprProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let exprs: Vec<&str> = self.parts.iter().map(|p| p.source.as_str()).collect();
        f.debug_struct("NumexprProgram")
            .field("parts", &exprs)
            .field("arithmetic_only", &self.arithmetic_only)
            .finish_non_exhaustive()
    }
}

/// One result of a [`NumexprProgram`].
#[derive(Clone, Copy)]
pub struct Output<'a>(&'a Part);

impl std::fmt::Debug for Output<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Output")
            .field("source", &self.0.source)
            .field("kind", &self.0.kind)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy)]
enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod { integer: bool },
    FloorDiv { integer: bool },
    Pow,
}

#[derive(Debug, Clone, Copy)]
enum ShiftDir {
    Left,
    Right,
}

#[derive(Debug, Clone)]
enum Node {
    Num(f64),
    /// Keep folded shifts exact when another bitwise operation consumes them.
    Int(i64),
    Band(usize),
    Neg(Box<Node>),
    Arith(ArithOp, Box<Node>, Box<Node>),
    Call(fn(f64) -> f64, Box<Node>),
    /// Anything beyond arithmetic, boxed so that a node stays as small as plain band math,
    /// whose loop over a plane's pixels walks these trees, needs it.
    More(Box<More>),
}

#[derive(Debug, Clone, Copy)]
enum BitOp {
    And,
    Or,
    Xor,
}

#[derive(Debug, Clone, Copy)]
enum Predicate {
    Finite,
    Nan,
    Inf,
}

#[derive(Debug, Clone)]
enum More {
    Call2(fn(f64, f64) -> f64, Node, Node),
    /// A comparison, 1 where it holds and 0 where not.
    Cmp(CmpOp, Node, Node),
    /// A float classification predicate (`isfinite`, `isnan`, `isinf`), 1 where it holds and 0 where not.
    Predicate(Predicate, Node),
    /// `&`, `|`, or `xor`: logic over comparisons/predicates, bits over whole numbers.
    Bits(BitOp, Node, Node),
    /// `<<` or `>>`: bit shifts over whole numbers.
    Shift(ShiftDir, Node, Node),
    /// Logical NOT (`~` over a boolean expression, resolved during lowering): `1.0 - v`.
    LogicalNot(Node),
    /// Bitwise integer two's-complement NOT (`bitnot(x)` or `~` over a numeric expression).
    BitNotInt(Node),
    /// `bit(x, k)`: `1.0` when bit `k` (`0..32`) is set, else `0.0`.
    Bit(Node, Node),
    /// `in(x, v1, ..., vN)`: `1.0` when `x` equals any candidate, else `0.0`.
    In(Node, Box<[Node]>),
    Where(Node, Node, Node),
}

/// The type numexpr gives a result over bands of whole numbers, narrowest first: numpy
/// stacks a program's results in the widest of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    /// Boolean (`0` / `1`).
    Bool,
    /// Whole number.
    Whole,
    /// Double-precision float.
    Double,
}

/// `x` as a whole number for numexpr's bit operations, which take no fractions.
/// Exact integer range of IEEE-754 `f64` (`|x| <= 2^53`).
fn whole(x: f64) -> Option<i64> {
    (x.is_finite() && x.fract() == 0.0 && x.abs() <= 9_007_199_254_740_992.0).then_some(x as i64)
}

/// Result of evaluating a node in the exact 64-bit integer domain, preserving all 64 bits
/// across chained shift/bitwise operations without round-tripping through `f64`.
#[derive(Clone, Copy)]
enum EvalInt {
    /// A band operand was absent or `NaN` (nodata propagation).
    Missing,
    /// Domain error (non-integral, out-of-range float, negative shift count, or `NaN`).
    Invalid,
    /// Exact 64-bit two's-complement integer value.
    Int(i64),
}

/// Evaluated operand that keeps exact 64-bit integers from bitwise/shift expressions
/// without rounding through `f64` before comparisons or `in(...)`.
#[derive(Clone, Copy)]
enum EvalVal {
    Int(i64),
    Float(f64),
}

fn cmp_i64_f64(op: CmpOp, a: i64, b: f64) -> bool {
    if b.is_nan() {
        return op == CmpOp::Ne;
    }
    // 2^63 is exact in f64; every finite f64 in [-2^63, 2^63) truncates into i64 losslessly.
    const TWO_63: f64 = 9_223_372_036_854_775_808.0;
    let ord = if b < -TWO_63 {
        std::cmp::Ordering::Greater
    } else if b >= TWO_63 {
        std::cmp::Ordering::Less
    } else {
        let trunc = b.trunc() as i64;
        a.cmp(&trunc).then_with(|| {
            let frac = b.fract();
            if frac > 0.0 {
                std::cmp::Ordering::Less
            } else if frac < 0.0 {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
    };
    match op {
        CmpOp::Lt => ord.is_lt(),
        CmpOp::Le => ord.is_le(),
        CmpOp::Gt => ord.is_gt(),
        CmpOp::Ge => ord.is_ge(),
        CmpOp::Eq => ord.is_eq(),
        CmpOp::Ne => ord.is_ne(),
    }
}

fn cmp_eval_vals(op: CmpOp, a: EvalVal, b: EvalVal) -> bool {
    match (a, b) {
        (EvalVal::Int(a), EvalVal::Int(b)) => op.eval(a, b),
        (EvalVal::Float(a), EvalVal::Float(b)) => op.eval(a, b),
        (EvalVal::Int(a), EvalVal::Float(b)) => cmp_i64_f64(op, a, b),
        (EvalVal::Float(a), EvalVal::Int(b)) => {
            let flipped = match op {
                CmpOp::Lt => CmpOp::Gt,
                CmpOp::Le => CmpOp::Ge,
                CmpOp::Gt => CmpOp::Lt,
                CmpOp::Ge => CmpOp::Le,
                CmpOp::Eq => CmpOp::Eq,
                CmpOp::Ne => CmpOp::Ne,
            };
            cmp_i64_f64(flipped, b, a)
        }
    }
}

impl Node {
    fn eval(&self, bands: &[f64]) -> Option<f64> {
        Some(match self {
            Node::Num(v) => *v,
            Node::Int(v) => *v as f64,
            // A pixel with fewer bands than the expression was parsed for has no value there.
            Node::Band(i) => return bands.get(*i).copied().filter(|v| !v.is_nan()),
            Node::Neg(a) => -a.eval(bands)?,
            Node::Arith(op, a, b) => {
                let (a, b) = (a.eval(bands)?, b.eval(bands)?);
                match op {
                    ArithOp::Add => a + b,
                    ArithOp::Sub => a - b,
                    ArithOp::Mul => a * b,
                    ArithOp::Div => a / b,
                    // Integer zero division is zero even inside larger expressions.
                    ArithOp::FloorDiv { integer: true } if a == 0.0 || b == 0.0 => 0.0,
                    ArithOp::Mod { integer: true } if b == 0.0 => 0.0,
                    ArithOp::FloorDiv { .. } => {
                        let q = a / b;
                        // Floor the rounded quotient as in numexpr, except when a
                        // strictly negative quotient underflows to signed zero.
                        if q == 0.0 && q.is_sign_negative() && a != 0.0 && b.is_finite() {
                            -1.0
                        } else {
                            q.floor()
                        }
                    }
                    // numexpr's modulo takes the sign of the divisor: (-2) % 3 is 1.
                    ArithOp::Mod { integer } => {
                        let r = a % b;
                        if r == 0.0 {
                            if *integer { 0.0 } else { 0.0_f64.copysign(b) }
                        } else if r.is_sign_negative() != b.is_sign_negative() {
                            r + b
                        } else {
                            r
                        }
                    }
                    ArithOp::Pow => a.powf(b),
                }
            }
            Node::Call(f, a) => f(a.eval(bands)?),
            Node::More(more) => return more.eval(bands),
        })
    }

    fn eval_int(&self, bands: &[f64]) -> EvalInt {
        match self {
            Node::Int(v) => EvalInt::Int(*v),
            Node::More(more) => more.eval_int(bands),
            Node::Neg(a) => match a.eval_int(bands) {
                EvalInt::Missing => EvalInt::Missing,
                EvalInt::Invalid => EvalInt::Invalid,
                EvalInt::Int(v) => v.checked_neg().map_or(EvalInt::Invalid, EvalInt::Int),
            },
            _ => match self.eval(bands) {
                None => EvalInt::Missing,
                Some(v) => whole(v).map_or(EvalInt::Invalid, EvalInt::Int),
            },
        }
    }

    fn eval_val(&self, bands: &[f64]) -> Option<EvalVal> {
        match self {
            Node::Int(v) => Some(EvalVal::Int(*v)),
            Node::Neg(a) => Some(match a.eval_val(bands)? {
                EvalVal::Int(v) => v
                    .checked_neg()
                    .map_or_else(|| EvalVal::Float(-(v as f64)), EvalVal::Int),
                EvalVal::Float(v) => EvalVal::Float(-v),
            }),
            Node::More(more) => match more.as_ref() {
                More::Bits(..) | More::Shift(..) | More::BitNotInt(..) => {
                    match more.eval_int(bands) {
                        EvalInt::Missing => None,
                        EvalInt::Invalid => Some(EvalVal::Float(f64::NAN)),
                        EvalInt::Int(v) => Some(EvalVal::Int(v)),
                    }
                }
                More::Where(c, a, b) => {
                    let c = c.eval(bands)?;
                    if c.is_nan() {
                        Some(EvalVal::Float(f64::NAN))
                    } else if c != 0.0 {
                        a.eval_val(bands)
                    } else {
                        b.eval_val(bands)
                    }
                }
                _ => more.eval(bands).map(EvalVal::Float),
            },
            _ => self.eval(bands).map(EvalVal::Float),
        }
    }
}

impl More {
    /// Evaluate integer-producing `More` nodes directly in `i64` so chained shifts and bitwise
    /// operations preserve bits above `2^53`.
    fn eval_int(&self, bands: &[f64]) -> EvalInt {
        match self {
            More::Bits(op, a, b) => {
                let a = a.eval_int(bands);
                if matches!(a, EvalInt::Missing) {
                    return EvalInt::Missing;
                }
                let b = b.eval_int(bands);
                if matches!(b, EvalInt::Missing) {
                    return EvalInt::Missing;
                }
                match (a, b) {
                    (EvalInt::Int(a), EvalInt::Int(b)) => EvalInt::Int(match op {
                        BitOp::And => a & b,
                        BitOp::Or => a | b,
                        BitOp::Xor => a ^ b,
                    }),
                    _ => EvalInt::Invalid,
                }
            }
            More::Shift(dir, a, b) => {
                let a = a.eval_int(bands);
                if matches!(a, EvalInt::Missing) {
                    return EvalInt::Missing;
                }
                let b = b.eval_int(bands);
                if matches!(b, EvalInt::Missing) {
                    return EvalInt::Missing;
                }
                match (a, b) {
                    (EvalInt::Int(a), EvalInt::Int(b)) if b >= 0 => {
                        if b >= 64 {
                            EvalInt::Int(if matches!(dir, ShiftDir::Left) || a >= 0 {
                                0
                            } else {
                                -1
                            })
                        } else {
                            EvalInt::Int(match dir {
                                ShiftDir::Left => a.wrapping_shl(b as u32),
                                ShiftDir::Right => a.wrapping_shr(b as u32),
                            })
                        }
                    }
                    _ => EvalInt::Invalid,
                }
            }
            More::BitNotInt(a) => match a.eval_int(bands) {
                EvalInt::Missing => EvalInt::Missing,
                EvalInt::Invalid => EvalInt::Invalid,
                EvalInt::Int(v) => EvalInt::Int(!v),
            },
            More::Where(c, a, b) => {
                let Some(c) = c.eval(bands) else {
                    return EvalInt::Missing;
                };
                if c.is_nan() {
                    EvalInt::Invalid
                } else if c != 0.0 {
                    a.eval_int(bands)
                } else {
                    b.eval_int(bands)
                }
            }
            _ => match self.eval(bands) {
                None => EvalInt::Missing,
                Some(v) => whole(v).map_or(EvalInt::Invalid, EvalInt::Int),
            },
        }
    }

    /// [`Node::eval`] for what goes beyond arithmetic and the first functions: worked out
    /// apart, and never folded into that loop.
    #[inline(never)]
    fn eval(&self, bands: &[f64]) -> Option<f64> {
        Some(match self {
            More::Call2(f, a, b) => f(a.eval(bands)?, b.eval(bands)?),
            More::Cmp(op, a, b) => {
                let (a, b) = (a.eval_val(bands)?, b.eval_val(bands)?);
                f64::from(u8::from(cmp_eval_vals(*op, a, b)))
            }
            More::Predicate(pred, a) => {
                let v = a.eval(bands).unwrap_or(f64::NAN);
                let holds = match pred {
                    Predicate::Finite => v.is_finite(),
                    Predicate::Nan => v.is_nan(),
                    Predicate::Inf => v.is_infinite(),
                };
                f64::from(u8::from(holds))
            }
            More::Bits(..) | More::Shift(..) | More::BitNotInt(..) => match self.eval_int(bands) {
                EvalInt::Missing => return None,
                EvalInt::Invalid => f64::NAN,
                EvalInt::Int(v) => v as f64,
            },
            More::LogicalNot(a) => {
                let v = a.eval(bands)?;
                if v.is_nan() { v } else { 1.0 - v }
            }
            More::Bit(x, k) => {
                let x = x.eval_int(bands);
                if matches!(x, EvalInt::Missing) {
                    return None;
                }
                let k = k.eval_int(bands);
                if matches!(k, EvalInt::Missing) {
                    return None;
                }
                match (x, k) {
                    (EvalInt::Int(x), EvalInt::Int(k)) if (0..32).contains(&k) => {
                        f64::from(u8::from(((x >> k) & 1) != 0))
                    }
                    _ => f64::NAN,
                }
            }
            More::In(x, vals) => {
                let xv = x.eval_val(bands)?;
                if matches!(xv, EvalVal::Float(v) if v.is_nan()) {
                    f64::NAN
                } else if vals.iter().any(|v| {
                    v.eval_val(bands)
                        .is_some_and(|vv| cmp_eval_vals(CmpOp::Eq, xv, vv))
                }) {
                    1.0
                } else {
                    0.0
                }
            }
            More::Where(c, a, b) => {
                let c = c.eval(bands)?;
                if c.is_nan() {
                    f64::NAN
                } else if c != 0.0 {
                    a.eval(bands)?
                } else {
                    b.eval(bands)?
                }
            }
        })
    }
}

impl NumexprProgram {
    /// Parse `src` for a pixel of `band_count` stacked bands.
    pub fn parse(src: &str, band_count: usize) -> Result<Self, CompileError> {
        // An expression comes from a URL: its length, its results and its nesting are held
        // to what band math needs, so that none of them can be used against the server.
        if src.len() > MAX_EXPRESSION_BYTES {
            return Err(CompileError::limit(
                Limit::SourceBytes,
                src.len(),
                MAX_EXPRESSION_BYTES,
            ));
        }
        let mut parts = Vec::new();
        let mut arithmetic_only = true;
        for part in src.split(';').map(str::trim).filter(|p| !p.is_empty()) {
            let at = subspan(src, part).map_or(0, |r| r.start);
            if parts.len() == MAX_RESULTS {
                return Err(
                    CompileError::limit(Limit::Results, MAX_RESULTS + 1, MAX_RESULTS)
                        .with_span(Some(at..at + part.len())),
                );
            }
            let ast = parse_expr(part, ExprDialect::PointF64.parse_options())
                .map_err(|e| e.offset(at))?;
            let mut lowerer = Lowerer {
                src,
                bands: band_count,
                extended: false,
            };
            let (node, kind) = lowerer.lower(&ast)?;
            arithmetic_only &= !lowerer.extended;
            parts.push(Part {
                node,
                source: part.to_string(),
                kind: kind.output(),
            });
        }
        if parts.is_empty() {
            return Err(CompileError::syntax("empty expression").with_span(Some(0..src.len())));
        }
        Ok(Self {
            parts,
            arithmetic_only,
        })
    }

    /// Whether every part is plain arithmetic and the first math functions (`sqrt`, `log`,
    /// `floor`, ...), whose result type band math can read from the text alone. Comparisons,
    /// bit operations, `//`, `where` and the like make this false.
    #[inline]
    pub fn arithmetic_only(&self) -> bool {
        self.arithmetic_only
    }

    /// The type of the results stacked, over bands of whole numbers, as numexpr and numpy
    /// give it: bools if every result is a comparison, doubles if any is, whole otherwise.
    #[inline]
    pub fn kind(&self) -> Kind {
        self.parts
            .iter()
            .map(|p| p.kind)
            .max()
            .unwrap_or(Kind::Double)
    }

    /// The results, in source order.
    #[inline]
    pub fn outputs(&self) -> impl ExactSizeIterator<Item = Output<'_>> {
        self.parts.iter().map(Output)
    }

    /// Number of `;`-separated outputs (`1..=MAX_RESULTS`).
    #[inline]
    pub fn len(&self) -> usize {
        self.parts.len()
    }

    /// Always `false` for a parsed program (provided alongside [`Self::len`]).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// The `index`-th output, or `None` if `index >= self.len()`.
    #[inline]
    pub fn output(&self, index: usize) -> Option<Output<'_>> {
        self.parts.get(index).map(Output)
    }

    /// Evaluate every output for one pixel (`bands[i]` is band `b{i+1}`), returning results in
    /// source order.
    #[inline]
    pub fn eval_all(&self, bands: &[f64]) -> Vec<f64> {
        self.parts.iter().map(|p| Output(p).eval(bands)).collect()
    }

    /// Evaluate every output for one pixel (`bands[i]` is band `b{i+1}`) into
    /// `out[..self.len()]`.
    ///
    /// # Panics
    ///
    /// If `out.len() < self.len()`.
    #[inline]
    pub fn eval_all_into(&self, bands: &[f64], out: &mut [f64]) {
        assert!(
            out.len() >= self.parts.len(),
            "NumexprProgram::eval_all_into: output holds {} slots, needs {}",
            out.len(),
            self.parts.len()
        );
        for (dst, part) in out.iter_mut().zip(&self.parts) {
            *dst = Output(part).eval(bands);
        }
    }
}

impl<'a> Output<'a> {
    /// The text of this part, as written (trimmed).
    #[inline]
    pub fn source(&self) -> &'a str {
        &self.0.source
    }

    /// The numexpr result type of this part.
    #[inline]
    pub fn kind(&self) -> Kind {
        self.0.kind
    }

    /// This result for one pixel (`bands[i]` is band `b{i+1}`); a band that is absent or
    /// `NaN` is nodata and propagates through evaluated operands.
    ///
    /// Unselected `where(c, a, b)` branches are not evaluated (so a missing band in an
    /// unselected branch does not contaminate the result). Predicates (`isnan`, `isfinite`,
    /// `isinf`) intentionally observe missing values and return `0.0`/`1.0`, and missing
    /// candidates in `in(x, v1, ...)` never match (matching [`Program`](crate::Program)).
    ///
    /// # Division-by-zero / non-finite policy
    ///
    /// When evaluation completes without propagating a missing/nodata input (including
    /// infinite inputs) and arithmetic or a domain error produces a non-finite result
    /// (`1/0`, `-1/0`, `0/0`, `sqrt(-1)`), this evaluator applies NumPy's `nan_to_num`
    /// (`0/0` -> `0.0`, `+inf` -> `f64::MAX`, `-inf` -> `f64::MIN`) for rio-tiler / TiTiler
    /// parity. For `//` and `%` between integer expressions (e.g. two `where` calls with
    /// integer branches), a zero divisor yields zero before any enclosing operation.
    /// Band values are floating-point inputs even when [`Output::kind`] reports the
    /// type over whole-number bands as [`Kind::Whole`].
    #[inline]
    pub fn eval(&self, bands: &[f64]) -> f64 {
        let Some(v) = self.0.node.eval(bands) else {
            return f64::NAN;
        };
        if v.is_finite() { v } else { nan_to_num_f64(v) }
    }
}

/// `b3` (or `B3`, as rio-tiler takes it) -> `Some(2)`.
fn band_index(ident: &str) -> Option<usize> {
    let n: usize = ident.strip_prefix(['b', 'B'])?.parse().ok()?;
    n.checked_sub(1)
}

/// Exact integer range of IEEE-754 `f64` (`[-2^53, 2^53]`).
const MAX_EXACT_F64_INT: i64 = 1_i64 << 53;

/// The exact value of a constant whole-number expression (integer literals combined with
/// unary `-`, arithmetic and shifts), or `None` if it reads a band, a float, anything
/// else, or any intermediate result leaves `[-2^53, 2^53]` (where runtime `f64` evaluation
/// could round and disagree with exact integer arithmetic).
fn const_int(expr: &Expr<'_>) -> Option<i64> {
    let check_exact = |v: i64| (v.unsigned_abs() <= MAX_EXACT_F64_INT as u64).then_some(v);
    match expr {
        Expr::Num {
            value,
            is_float: false,
            ..
        } => (value.fract() == 0.0 && value.abs() <= MAX_EXACT_F64_INT as f64)
            .then_some(*value as i64),
        Expr::Unary {
            op: UnaryOp::Neg,
            expr,
        } => const_int(expr)
            .and_then(i64::checked_neg)
            .and_then(check_exact),
        Expr::Binary { op, lhs, rhs } => {
            let (a, b) = (const_int(lhs)?, const_int(rhs)?);
            let res = match op {
                BinaryOp::Add => a.checked_add(b),
                BinaryOp::Sub => a.checked_sub(b),
                BinaryOp::Mul => a.checked_mul(b),
                BinaryOp::Pow => a.checked_pow(u32::try_from(b).ok()?),
                BinaryOp::Shl if (0..=53).contains(&b) => a.checked_mul(1 << b),
                BinaryOp::Shr if b >= 0 => Some(a >> b.min(63)),
                _ => None,
            }?;
            check_exact(res)
        }
        _ => None,
    }
}

/// Python folds constant shifts before numexpr converts the result to a
/// float. Keep a chain as a coefficient and a count of trailing zero bits,
/// so even `1 << 64 >> 64` works without allocating a big integer.
fn const_shift(left: bool, lhs: &Expr<'_>, rhs: &Expr<'_>) -> Option<(i64, i64)> {
    let (a, bits) = match lhs {
        Expr::Binary {
            op: BinaryOp::Shl,
            lhs,
            rhs,
        } => const_shift(true, lhs, rhs)?,
        Expr::Binary {
            op: BinaryOp::Shr,
            lhs,
            rhs,
        } => const_shift(false, lhs, rhs)?,
        _ => (const_int(lhs)?, 0),
    };
    let count = const_int(rhs)?;
    if count < 0 {
        return None;
    }
    if left {
        Some((a, bits.checked_add(count)?))
    } else if count <= bits {
        Some((a, bits - count))
    } else {
        Some((a >> (count - bits).min(63), 0))
    }
}

fn shifted_constant(a: i64, bits: i64) -> Node {
    if a == 0 {
        return Node::Int(0);
    }
    if bits < 64
        && let Ok(n) = i64::try_from(i128::from(a) << bits)
    {
        return Node::Int(n);
    }
    // Larger shifts overflow f64 at 1024 bits, independently of the coefficient.
    Node::Num(a as f64 * 2.0_f64.powi(bits.min(1024) as i32))
}

struct Lowerer<'s> {
    /// The whole source, for spans.
    src: &'s str,
    bands: usize,
    extended: bool,
}

// Public Kind describes the result *over whole-number bands*. At evaluation
// time the bands are f64, even when the pixel value happens to be integral.
// Track this distinction through arithmetic and where's result branches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Dtype {
    Bool,
    Whole,
    Band,
    Double,
}

impl Dtype {
    // Bitwise operations require whole operands even for f64 band reads.
    fn bitwise(self) -> Self {
        if self == Self::Band {
            Self::Whole
        } else {
            self
        }
    }

    fn output(self) -> Kind {
        match self {
            Self::Bool => Kind::Bool,
            Self::Whole | Self::Band => Kind::Whole,
            Self::Double => Kind::Double,
        }
    }
}

impl Lowerer<'_> {
    /// Lower an AST node into `(node, kind)`.
    ///
    /// `kind == Dtype::Bool` tracks boolean expressions during lowering (matching
    /// [`ResolvedCall::returns_bool`] in [`crate::vm`]), resolving unary `~` to
    /// [`More::LogicalNot`] vs [`More::BitNotInt`] at compile time rather than walking the
    /// tree per pixel.
    fn lower(&mut self, expr: &Expr<'_>) -> Result<(Node, Dtype), CompileError> {
        match expr {
            Expr::Num {
                value, is_float, ..
            } => Ok((
                Node::Num(*value),
                if *is_float {
                    Dtype::Double
                } else {
                    Dtype::Whole
                },
            )),
            Expr::Ident(ident) => match band_index(ident).filter(|n| *n < self.bands) {
                Some(n) => Ok((Node::Band(n), Dtype::Band)),
                None => Err(CompileError::new(
                    CompileErrorKind::UnknownIdentifier,
                    format!("Invalid band/asset name '{ident}'"),
                )
                .with_span(subspan(self.src, ident))),
            },
            Expr::Unary { op, expr } => {
                let (inner, k) = self.lower(expr)?;
                match op {
                    UnaryOp::Neg => Ok((Node::Neg(Box::new(inner)), k.max(Dtype::Whole))),
                    UnaryOp::Not => {
                        self.extended = true;
                        let more = if k == Dtype::Bool {
                            More::LogicalNot(inner)
                        } else {
                            More::BitNotInt(inner)
                        };
                        Ok((Node::More(Box::new(more)), k.bitwise()))
                    }
                }
            }
            Expr::Binary { op, lhs, rhs } => {
                let (l, lk) = self.lower(lhs)?;
                // numexpr rewrites a literal half power to sqrt, preserving negative zero.
                if *op == BinaryOp::Pow && matches!(rhs.as_ref(), Expr::Num { value: 0.5, .. }) {
                    return Ok((Node::Call(f64::sqrt, Box::new(l)), Dtype::Double));
                }
                let (r, rk) = self.lower(rhs)?;
                let jk = lk.max(rk);
                let plain = match op {
                    BinaryOp::Add => Some((ArithOp::Add, jk.max(Dtype::Whole))),
                    BinaryOp::Sub => Some((ArithOp::Sub, jk.max(Dtype::Whole))),
                    BinaryOp::Mul => Some((ArithOp::Mul, jk.max(Dtype::Whole))),
                    BinaryOp::Div => Some((ArithOp::Div, Dtype::Double)),
                    BinaryOp::Mod | BinaryOp::FloorDiv => {
                        let integer = jk <= Dtype::Whole;
                        let arith = if *op == BinaryOp::FloorDiv {
                            self.extended = true;
                            ArithOp::FloorDiv { integer }
                        } else {
                            ArithOp::Mod { integer }
                        };
                        Some((arith, jk.max(Dtype::Whole)))
                    }
                    // A whole base stays whole only under an exponent provably >= 0
                    // (a nonnegative integer constant, or a boolean); `b1 ** -1` and
                    // `b1 ** b2` can yield fractions, so they are doubles.
                    BinaryOp::Pow => {
                        let nonneg_exp = rk == Dtype::Bool
                            || (rk == Dtype::Whole && const_int(rhs).is_some_and(|v| v >= 0));
                        let kind = if nonneg_exp {
                            jk.max(Dtype::Whole)
                        } else {
                            Dtype::Double
                        };
                        Some((ArithOp::Pow, kind))
                    }
                    _ => None,
                };
                if let Some((arith, kind)) = plain {
                    return Ok((Node::Arith(arith, Box::new(l), Box::new(r)), kind));
                }
                let resolved = match op {
                    BinaryOp::BitAnd => ResolvedCall::BitAnd,
                    BinaryOp::BitOr => ResolvedCall::BitOr,
                    BinaryOp::Shl => ResolvedCall::Shl,
                    BinaryOp::Shr => ResolvedCall::Shr,
                    _ => unreachable!(),
                };
                if let Some(folded) = self.fold_shift(resolved, lhs, rhs) {
                    return Ok(folded);
                }
                Ok(lower_pilot_binary(
                    resolved,
                    l,
                    lk,
                    r,
                    rk,
                    &mut self.extended,
                ))
            }
            Expr::Cmp { op, lhs, rhs } => {
                let (l, _) = self.lower(lhs)?;
                let (r, _) = self.lower(rhs)?;
                self.extended = true;
                Ok((Node::More(Box::new(More::Cmp(*op, l, r))), Dtype::Bool))
            }
            Expr::Call { name, args } => self.lower_call(name, args),
        }
    }

    fn fold_shift(
        &mut self,
        call: ResolvedCall,
        lhs: &Expr<'_>,
        rhs: &Expr<'_>,
    ) -> Option<(Node, Dtype)> {
        let left = match call {
            ResolvedCall::Shl => true,
            ResolvedCall::Shr => false,
            _ => return None,
        };
        let (a, bits) = const_shift(left, lhs, rhs)?;
        self.extended = true;
        Some((shifted_constant(a, bits), Dtype::Whole))
    }

    fn lower_call(
        &mut self,
        ident: &str,
        raw_args: &[Expr<'_>],
    ) -> Result<(Node, Dtype), CompileError> {
        let resolved = ExprDialect::PointF64
            .resolve_call(ident, raw_args.len())
            .map_err(|e| e.with_span(subspan(self.src, ident)))?;
        if let [lhs, rhs] = raw_args
            && let Some(folded) = self.fold_shift(resolved, lhs, rhs)
        {
            return Ok(folded);
        }
        // numexpr folds trunc(integer constant) with NumPy before array promotion.
        if resolved == ResolvedCall::Trunc
            && let Some(n) = const_int(&raw_args[0])
        {
            self.extended = true;
            return Ok((Node::Int(n), Dtype::Whole));
        }
        let mut args = Vec::with_capacity(raw_args.len());
        let mut kinds = [Dtype::Double; 3];
        let mut arg_bools = [false; 3];
        for (i, a) in raw_args.iter().enumerate() {
            let (node, kind) = self.lower(a)?;
            args.push(node);
            if i < kinds.len() {
                kinds[i] = kind;
                arg_bools[i] = kind == Dtype::Bool;
            }
        }

        if let Some((node, kind)) =
            lower_pilot_call(resolved, &mut args, &kinds, &mut self.extended)
        {
            debug_assert_eq!(
                kind == Dtype::Bool,
                resolved.returns_bool(&arg_bools[..raw_args.len().min(3)])
            );
            return Ok((node, kind));
        }

        type UnaryFn = fn(f64) -> f64;
        let unary: Option<(UnaryFn, bool)> = match resolved {
            // PointF64-only extended unary math functions.
            ResolvedCall::Arcsinh => Some((f64::asinh, true)),
            ResolvedCall::Arccosh => Some((f64::acosh, true)),
            ResolvedCall::Arctanh => Some((f64::atanh, true)),
            ResolvedCall::Real => Some((|x| x, true)),
            // One where the argument has a value; nowhere, as everything, where it has none.
            ResolvedCall::OnesLike => Some((|x| if x.is_nan() { x } else { 1.0 }, true)),
            _ => None,
        };
        let (node, kind) = if let Some((function, is_extended)) = unary {
            self.extended |= is_extended;
            let arg = args.pop().unwrap_or(Node::Num(f64::NAN));
            (Node::Call(function, Box::new(arg)), Dtype::Double)
        } else {
            self.extended = true;
            let (more, kind) = match resolved {
                ResolvedCall::IsFinite | ResolvedCall::IsNan | ResolvedCall::IsInf => {
                    let pred = match resolved {
                        ResolvedCall::IsFinite => Predicate::Finite,
                        ResolvedCall::IsNan => Predicate::Nan,
                        _ => Predicate::Inf,
                    };
                    let arg = args.pop().unwrap_or(Node::Num(f64::NAN));
                    (More::Predicate(pred, arg), Dtype::Bool)
                }
                ResolvedCall::Fmod | ResolvedCall::Hypot => {
                    let b = args.pop().unwrap_or(Node::Num(f64::NAN));
                    let a = args.pop().unwrap_or(Node::Num(f64::NAN));
                    let f: fn(f64, f64) -> f64 = if resolved == ResolvedCall::Hypot {
                        f64::hypot
                    } else {
                        |a, b| a % b
                    };
                    (More::Call2(f, a, b), Dtype::Double)
                }
                ResolvedCall::Where => {
                    let b = args.pop().unwrap_or(Node::Num(f64::NAN));
                    let a = args.pop().unwrap_or(Node::Num(f64::NAN));
                    let c = args.pop().unwrap_or(Node::Num(f64::NAN));
                    (More::Where(c, a, b), kinds[1].max(kinds[2]))
                }
                ResolvedCall::In(_) => {
                    let x = args.remove(0);
                    (More::In(x, args.into_boxed_slice()), Dtype::Bool)
                }
                _ => unreachable!("rejected by ExprDialect::PointF64::resolve_call"),
            };
            (Node::More(Box::new(more)), kind)
        };
        debug_assert_eq!(
            kind == Dtype::Bool,
            resolved.returns_bool(&arg_bools[..raw_args.len().min(3)])
        );
        Ok((node, kind))
    }
}

macro_rules! pilot_point_kind {
    (SignKind, $kinds:ident) => {
        if $kinds[0] == Dtype::Bool {
            Dtype::Double
        } else {
            $kinds[0]
        }
    };
    (AlwaysDouble, $kinds:ident) => {
        Dtype::Double
    };
    (AlwaysBool, $kinds:ident) => {
        Dtype::Bool
    };
    (JoinWhole, $kinds:ident) => {
        $kinds[0].max($kinds[1]).bitwise().max(Dtype::Whole)
    };
    (JoinWhole1, $kinds:ident) => {
        $kinds[0].bitwise().max(Dtype::Whole)
    };
    (JoinOperands, $kinds:ident) => {
        $kinds[0].max($kinds[1]).bitwise()
    };
}

macro_rules! pilot_point_node {
    (UnaryFn($func:path), $args:ident) => {{
        let a = $args.pop().unwrap_or(Node::Num(f64::NAN));
        Node::Call($func, Box::new(a))
    }};
    (BitNotInt(), $args:ident) => {{
        let a = $args.pop().unwrap_or(Node::Num(f64::NAN));
        Node::More(Box::new(More::BitNotInt(a)))
    }};
    (BinaryFn($func:path), $args:ident) => {{
        let b = $args.pop().unwrap_or(Node::Num(f64::NAN));
        let a = $args.pop().unwrap_or(Node::Num(f64::NAN));
        Node::More(Box::new(More::Call2($func, a, b)))
    }};
    (BitOp($bit_op:ident), $args:ident) => {{
        let b = $args.pop().unwrap_or(Node::Num(f64::NAN));
        let a = $args.pop().unwrap_or(Node::Num(f64::NAN));
        Node::More(Box::new(More::Bits(BitOp::$bit_op, a, b)))
    }};
    (Shift($dir:ident), $args:ident) => {{
        let b = $args.pop().unwrap_or(Node::Num(f64::NAN));
        let a = $args.pop().unwrap_or(Node::Num(f64::NAN));
        Node::More(Box::new(More::Shift(ShiftDir::$dir, a, b)))
    }};
    (Bit(), $args:ident) => {{
        let b = $args.pop().unwrap_or(Node::Num(f64::NAN));
        let a = $args.pop().unwrap_or(Node::Num(f64::NAN));
        Node::More(Box::new(More::Bit(a, b)))
    }};
}

macro_rules! pilot_point_binary_arm {
    (TileOnly(), $($rest:tt)*) => {
        unreachable!("tile-only call in point dialect")
    };
    (UnaryFn($func:path), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {
        unreachable!("unary pilot op cannot be lowered as binary")
    };
    (BitNotInt(), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {
        unreachable!("unary pilot op cannot be lowered as binary")
    };
    (BinaryFn($func:path), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {{
        *$extended |= !$point_plain;
        (
            Node::More(Box::new(More::Call2($func, $a, $b))),
            pilot_point_kind!($result_kind, $kinds),
        )
    }};
    (BitOp($bit_op:ident), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {{
        *$extended |= !$point_plain;
        (
            Node::More(Box::new(More::Bits(BitOp::$bit_op, $a, $b))),
            pilot_point_kind!($result_kind, $kinds),
        )
    }};
    (Shift($dir:ident), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {{
        *$extended |= !$point_plain;
        (
            Node::More(Box::new(More::Shift(ShiftDir::$dir, $a, $b))),
            pilot_point_kind!($result_kind, $kinds),
        )
    }};
    (Bit(), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {{
        *$extended |= !$point_plain;
        (
            Node::More(Box::new(More::Bit($a, $b))),
            pilot_point_kind!($result_kind, $kinds),
        )
    }};
}

macro_rules! pilot_point_call {
    (TileOnly(), $($rest:tt)*) => { None };
    ($binding:ident($($arg:tt)*), $plain:literal, $kind:ident, $args:ident, $kinds:ident, $extended:ident) => {{
        *$extended |= !$plain;
        Some((pilot_point_node!($binding($($arg)*), $args), pilot_point_kind!($kind, $kinds)))
    }};
}

macro_rules! define_pilot_point_lowering {
    (
        $($variant:ident $(as $call:ident)?: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        fn lower_pilot_call(
            resolved: ResolvedCall,
            args: &mut Vec<Node>,
            kinds: &[Dtype; 3],
            extended: &mut bool,
        ) -> Option<(Node, Dtype)> {
            match resolved {
                $(
                    crate::ast::resolved_call!($variant $(as $call)?) => {
                        pilot_point_call!($point_kind($($point_arg)*), $point_plain, $result_kind, args, kinds, extended)
                    }
                )*
                _ => None,
            }
        }

        fn lower_pilot_binary(
            resolved: ResolvedCall,
            a: Node,
            lk: Dtype,
            b: Node,
            rk: Dtype,
            extended: &mut bool,
        ) -> (Node, Dtype) {
            let kinds = [lk, rk, Dtype::Double];
            match resolved {
                $(
                    crate::ast::resolved_call!($variant $(as $call)?) => pilot_point_binary_arm!(
                        $point_kind($($point_arg)*),
                        $point_plain,
                        $result_kind,
                        a,
                        b,
                        kinds,
                        extended
                    ),
                )*
                _ => unreachable!("non-pilot op passed to lower_pilot_binary"),
            }
        }
    };
}

crate::ops::with_pilot_expr_ops!(define_pilot_point_lowering);

#[cfg(test)]
mod tests;
