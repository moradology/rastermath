//! Constant expression recognition and bounded integer arithmetic for shifts.
use super::{BinaryOp, Expr, ExprDialect, Node, ResolvedCall, UnaryOp};

/// Python evaluates operators on literals before numexpr sees the expression.
/// A function call goes through numexpr even when all its arguments are literals.
pub(super) fn is_python_constant(expr: &Expr<'_>) -> bool {
    match expr {
        Expr::Num { .. } => true,
        Expr::Unary { expr, .. } => is_python_constant(expr),
        Expr::Binary { lhs, rhs, .. } | Expr::Cmp { lhs, rhs, .. } => {
            is_python_constant(lhs) && is_python_constant(rhs)
        }
        Expr::Ident(_) | Expr::Call { .. } => false,
    }
}

// The parser stores literals as f64. Do not infer low bits from rounded literals.
const MAX_EXACT: i128 = 1 << 53;

/// An odd signed coefficient times a power of two (zero has no trailing bits).
/// Space is independent of the shift count. If a dense intermediate won't fit,
/// decline the fold and leave the operation to the normal evaluator.
#[derive(Clone, Copy)]
struct Int {
    coeff: i128,
    bits: u64,
}

impl Int {
    fn new(coeff: i128, bits: u64) -> Option<Self> {
        if coeff == 0 {
            return Some(Self { coeff, bits: 0 });
        }
        let zeros = coeff.trailing_zeros();
        Some(Self {
            coeff: coeff >> zeros,
            bits: bits.checked_add(u64::from(zeros))?,
        })
    }

    fn aligned(self, common_bits: u64) -> Option<i128> {
        // checked_shl checks the count only. Check for discarded data as well.
        let bits = u32::try_from(self.bits - common_bits).ok()?;
        let n = self.coeff.checked_shl(bits)?;
        (n >> bits == self.coeff).then_some(n)
    }

    fn binary(self, op: BinaryOp, rhs: Self) -> Option<Self> {
        let (a, b) = (self.coeff, rhs.coeff);
        match op {
            BinaryOp::Shl => Self::new(a, self.bits.checked_add(rhs.aligned(0)?.try_into().ok()?)?),
            BinaryOp::Shr => {
                let count = u64::try_from(rhs.aligned(0)?).ok()?;
                if count <= self.bits {
                    Self::new(a, self.bits - count)
                } else {
                    Self::new(a >> (count - self.bits).min(127), 0)
                }
            }
            BinaryOp::Mul => Self::new(a.checked_mul(b)?, self.bits.checked_add(rhs.bits)?),
            BinaryOp::Pow => {
                let exp = u32::try_from(rhs.aligned(0)?).ok()?;
                Self::new(a.checked_pow(exp)?, self.bits.checked_mul(u64::from(exp))?)
            }
            // Exact division can keep even very large shifts symbolic.
            BinaryOp::FloorDiv | BinaryOp::Mod
                if self.bits >= rhs.bits && a.checked_rem(b)? == 0 =>
            {
                if op == BinaryOp::Mod {
                    Self::new(0, 0)
                } else {
                    Self::new(a.checked_div(b)?, self.bits - rhs.bits)
                }
            }
            BinaryOp::Add | BinaryOp::Sub if b == 0 => Some(self),
            BinaryOp::Add if a == 0 => Some(rhs),
            BinaryOp::Sub if a == 0 => Self::new(b.checked_neg()?, rhs.bits),
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::FloorDiv | BinaryOp::Mod => {
                // Factor out the common power of two before aligning the operands.
                let bits = self.bits.min(rhs.bits);
                let a = self.aligned(bits)?;
                let b = rhs.aligned(bits)?;
                match op {
                    BinaryOp::Add => Self::new(a.checked_add(b)?, bits),
                    BinaryOp::Sub => Self::new(a.checked_sub(b)?, bits),
                    _ => {
                        // Rust truncates toward zero. Python rounds down and gives
                        // the remainder the divisor's sign.
                        let r = a.checked_rem(b)?;
                        let adjust = r != 0 && (r < 0) != (b < 0);
                        if op == BinaryOp::Mod {
                            Self::new(if adjust { r + b } else { r }, bits)
                        } else {
                            Self::new(a.checked_div(b)?.checked_sub(i128::from(adjust))?, 0)
                        }
                    }
                }
            }
            _ => None,
        }
    }

    fn node(self) -> Node {
        if let Some(n) = self.aligned(0).and_then(|n| i64::try_from(n).ok()) {
            return Node::Int(n);
        }
        Node::Num(self.coeff as f64 * 2.0_f64.powi(self.bits.min(1024) as i32))
    }
}

#[derive(Default)]
struct Fold {
    shifted: bool,
    wide: bool,
}

impl Fold {
    fn eval(&mut self, expr: &Expr<'_>) -> Option<Int> {
        let n = match expr {
            Expr::Num {
                value,
                is_float: false,
                ..
            } if value.abs() <= MAX_EXACT as f64 => Int::new(*value as i128, 0)?,
            Expr::Unary {
                op: UnaryOp::Neg,
                expr,
            } => {
                let n = self.eval(expr)?;
                Int::new(n.coeff.checked_neg()?, n.bits)?
            }
            Expr::Binary { op, lhs, rhs } => {
                self.shifted |= matches!(op, BinaryOp::Shl | BinaryOp::Shr);
                self.eval(lhs)?.binary(*op, self.eval(rhs)?)?
            }
            Expr::Call { name, args } => {
                let [lhs, rhs] = args.as_slice() else {
                    return None;
                };
                let op = match ExprDialect::PointF64.resolve_call(name, 2).ok()? {
                    ResolvedCall::Shl => BinaryOp::Shl,
                    ResolvedCall::Shr => BinaryOp::Shr,
                    _ => return None,
                };
                self.shifted = true;
                self.eval(lhs)?.binary(op, self.eval(rhs)?)?
            }
            _ => return None,
        };
        if !self.shifted {
            self.wide |= n
                .aligned(0)
                .is_none_or(|v| v.unsigned_abs() > MAX_EXACT as u128);
        }
        Some(n)
    }
}

pub(super) fn shifted(expr: &Expr<'_>) -> Option<Node> {
    let mut fold = Fold::default();
    let n = fold.eval(expr)?;
    fold.shifted.then(|| n.node())
}

/// Power inference and trunc must agree with runtime f64 arithmetic when
/// the expression isn't being folded as a constant shift.
pub(super) fn const_int(expr: &Expr<'_>) -> Option<i64> {
    let mut fold = Fold::default();
    let n = fold.eval(expr)?;
    if fold.wide && !fold.shifted {
        return None;
    }
    n.aligned(0)?.try_into().ok()
}
