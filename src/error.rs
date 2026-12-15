//! Structured errors for compilation ([`CompileError`]), evaluation ([`EvalError`]) and GPU
//! eligibility ([`GpuUnsupported`]).

use std::borrow::Cow;
use std::fmt;
use std::ops::Range;

use crate::vm::Band;
use crate::wire::Op;

/// Why an expression or a piece of bytecode was rejected.
///
/// [`kind`](Self::kind) is the machine-readable category, [`span`](Self::span) the byte range
/// of the offending source text when there is one, and [`Display`](fmt::Display) a
/// human-readable message.
///
/// ```
/// use rastermath::{CompileErrorKind, Program};
///
/// let err = Program::compile("b1 + foo").unwrap_err();
/// assert!(matches!(err.kind(), CompileErrorKind::UnknownIdentifier));
/// assert_eq!(err.span(), Some(5..8));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CompileError {
    kind: CompileErrorKind,
    span: Option<Range<usize>>,
    message: Cow<'static, str>,
}

impl CompileError {
    pub(crate) fn new(kind: CompileErrorKind, message: impl Into<Cow<'static, str>>) -> Self {
        Self {
            kind,
            span: None,
            message: message.into(),
        }
    }

    pub(crate) fn syntax(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(CompileErrorKind::Syntax, message)
    }

    pub(crate) fn bytecode(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(CompileErrorKind::InvalidBytecode, message)
    }

    pub(crate) fn limit(what: Limit, got: usize, max: usize) -> Self {
        #[cfg(kani)]
        let message = String::new();
        #[cfg(not(kani))]
        let message = format!("{what} ({got}) exceeds limit ({max})");
        Self::new(CompileErrorKind::LimitExceeded { what, got, max }, message)
    }

    /// Attach `span` unless one is already set.
    pub(crate) fn with_span(mut self, span: Option<Range<usize>>) -> Self {
        if self.span.is_none() {
            self.span = span;
        }
        self
    }

    /// Shift the span by `by` bytes (for errors from a sub-slice of the source).
    pub(crate) fn offset(mut self, by: usize) -> Self {
        if let Some(span) = &mut self.span {
            *span = span.start + by..span.end + by;
        }
        self
    }

    /// The error category.
    #[inline]
    pub fn kind(&self) -> &CompileErrorKind {
        &self.kind
    }

    /// Byte range of the offending source text, when the error points at one.
    #[inline]
    pub fn span(&self) -> Option<Range<usize>> {
        self.span.clone()
    }

    /// The human-readable message, without the span.
    #[inline]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Render this error against the `src` it was produced from: the message, the offending
    /// source line, and a caret underline for [`span`](Self::span).
    ///
    /// Falls back to the bare message when the error has no span, or the span does not fit
    /// `src` (wrong source, or not on a `char` boundary). Only the line holding the start of
    /// the span is shown; the underline is clipped to that line.
    ///
    /// ```
    /// use rastermath::Program;
    ///
    /// let src = "(b2 - b1) / (b2 + foo)";
    /// let err = Program::compile(src).unwrap_err();
    /// assert_eq!(
    ///     err.display_in(src).to_string(),
    ///     "error: unknown identifier 'foo'\n \
    ///      --> 1:19\n  \
    ///      |\n\
    ///      1 | (b2 - b1) / (b2 + foo)\n  \
    ///      |                   ^^^\n",
    /// );
    /// ```
    pub fn display_in<'a>(&'a self, src: &'a str) -> impl fmt::Display + 'a {
        DisplayIn { err: self, src }
    }
}

struct DisplayIn<'a> {
    err: &'a CompileError,
    src: &'a str,
}

impl fmt::Display for DisplayIn<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (err, src) = (self.err, self.src);
        writeln!(f, "error: {}", err.message)?;
        let Some(span) = &err.span else { return Ok(()) };
        if span.start > span.end
            || span.end > src.len()
            || !src.is_char_boundary(span.start)
            || !src.is_char_boundary(span.end)
        {
            return Ok(());
        }
        let line_start = src[..span.start].rfind('\n').map_or(0, |i| i + 1);
        let line_end = src[span.start..]
            .find('\n')
            .map_or(src.len(), |i| span.start + i);
        let line = src[line_start..line_end].trim_end_matches('\r');
        let line_no = src[..line_start].matches('\n').count() + 1;
        let col = src[line_start..span.start].chars().count();
        let end = span.end.min(line_start + line.len()).max(span.start);
        let width = src[span.start..end].chars().count().max(1);
        let gutter = line_no.to_string();
        let pad = " ".repeat(gutter.len());
        // Keep tabs in the caret padding so the caret lines up under a tab-indented line.
        let lead: String = line
            .chars()
            .take(col)
            .map(|c| if c == '\t' { '\t' } else { ' ' })
            .collect();
        writeln!(f, "{pad}--> {line_no}:{}", col + 1)?;
        writeln!(f, "{pad} |")?;
        writeln!(f, "{gutter} | {line}")?;
        writeln!(f, "{pad} | {lead}{}", "^".repeat(width))
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)?;
        if let Some(span) = &self.span {
            write!(f, " (at bytes {}..{})", span.start, span.end)?;
        }
        Ok(())
    }
}

impl std::error::Error for CompileError {}

/// Category of a [`CompileError`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompileErrorKind {
    /// Malformed source: a bad token, an unbalanced parenthesis, a missing operand, an empty
    /// expression.
    Syntax,
    /// An identifier that is neither a band (`b1`, `b2`, ...) nor a known constant.
    UnknownIdentifier,
    /// A function the dialect does not provide.
    UnknownFunction,
    /// A band alias passed to [`Program::compile_named`](crate::Program::compile_named) is
    /// empty, not an identifier, duplicated, or collides with a band (`b1`), constant (`nan`)
    /// or function name.
    InvalidBandName,
    /// A known function called with the wrong number of arguments. For variadic functions
    /// `expected` is the bound that was crossed.
    Arity {
        /// The argument count the function takes.
        expected: u8,
        /// The argument count it was given.
        got: usize,
    },
    /// An argument of the right count but the wrong form (for example a non-constant focal
    /// radius).
    InvalidArgument,
    /// A size limit was exceeded.
    LimitExceeded {
        /// Which limit.
        what: Limit,
        /// The size found.
        got: usize,
        /// The maximum allowed.
        max: usize,
    },
    /// A spatial (neighbourhood) operator where only point-wise evaluation is possible.
    SpatialNotAllowed {
        /// Canonical name of the spatial operator (`focal_max`, `grad`, ...).
        op: &'static str,
    },
    /// Hand-built bytecode that fails validation (stack underflow, a dangling band slot, a
    /// `LoadStage` in a point-wise program, duplicate bands, ...).
    InvalidBytecode,
}

/// A size limit named by [`CompileErrorKind::LimitExceeded`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Limit {
    /// Source length in bytes.
    SourceBytes,
    /// Lexical tokens.
    Tokens,
    /// Parse-tree nodes.
    AstNodes,
    /// Parse-tree height.
    AstDepth,
    /// Parser recursion (parentheses, unary operators, calls, powers).
    Nesting,
    /// Compiled ops across the root and every spatial stage.
    Ops,
    /// Distinct input bands.
    Bands,
    /// Peak VM stack depth.
    StackDepth,
    /// Spatial stages.
    Stages,
    /// Total spatial halo in pixels.
    Halo,
    /// `;`-separated results of a numexpr expression.
    Results,
}

impl fmt::Display for Limit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::SourceBytes => "expression length in bytes",
            Self::Tokens => "token count",
            Self::AstNodes => "parse-tree node count",
            Self::AstDepth => "parse-tree depth",
            Self::Nesting => "nesting depth",
            Self::Ops => "op count",
            Self::Bands => "distinct band count",
            Self::StackDepth => "VM stack depth",
            Self::Stages => "spatial stage count",
            Self::Halo => "spatial halo in pixels",
            Self::Results => "result count",
        })
    }
}

/// Which buffer failed a length check in [`EvalError::BufferLen`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferRole {
    /// Pixel validity mask.
    Mask,
    /// An input band plane.
    Input {
        /// Zero-based slot index in the supplied input slice.
        slot: usize,
        /// The 1-based band assigned to this slot, when evaluating a compiled program.
        band: Option<Band>,
    },
    /// The destination output buffer.
    Output,
}

impl fmt::Display for BufferRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input {
                slot,
                band: Some(band),
            } => write!(f, "input buffer for slot {slot} ({band})"),
            Self::Input { slot, band: None } => write!(f, "input buffer at slot {slot}"),
            Self::Mask => f.write_str("validity mask"),
            Self::Output => f.write_str("output buffer"),
        }
    }
}

/// Why an evaluation over planes or buffers was rejected before touching any data.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvalError {
    /// The number of band planes differs from the program's band count.
    BandCount {
        /// The program's band count (or highest 1-based band number required).
        expected: usize,
        /// The number of planes supplied.
        got: usize,
    },
    /// The padded plane is smaller than twice the program's halo in some dimension.
    PlaneTooSmall {
        /// Padded width supplied.
        width: usize,
        /// Padded height supplied.
        height: usize,
        /// Halo required on every side.
        halo: usize,
    },
    /// An input or output buffer is shorter than its dimensions require.
    BufferLen {
        /// Which buffer was too short.
        role: BufferRole,
        /// Samples required.
        needed: usize,
        /// Samples supplied.
        got: usize,
    },
    /// A band the program reads got no plane from the resolver given to
    /// [`Program::eval_plane_from`](crate::Program::eval_plane_from).
    MissingBand(Band),
    /// A dimension product overflows `usize`.
    DimensionOverflow,
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BandCount { expected, got } => {
                write!(f, "expected {expected} band planes, got {got}")
            }
            Self::PlaneTooSmall {
                width,
                height,
                halo,
            } => write!(
                f,
                "padded plane {width}x{height} is smaller than twice the halo ({halo} px)"
            ),
            Self::BufferLen { role, needed, got } => {
                write!(f, "{role} holds {got} samples, needs {needed}")
            }
            Self::MissingBand(band) => write!(f, "no plane supplied for band {band}"),
            Self::DimensionOverflow => f.write_str("plane dimensions overflow usize"),
        }
    }
}

impl std::error::Error for EvalError {}

/// Why a [`PointwiseProgram`](crate::PointwiseProgram) cannot run on the GPU WGSL VM.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GpuUnsupported {
    /// An op with no wire opcode (CPU-only).
    Op(Op),
    /// More distinct bands than [`wire::GPU_MAX_BANDS`](crate::wire::GPU_MAX_BANDS).
    TooManyBands {
        /// The program's band count.
        got: usize,
        /// The GPU limit.
        max: usize,
    },
    /// More ops than [`wire::GPU_MAX_OPS`](crate::wire::GPU_MAX_OPS).
    TooManyOps {
        /// The program's op count.
        got: usize,
        /// The GPU limit.
        max: usize,
    },
}

impl fmt::Display for GpuUnsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Op(op) => write!(f, "{op:?} has no GPU wire opcode"),
            Self::TooManyBands { got, max } => {
                write!(f, "program reads {got} bands; the GPU takes at most {max}")
            }
            Self::TooManyOps { got, max } => {
                write!(f, "program has {got} ops; the GPU takes at most {max}")
            }
        }
    }
}

impl std::error::Error for GpuUnsupported {}
