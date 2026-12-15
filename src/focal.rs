//! Separable O(1)/px 2D spatial focal & morphological kernels for spatial programs.
//!
//! All window operators (`focal_max`, `focal_min`, `focal_mean`, `focal_std`) use a
//! subtraction-free 2D separable Van Herk / Gil–Werman block scan (`O(radius * width)` scratch,
//! 3 operations per pixel per axis independent of `radius`).
//!
//! - `focal_max` / `focal_min` ignore `NaN` (`nanmax` / `nanmin`; return `NaN` only when every
//!   sample in the `(2r+1) × (2r+1)` window is `NaN`).
//! - `focal_mean` / `focal_std` ignore non-finite values (`nanmean` / `nanstd`, `ddof = 0`),
//!   using `f64` accumulation with parallel-axis anchor translation and zero subtractions so
//!   constant high-valued reflectance planes (e.g. `10_000.0`) always yield exact `0.0` for
//!   `focal_std` without catastrophic cancellation.
//! - `dx` / `dy` / `grad` evaluate the 3×3 Sobel derivative in pixel units, propagating `NaN`
//!   when any required stencil neighbor is `NaN`.

use std::cell::RefCell;
use std::fmt;
use std::num::NonZeroU8;

use crate::error::{BufferRole, CompileError, CompileErrorKind, EvalError};

/// Width and height of a 2D raster plane in pixels.
///
/// ```
/// use rastermath::PlaneSize;
///
/// let out = PlaneSize::new(256, 256);
/// let padded = out.pad(2).unwrap();
/// assert_eq!(padded, PlaneSize::new(260, 260));
/// assert_eq!(padded.unpad(2), Some(out));
/// assert_eq!(out.to_string(), "256x256");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneSize {
    /// Width in pixels (columns).
    pub width: usize,
    /// Height in pixels (rows).
    pub height: usize,
}

impl PlaneSize {
    /// Construct a `width x height` plane size.
    #[inline]
    pub const fn new(width: usize, height: usize) -> Self {
        Self { width, height }
    }

    /// Total number of samples (`width * height`), or `None` on `usize` overflow.
    #[inline]
    pub const fn len(self) -> Option<usize> {
        self.width.checked_mul(self.height)
    }

    /// Whether either dimension is zero.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Expand by `halo` pixels on every side (`width + 2*halo`, `height + 2*halo`), or `None`
    /// on overflow.
    #[inline]
    pub const fn pad(self, halo: usize) -> Option<Self> {
        let Some(pad) = halo.checked_mul(2) else {
            return None;
        };
        let (Some(width), Some(height)) =
            (self.width.checked_add(pad), self.height.checked_add(pad))
        else {
            return None;
        };
        Some(Self { width, height })
    }

    /// Shrink by `halo` pixels on every side (`width - 2*halo`, `height - 2*halo`), or `None`
    /// if either dimension is smaller than `2 * halo`.
    #[inline]
    pub const fn unpad(self, halo: usize) -> Option<Self> {
        let Some(pad) = halo.checked_mul(2) else {
            return None;
        };
        let (Some(width), Some(height)) =
            (self.width.checked_sub(pad), self.height.checked_sub(pad))
        else {
            return None;
        };
        Some(Self { width, height })
    }
}

impl fmt::Display for PlaneSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.width, self.height)
    }
}

/// A focal window radius in pixels: `1..=32` (a `(2r+1) x (2r+1)` window).
///
/// ```
/// use rastermath::Radius;
///
/// assert_eq!(Radius::new(3).map(Radius::get), Some(3));
/// assert!(Radius::new(0).is_none());
/// assert!(Radius::new(33).is_none());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Radius(NonZeroU8);

impl Radius {
    /// The largest radius.
    pub const MAX: u8 = 32;

    /// `r` if it is in `1..=32`.
    #[inline]
    pub const fn new(r: u8) -> Option<Self> {
        match NonZeroU8::new(r) {
            Some(nz) if r <= Self::MAX => Some(Self(nz)),
            _ => None,
        }
    }

    /// The radius in pixels.
    #[inline]
    pub const fn get(self) -> usize {
        self.0.get() as usize
    }
}

impl fmt::Display for Radius {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<Radius> for u8 {
    #[inline]
    fn from(r: Radius) -> Self {
        r.0.get()
    }
}

impl From<Radius> for usize {
    #[inline]
    fn from(r: Radius) -> Self {
        r.get()
    }
}

impl TryFrom<u8> for Radius {
    type Error = CompileError;

    #[inline]
    fn try_from(r: u8) -> Result<Self, Self::Error> {
        Self::new(r).ok_or_else(|| {
            CompileError::new(
                CompileErrorKind::InvalidArgument,
                format!("focal radius {r} out of range (expected 1..={})", Self::MAX),
            )
        })
    }
}

/// The statistic of a focal window. All of them ignore `NaN` samples.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowStat {
    /// `NaN`-ignoring maximum (`NaN` only when every sample is `NaN`).
    Max,
    /// `NaN`-ignoring minimum (`NaN` only when every sample is `NaN`).
    Min,
    /// Mean of the finite samples.
    Mean,
    /// Population standard deviation of the finite samples.
    Std,
}

/// A 3×3 Sobel gradient, in pixel units. `NaN` at the centre, or at any weighted
/// neighbour, gives `NaN`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Gradient {
    /// Derivative along x.
    Dx,
    /// Derivative along y.
    Dy,
    /// Gradient magnitude `hypot(dx, dy)`.
    Magnitude,
}

/// A spatial (neighbourhood) operator: one stage of a [`SpatialProgram`](crate::SpatialProgram).
///
/// Like [`Program::eval_plane`](crate::Program::eval_plane), [`SpatialOp::eval`] takes the
/// **padded input** dimensions `(padded_w, padded_h)` and writes the
/// `(padded_w - 2*halo) x (padded_h - 2*halo)` interior into `out`.
///
/// ```
/// use rastermath::{Gradient, Radius, SpatialOp, WindowStat};
///
/// let mean = SpatialOp::Window { stat: WindowStat::Mean, radius: Radius::new(1).unwrap() };
/// let src = [1.0f32; 9]; // 3x3 padded input -> 1x1 output
/// let mut out = [0.0f32; 1];
/// mean.eval(&src, 3, 3, &mut out).unwrap();
/// assert_eq!(out[0], 1.0);
/// assert_eq!(SpatialOp::Gradient(Gradient::Magnitude).name(), "grad");
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpatialOp {
    /// A `(2r+1) x (2r+1)` window statistic.
    Window {
        /// The statistic.
        stat: WindowStat,
        /// The window radius.
        radius: Radius,
    },
    /// A 3×3 Sobel gradient (halo 1).
    Gradient(Gradient),
}

impl SpatialOp {
    /// Canonical function name as written in expressions.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Window { stat, .. } => match stat {
                WindowStat::Max => "focal_max",
                WindowStat::Min => "focal_min",
                WindowStat::Mean => "focal_mean",
                WindowStat::Std => "focal_std",
            },
            Self::Gradient(g) => match g {
                Gradient::Dx => "dx",
                Gradient::Dy => "dy",
                Gradient::Magnitude => "grad",
            },
        }
    }

    /// Border (pixels) the input needs on every side of the output: the radius, or `1` for
    /// gradients.
    #[inline]
    pub const fn halo(self) -> usize {
        match self {
            Self::Window { radius, .. } => radius.get(),
            Self::Gradient(_) => 1,
        }
    }

    /// Output interior size for a `padded` input plane, or [`EvalError::PlaneTooSmall`].
    #[inline]
    pub const fn output_size(self, padded: PlaneSize) -> Result<PlaneSize, EvalError> {
        let halo = self.halo();
        match padded.unpad(halo) {
            Some(out) => Ok(out),
            None => Err(EvalError::PlaneTooSmall {
                width: padded.width,
                height: padded.height,
                halo,
            }),
        }
    }

    /// Required padded input size for an `output` interior plane, or
    /// [`EvalError::DimensionOverflow`].
    #[inline]
    pub const fn padded_size(self, output: PlaneSize) -> Result<PlaneSize, EvalError> {
        match output.pad(self.halo()) {
            Some(padded) => Ok(padded),
            None => Err(EvalError::DimensionOverflow),
        }
    }

    /// Evaluate over a padded `padded_w x padded_h` input plane, writing the
    /// `(padded_w - 2*halo) x (padded_h - 2*halo)` interior into `out`.
    ///
    /// Matches [`Program::eval_plane`](crate::Program::eval_plane): dimensions are checked with
    /// checked arithmetic before any buffer is touched, planes smaller than `2 * halo` return
    /// [`EvalError::PlaneTooSmall`], and an empty interior (`padded_w == 2 * halo` or
    /// `padded_h == 2 * halo`) is a no-op.
    pub fn eval(
        self,
        src: &[f32],
        padded_w: usize,
        padded_h: usize,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let (out_w, out_h) = self.check_buffers(src, padded_w, padded_h, out)?;
        apply(self, src, out_w, out_h, out);
        Ok(())
    }

    /// Like [`Self::eval`], using caller-owned [`PlaneScratch`](crate::PlaneScratch) instead of
    /// thread-local scratch buffers (deterministic memory ownership and reentrant).
    pub fn eval_with_scratch(
        self,
        src: &[f32],
        padded_w: usize,
        padded_h: usize,
        scratch: &mut crate::PlaneScratch,
        out: &mut [f32],
    ) -> Result<(), EvalError> {
        let (out_w, out_h) = self.check_buffers(src, padded_w, padded_h, out)?;
        apply_with_scratch(self, src, out_w, out_h, &mut scratch.focal, out);
        Ok(())
    }

    fn check_buffers(
        self,
        src: &[f32],
        padded_w: usize,
        padded_h: usize,
        out: &[f32],
    ) -> Result<(usize, usize), EvalError> {
        let halo = self.halo();
        let pad = 2 * halo;
        if padded_w < pad || padded_h < pad {
            return Err(EvalError::PlaneTooSmall {
                width: padded_w,
                height: padded_h,
                halo,
            });
        }
        let out_w = padded_w - pad;
        let out_h = padded_h - pad;
        if out_w == 0 || out_h == 0 {
            return Ok((out_w, out_h));
        }
        let in_len = padded_w
            .checked_mul(padded_h)
            .ok_or(EvalError::DimensionOverflow)?;
        let out_len = out_w
            .checked_mul(out_h)
            .ok_or(EvalError::DimensionOverflow)?;
        if src.len() < in_len {
            return Err(EvalError::BufferLen {
                role: BufferRole::Input {
                    slot: 0,
                    band: None,
                },
                needed: in_len,
                got: src.len(),
            });
        }
        if out.len() < out_len {
            return Err(EvalError::BufferLen {
                role: BufferRole::Output,
                needed: out_len,
                got: out.len(),
            });
        }
        Ok((out_w, out_h))
    }
}

trait FocalMonoid {
    type Acc: Copy;
    const IDENTITY: Self::Acc;
    fn from_f32(v: f32) -> Self::Acc;
    fn combine(a: Self::Acc, b: Self::Acc) -> Self::Acc;
    fn finalize(acc: Self::Acc) -> f32;

    #[inline(always)]
    fn finalize_window(
        acc: Self::Acc,
        _src: &[f32],
        _rw: usize,
        _px: usize,
        _py: usize,
        _k: usize,
    ) -> f32 {
        Self::finalize(acc)
    }
}

struct MaxMonoid;

impl FocalMonoid for MaxMonoid {
    type Acc = f32;
    const IDENTITY: f32 = f32::NAN;

    #[inline(always)]
    fn from_f32(v: f32) -> f32 {
        v
    }

    #[inline(always)]
    fn combine(a: f32, b: f32) -> f32 {
        a.max(b)
    }

    #[inline(always)]
    fn finalize(acc: f32) -> f32 {
        acc
    }
}

struct MinMonoid;

impl FocalMonoid for MinMonoid {
    type Acc = f32;
    const IDENTITY: f32 = f32::NAN;

    #[inline(always)]
    fn from_f32(v: f32) -> f32 {
        v
    }

    #[inline(always)]
    fn combine(a: f32, b: f32) -> f32 {
        a.min(b)
    }

    #[inline(always)]
    fn finalize(acc: f32) -> f32 {
        acc
    }
}

/// Relative cancellation threshold for [`MeanMonoid`]: if
/// `|sum| < abs_sum * cnt * MEAN_CANCELLATION_TOL`, `f64` summation rounding error
/// (`<= cnt * 2^-52 * abs_sum`) could approach `f32` precision (`2^-24`), so we recompute
/// that window directly with an exact Shewchuk expansion. Requiring
/// `|sum| >= abs_sum * cnt * 2^-22` bounds relative error to `<= 2^-30` while keeping the
/// O(1)/px Gil–Werman fast path on ordinary rasters.
const MEAN_CANCELLATION_TOL: f64 = 1.0 / 4_194_304.0;

#[derive(Clone, Copy)]
struct MeanAcc {
    sum: f64,
    abs_sum: f64,
    cnt: u32,
}

struct MeanMonoid;

impl FocalMonoid for MeanMonoid {
    type Acc = MeanAcc;
    const IDENTITY: MeanAcc = MeanAcc {
        sum: 0.0,
        abs_sum: 0.0,
        cnt: 0,
    };

    #[inline(always)]
    fn from_f32(v: f32) -> MeanAcc {
        if v.is_finite() {
            let x = v as f64;
            MeanAcc {
                sum: x,
                abs_sum: x.abs(),
                cnt: 1,
            }
        } else {
            Self::IDENTITY
        }
    }

    #[inline(always)]
    fn combine(a: MeanAcc, b: MeanAcc) -> MeanAcc {
        MeanAcc {
            sum: a.sum + b.sum,
            abs_sum: a.abs_sum + b.abs_sum,
            cnt: a.cnt + b.cnt,
        }
    }

    #[inline(always)]
    fn finalize(acc: MeanAcc) -> f32 {
        if acc.cnt == 0 {
            f32::NAN
        } else {
            // Start the sum at +0 even for a window of entirely negative zeros.
            ((0.0 + acc.sum) / f64::from(acc.cnt)) as f32
        }
    }

    #[inline(always)]
    fn finalize_window(
        acc: MeanAcc,
        src: &[f32],
        rw: usize,
        px: usize,
        py: usize,
        k: usize,
    ) -> f32 {
        if acc.cnt == 0 {
            return f32::NAN;
        }
        if acc.sum.abs() < acc.abs_sum * (acc.cnt as f64) * MEAN_CANCELLATION_TOL {
            exact_window_mean(src, rw, px, py, k)
        } else {
            Self::finalize(acc)
        }
    }
}

/// Recompute a `k x k` window mean directly from `src` using a Shewchuk non-overlapping
/// floating-point expansion so arbitrary multi-scale cancellation across the full `f32`
/// exponent range preserves representable residuals.
#[inline(never)]
fn exact_window_mean(src: &[f32], rw: usize, px: usize, py: usize, k: usize) -> f32 {
    let mut parts: Vec<f64> = Vec::with_capacity(16);
    let mut cnt = 0u32;
    for dy in 0..k {
        let row = &src[(py + dy) * rw + px..(py + dy) * rw + px + k];
        for &v in row {
            if !v.is_finite() {
                continue;
            }
            cnt += 1;
            let mut x = f64::from(v);
            let mut next = 0usize;
            for i in 0..parts.len() {
                let mut y = parts[i];
                if x.abs() < y.abs() {
                    std::mem::swap(&mut x, &mut y);
                }
                let hi = x + y;
                let lo = y - (hi - x);
                if lo != 0.0 {
                    parts[next] = lo;
                    next += 1;
                }
                x = hi;
            }
            parts.truncate(next);
            if x != 0.0 {
                parts.push(x);
            }
        }
    }
    if cnt == 0 {
        f32::NAN
    } else {
        // Exact cancellation leaves an empty expansion. Iterator::sum starts at -0.
        let sum = parts.into_iter().fold(0.0, |sum, x| sum + x);
        (sum / f64::from(cnt)) as f32
    }
}

#[derive(Clone, Copy)]
struct StdAcc {
    cnt: u32,
    anchor: f64,
    sum: f64,
    sq: f64,
}

struct StdMonoid;

impl FocalMonoid for StdMonoid {
    type Acc = StdAcc;
    const IDENTITY: StdAcc = StdAcc {
        cnt: 0,
        anchor: 0.0,
        sum: 0.0,
        sq: 0.0,
    };

    #[inline(always)]
    fn from_f32(v: f32) -> StdAcc {
        if v.is_finite() {
            StdAcc {
                cnt: 1,
                anchor: v as f64,
                sum: 0.0,
                sq: 0.0,
            }
        } else {
            Self::IDENTITY
        }
    }

    #[inline(always)]
    fn combine(a: StdAcc, b: StdAcc) -> StdAcc {
        if a.cnt == 0 {
            return b;
        }
        if b.cnt == 0 {
            return a;
        }
        let delta = b.anchor - a.anchor;
        if delta == 0.0 {
            StdAcc {
                cnt: a.cnt + b.cnt,
                anchor: a.anchor,
                sum: a.sum + b.sum,
                sq: a.sq + b.sq,
            }
        } else {
            let nb = b.cnt as f64;
            StdAcc {
                cnt: a.cnt + b.cnt,
                anchor: a.anchor,
                sum: a.sum + b.sum + nb * delta,
                sq: a.sq + b.sq + delta * (2.0 * b.sum + nb * delta),
            }
        }
    }

    #[inline(always)]
    fn finalize(acc: StdAcc) -> f32 {
        if acc.cnt == 0 {
            f32::NAN
        } else if acc.cnt == 1 {
            0.0
        } else {
            let nf = acc.cnt as f64;
            let mean_shift = acc.sum / nf;
            let var = ((acc.sq - acc.sum * mean_shift) / nf).max(0.0);
            var.sqrt() as f32
        }
    }
}

struct MonoidScratch<A> {
    h_l: Vec<A>,
    h_r: Vec<A>,
    v_right: Vec<A>,
    v_left: Vec<A>,
    cur: Vec<A>,
}

impl<A> Default for MonoidScratch<A> {
    fn default() -> Self {
        Self {
            h_l: Vec::new(),
            h_r: Vec::new(),
            v_right: Vec::new(),
            v_left: Vec::new(),
            cur: Vec::new(),
        }
    }
}

/// Maximum aggregate byte capacity retained in thread-local [`FOCAL_SCRATCH`] across all
/// monoid scratch buffers (`4 MiB`). Keeps `512×512` radius-32 focal tiles zero-alloc while
/// releasing oversized `4096`-wide bbox/export scratch on drop.
const MAX_FOCAL_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

impl<T> MonoidScratch<T> {
    #[inline]
    fn retained_bytes(&self) -> usize {
        (self.h_l.capacity()
            + self.h_r.capacity()
            + self.v_right.capacity()
            + self.v_left.capacity()
            + self.cur.capacity())
            * std::mem::size_of::<T>()
    }

    #[inline]
    fn release(&mut self) {
        self.h_l = Vec::new();
        self.h_r = Vec::new();
        self.v_right = Vec::new();
        self.v_left = Vec::new();
        self.cur = Vec::new();
    }
}

pub(crate) struct FocalScratch {
    f32_buf: MonoidScratch<f32>,
    mean_buf: MonoidScratch<MeanAcc>,
    std_buf: MonoidScratch<StdAcc>,
}

impl Default for FocalScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl FocalScratch {
    pub(crate) fn new() -> Self {
        Self {
            f32_buf: MonoidScratch::default(),
            mean_buf: MonoidScratch::default(),
            std_buf: MonoidScratch::default(),
        }
    }

    #[inline]
    pub(crate) fn retained_bytes(&self) -> usize {
        self.f32_buf.retained_bytes()
            + self.mean_buf.retained_bytes()
            + self.std_buf.retained_bytes()
    }

    #[inline]
    pub(crate) fn release(&mut self) {
        self.f32_buf.release();
        self.mean_buf.release();
        self.std_buf.release();
    }

    #[inline]
    fn trim_if_oversized(&mut self) {
        if self.retained_bytes() > MAX_FOCAL_SCRATCH_BYTES {
            self.release();
        }
    }
}

struct FocalScratchGuard<'a>(std::cell::RefMut<'a, FocalScratch>);

impl Drop for FocalScratchGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.trim_if_oversized();
    }
}

thread_local! {
    static FOCAL_SCRATCH: RefCell<FocalScratch> = RefCell::new(FocalScratch::new());
}

fn gil_werman_2d<M: FocalMonoid>(
    src: &[f32],
    out_w: usize,
    out_h: usize,
    radius: usize,
    scratch: &mut MonoidScratch<M::Acc>,
    out: &mut [f32],
) {
    let rw = out_w + 2 * radius;
    let rh = out_h + 2 * radius;
    let k = 2 * radius + 1;
    assert!(src.len() >= rw * rh && out.len() >= out_w * out_h);

    if scratch.h_l.len() < rw {
        scratch.h_l.resize(rw, M::IDENTITY);
    }
    if scratch.h_r.len() < rw {
        scratch.h_r.resize(rw, M::IDENTITY);
    }
    let vw = k * out_w;
    if scratch.v_right.len() < vw {
        scratch.v_right.resize(vw, M::IDENTITY);
    }
    if scratch.v_left.len() < out_w {
        scratch.v_left.resize(out_w, M::IDENTITY);
    }
    if scratch.cur.len() < out_w {
        scratch.cur.resize(out_w, M::IDENTITY);
    }

    let h_l = &mut scratch.h_l[..rw];
    let h_r = &mut scratch.h_r[..rw];
    let v_right = &mut scratch.v_right[..vw];
    let v_left = &mut scratch.v_left[..out_w];
    let cur = &mut scratch.cur[..out_w];

    let horiz_row = |ry: usize, dst: &mut [M::Acc], h_l: &mut [M::Acc], h_r: &mut [M::Acc]| {
        let row = &src[ry * rw..(ry + 1) * rw];
        let mut bs = 0usize;
        while bs < rw {
            let be = (bs + k).min(rw);
            let mut acc_l = M::IDENTITY;
            for i in bs..be {
                acc_l = M::combine(acc_l, M::from_f32(row[i]));
                h_l[i] = acc_l;
            }
            let mut acc_r = M::IDENTITY;
            for i in (bs..be).rev() {
                acc_r = M::combine(M::from_f32(row[i]), acc_r);
                h_r[i] = acc_r;
            }
            bs = be;
        }
        let mut rem = 0usize;
        for px in 0..out_w {
            if rem == 0 {
                dst[px] = h_r[px];
            } else {
                dst[px] = M::combine(h_r[px], h_l[px + k - 1]);
            }
            rem += 1;
            if rem == k {
                rem = 0;
            }
        }
    };

    let mut blk_start = 0usize;
    while blk_start < out_h {
        let blk_end = (blk_start + k).min(rh);
        let blk_len = blk_end - blk_start;
        for off in 0..blk_len {
            let s_off = off * out_w;
            horiz_row(
                blk_start + off,
                &mut v_right[s_off..s_off + out_w],
                h_l,
                h_r,
            );
        }
        for off in (0..blk_len.saturating_sub(1)).rev() {
            let dst_off = off * out_w;
            let src_off = (off + 1) * out_w;
            for px in 0..out_w {
                v_right[dst_off + px] = M::combine(v_right[dst_off + px], v_right[src_off + px]);
            }
        }
        v_left.fill(M::IDENTITY);

        let py_end = (blk_start + k).min(out_h);
        for py in blk_start..py_end {
            let off = py - blk_start;
            if off > 0 {
                let enter_ry = blk_start + k + (off - 1);
                horiz_row(enter_ry, cur, h_l, h_r);
                for px in 0..out_w {
                    v_left[px] = M::combine(v_left[px], cur[px]);
                }
            }
            let r_off = off * out_w;
            let out_row = py * out_w;
            if off == 0 {
                for px in 0..out_w {
                    out[out_row + px] = M::finalize_window(v_right[r_off + px], src, rw, px, py, k);
                }
            } else {
                for px in 0..out_w {
                    out[out_row + px] = M::finalize_window(
                        M::combine(v_right[r_off + px], v_left[px]),
                        src,
                        rw,
                        px,
                        py,
                        k,
                    );
                }
            }
        }

        blk_start += k;
    }
}

/// Keep the original six taps when cancellation can erase a smaller contribution.
/// Even a single pairwise difference can lose low bits before the pairs are summed.
#[inline]
fn sobel_axis([a, b, c, d, e, f]: [f64; 6]) -> f64 {
    let x = a - b;
    let y = 2.0 * (c - d);
    let z = e - f;
    let sum = x + y + z;
    let scale = x.abs() + y.abs() + z.abs();
    // Five f64 operations leave ample precision for f32 unless roughly half
    // the significand is lost. Preserve IEEE behavior for non-finite taps.
    if sum.abs() < scale * (1.0 / 16_777_216.0) {
        sum_sobel_taps([a, -b, 2.0 * c, -2.0 * d, e, -f]) * 0.125
    } else {
        sum * 0.125
    }
}

// Grow a non-overlapping expansion with FastTwoSum. Each addition retains
// its exact rounding error for subsequent taps, even across multiple scales.
#[inline(never)]
fn sum_sobel_taps(taps: [f64; 6]) -> f64 {
    let mut parts = [0.0_f64; 6];
    let mut len = 0;
    for mut x in taps {
        let mut next = 0;
        for i in 0..len {
            let mut y = parts[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                parts[next] = lo;
                next += 1;
            }
            x = hi;
        }
        parts[next] = x;
        len = next + 1;
    }
    parts[..len].iter().sum()
}

fn sobel_grad_2d(src: &[f32], out_w: usize, out_h: usize, g: Gradient, out: &mut [f32]) {
    let rw = out_w + 2;
    let rh = out_h + 2;
    assert!(src.len() >= rw * rh && out.len() >= out_w * out_h);

    for py in 0..out_h {
        let r0 = &src[py * rw..(py + 1) * rw];
        let r1 = &src[(py + 1) * rw..(py + 2) * rw];
        let r2 = &src[(py + 2) * rw..(py + 3) * rw];
        let dst = &mut out[py * out_w..(py + 1) * out_w];
        for px in 0..out_w {
            let c = px + 1;
            if r1[c].is_nan() {
                dst[px] = f32::NAN;
                continue;
            }
            let nw = r0[c - 1] as f64;
            let n = r0[c] as f64;
            let ne = r0[c + 1] as f64;
            let w = r1[c - 1] as f64;
            let e = r1[c + 1] as f64;
            let sw = r2[c - 1] as f64;
            let s = r2[c] as f64;
            let se = r2[c + 1] as f64;

            let dx = || sobel_axis([ne, nw, e, w, se, sw]);
            let dy = || sobel_axis([sw, nw, s, n, se, ne]);
            dst[px] = match g {
                Gradient::Dx => dx() as f32,
                Gradient::Dy => dy() as f32,
                Gradient::Magnitude => {
                    let gx = dx();
                    let gy = dy();
                    if gx.is_nan() || gy.is_nan() {
                        f32::NAN
                    } else {
                        // Finite Sobel components are multiples of 2^-152
                        // bounded by f32::MAX. Their squares fit in f64.
                        (gx * gx + gy * gy).sqrt() as f32
                    }
                }
            };
        }
    }
}

/// Evaluate `op` without size checks beyond slice indexing, using thread-local scratch.
/// Callers guarantee `src.len() >= (out_w + 2*halo) * (out_h + 2*halo)` and
/// `out.len() >= out_w * out_h`.
pub(crate) fn apply(op: SpatialOp, src: &[f32], out_w: usize, out_h: usize, out: &mut [f32]) {
    if out_w == 0 || out_h == 0 {
        return;
    }
    match op {
        SpatialOp::Window { stat, radius } => window(stat, radius.get(), src, out_w, out_h, out),
        SpatialOp::Gradient(g) => sobel_grad_2d(src, out_w, out_h, g, out),
    }
}

/// Evaluate `op` without size checks beyond slice indexing, using caller-owned scratch.
pub(crate) fn apply_with_scratch(
    op: SpatialOp,
    src: &[f32],
    out_w: usize,
    out_h: usize,
    scratch: &mut FocalScratch,
    out: &mut [f32],
) {
    if out_w == 0 || out_h == 0 {
        return;
    }
    match op {
        SpatialOp::Window { stat, radius } => {
            window_with_scratch(stat, radius.get(), src, out_w, out_h, scratch, out);
        }
        SpatialOp::Gradient(g) => sobel_grad_2d(src, out_w, out_h, g, out),
    }
}

fn window_with_scratch(
    stat: WindowStat,
    radius: usize,
    src: &[f32],
    out_w: usize,
    out_h: usize,
    sc: &mut FocalScratch,
    out: &mut [f32],
) {
    match stat {
        WindowStat::Max => {
            gil_werman_2d::<MaxMonoid>(src, out_w, out_h, radius, &mut sc.f32_buf, out);
        }
        WindowStat::Min => {
            gil_werman_2d::<MinMonoid>(src, out_w, out_h, radius, &mut sc.f32_buf, out);
        }
        WindowStat::Mean => {
            gil_werman_2d::<MeanMonoid>(src, out_w, out_h, radius, &mut sc.mean_buf, out);
        }
        WindowStat::Std => {
            gil_werman_2d::<StdMonoid>(src, out_w, out_h, radius, &mut sc.std_buf, out);
        }
    }
}

/// A window statistic at any radius (tests exercise radii past [`Radius::MAX`]).
fn window(
    stat: WindowStat,
    radius: usize,
    src: &[f32],
    out_w: usize,
    out_h: usize,
    out: &mut [f32],
) {
    FOCAL_SCRATCH.with(|cell| {
        let mut guard = FocalScratchGuard(cell.borrow_mut());
        window_with_scratch(stat, radius, src, out_w, out_h, &mut guard.0, out);
    });
}

#[cfg(test)]
mod tests;
