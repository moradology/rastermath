//! Lower validated postfix code to a tiled register machine. The wire program
//! remains unchanged for inspection, scalar evaluation and GPU dispatch.
use super::*;

#[cfg(kani)]
mod kani_proofs;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Plane {
    Band(u8),
    Stage(u8),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}

impl Binary {
    fn from_op(op: Op) -> Option<Self> {
        match op {
            Op::Add => Some(Self::Add),
            Op::Sub => Some(Self::Sub),
            Op::Mul => Some(Self::Mul),
            Op::Div => Some(Self::Div),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Source {
    Input(Plane),
    Pair(Binary, Plane, Plane),
    Literal(f32),
    Register,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Instruction {
    Load(Source),
    Map(Map),
    IntegerPower(i32),
    Apply(Op),
}

// Compose two levels of arbitrary binary arithmetic over external arrays.
// No constraints on order, identity or reuse of the four inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Map {
    lhs: Option<Binary>,
    rhs: Option<Binary>,
    op: Binary,
    planes: [Plane; 4],
}

impl Source {
    fn branch(self) -> Option<(Option<Binary>, Plane, Plane)> {
        match self {
            Self::Input(a) => Some((None, a, a)),
            Self::Pair(op, a, b) => Some((Some(op), a, b)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Step {
    dst: u8,
    instruction: Instruction,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Plan {
    steps: Vec<Step>,
    depth: usize,
}

impl Plan {
    // Each live operand owns its stack index. Reuse the first consumed
    // register for the result and immediately release the remaining inputs.
    // Defer leaf loads so arithmetic can consume planes directly.
    pub(super) fn compile(ops: &[Op]) -> Self {
        let mut plan = Self::default();
        let mut pending = [Source::Register; MAX_VM_STACK];
        let mut sp = 0;
        for &op in ops {
            let (arity, _) = op_stack_effect(op);
            let base = sp - arity;
            pending[base] = plan.lower(base, op, &pending[base..sp]);
            sp = base + 1;
        }
        plan.load(0, pending[0]);
        plan
    }

    fn lower(&mut self, base: usize, op: Op, args: &[Source]) -> Source {
        use Source::*;
        match (op, args) {
            (Op::LoadBand(b), _) => return Input(Plane::Band(b)),
            (Op::LoadStage(s), _) => return Input(Plane::Stage(s)),
            (Op::PushConst(c), _) => return Literal(c),
            (Op::Neg, [Literal(c)]) => return Literal(-c),
            (Op::Pow, &[x, Literal(c)]) if c.abs() <= 16.0 && c.trunc() == c => {
                self.load(base, x);
                self.emit(base, Instruction::IntegerPower(c as i32));
                return Register;
            }
            _ => {}
        }
        if let Some(op) = Binary::from_op(op)
            && let Some((lhs, a, b)) = args[0].branch()
            && let Some((rhs, c, d)) = args[1].branch()
        {
            if lhs.is_none() && rhs.is_none() {
                return Pair(op, a, c);
            }
            self.emit(
                base,
                Instruction::Map(Map {
                    lhs,
                    rhs,
                    op,
                    planes: [a, b, c, d],
                }),
            );
        } else {
            for (i, &arg) in args.iter().enumerate() {
                self.load(base + i, arg);
            }
            self.emit(base, Instruction::Apply(op));
        }
        Register
    }

    fn load(&mut self, dst: usize, source: Source) {
        match source {
            Source::Register => (),
            Source::Pair(op, a, b) => self.emit(
                dst,
                Instruction::Map(Map {
                    lhs: None,
                    rhs: None,
                    op,
                    planes: [a, a, b, b],
                }),
            ),
            _ => self.emit(dst, Instruction::Load(source)),
        }
    }

    fn emit(&mut self, dst: usize, instruction: Instruction) {
        self.depth = self.depth.max(dst + 1);
        self.steps.push(Step {
            dst: dst as u8,
            instruction,
        });
    }

    pub(super) fn run(
        &self,
        bands: &[&[f32]],
        stages: &[&[f32]],
        valid: Option<&[u8]>,
        out: &mut [f32],
    ) {
        if out.is_empty() {
            return;
        }
        let inputs = Inputs {
            bands,
            stages,
            valid,
            len: out.len(),
        };
        // A one-instruction map has no live temporaries. Stream straight
        // into the caller's output without entering the stack frame below.
        if let [
            Step {
                instruction: Instruction::Map(map),
                ..
            },
        ] = self.steps.as_slice()
        {
            return map.run(inputs, 0, out, inputs.valid);
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime detection includes OS support for AVX registers.
            return unsafe { self.avx2(inputs, out) };
        }
        self.dispatch(inputs, out);
    }

    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2(&self, inputs: Inputs<'_>, out: &mut [f32]) {
        self.dispatch(inputs, out);
    }

    #[cfg_attr(target_arch = "x86_64", inline(always))]
    #[cfg_attr(not(target_arch = "x86_64"), inline(never))]
    fn dispatch(&self, inputs: Inputs<'_>, out: &mut [f32]) {
        // Bound the live register file to 4 KiB. Trade tile width for
        // registers under pressure. Short rows share the narrow kernels.
        let mut offset = 0;
        if self.depth <= 4 && out.len() >= 256 {
            let mut stack = [[0.; 256]; 4];
            for chunk in out.as_chunks_mut::<256>().0 {
                self.tile(inputs, offset, &mut stack, chunk);
                offset += 256;
            }
        }
        if offset < out.len() {
            let mut stack = [[0.; 32]; MAX_VM_STACK];
            for dst in out[offset..].chunks_mut(32) {
                let mut values = [0.; 32];
                self.tile(inputs, offset, &mut stack, &mut values);
                dst.copy_from_slice(&values[..dst.len()]);
                offset += dst.len();
            }
        }
    }

    #[inline(always)]
    fn tile<const N: usize>(
        &self,
        inputs: Inputs<'_>,
        x: usize,
        stack: &mut [[f32; N]],
        out: &mut [f32; N],
    ) {
        for &Step { dst, instruction } in &self.steps {
            let dst = dst as usize;
            match instruction {
                Instruction::Load(src) => inputs.load(src, x, &mut stack[dst]),
                Instruction::IntegerPower(n) => pow_row_integer(&mut stack[dst], n),
                Instruction::Map(map) => {
                    let n = (inputs.len - x).min(N);
                    map.run(inputs, x, &mut stack[dst][..n], None);
                }
                Instruction::Apply(op) => apply(op, &mut stack[dst..]),
            }
        }
        if let Some(valid) = inputs.valid {
            let mask = &valid[x..];
            let values = &stack[0];
            let n = N.min(mask.len());
            for i in 0..n {
                out[i] = if mask[i] == 0 { f32::NAN } else { values[i] };
            }
        } else {
            *out = stack[0];
        }
    }
}

#[inline(always)]
fn divide(n: f32, d: f32) -> f32 {
    n / if d.abs() < DIV_EPSILON { f32::NAN } else { d }
}

#[derive(Clone, Copy)]
struct Inputs<'a> {
    bands: &'a [&'a [f32]],
    stages: &'a [&'a [f32]],
    valid: Option<&'a [u8]>,
    len: usize,
}

impl<'a> Inputs<'a> {
    #[inline(always)]
    fn plane(self, src: Plane) -> &'a [f32] {
        match src {
            Plane::Band(b) => self.bands[b as usize],
            Plane::Stage(s) => self.stages[s as usize],
        }
    }

    #[inline(always)]
    fn load<const N: usize>(self, src: Source, x: usize, dst: &mut [f32; N]) {
        match src {
            Source::Input(p) => {
                let row = &self.plane(p)[x..];
                let n = N.min(row.len());
                dst[..n].copy_from_slice(&row[..n]);
            }
            Source::Literal(c) => dst.fill(c),
            _ => unreachable!(),
        }
    }
}

impl Map {
    #[inline(always)]
    fn run(self, inputs: Inputs<'_>, x: usize, out: &mut [f32], valid: Option<&[u8]>) {
        let [a, b, c, d] = self.planes;
        let row = |p| &inputs.plane(p)[x..x + out.len()];
        let rows = [row(a), row(b), row(c), row(d)];
        let n = out.len() / 8 * 8;
        if n > 0 {
            self.vectors(rows, &mut out[..n], valid);
        }
        if n < out.len() {
            let padded = rows.map(|row| {
                let mut v = [0.; 8];
                v[..row.len() - n].copy_from_slice(&row[n..]);
                v
            });
            let mut result = [0.; 8];
            self.vectors(padded.each_ref().map(|r| r.as_slice()), &mut result, None);
            for i in n..out.len() {
                out[i] = if valid.is_some_and(|m| m[i] == 0) {
                    f32::NAN
                } else {
                    result[i - n]
                };
            }
        }
    }

    // Share the 100 arithmetic combinations between tile sizes, direct
    // output and tails. Compile one additional copy for AVX2 on x86_64.
    #[inline(never)]
    fn vectors(self, rows: [&[f32]; 4], out: &mut [f32], valid: Option<&[u8]>) {
        #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime detection includes OS support for AVX registers.
            return unsafe { self.avx2(rows, out, valid) };
        }
        self.kernel(rows, out, valid);
    }

    #[cfg(all(target_arch = "x86_64", not(feature = "force-scalar")))]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2(self, rows: [&[f32]; 4], out: &mut [f32], valid: Option<&[u8]>) {
        self.kernel(rows, out, valid);
    }

    #[inline(always)]
    fn kernel(self, rows: [&[f32]; 4], out: &mut [f32], valid: Option<&[u8]>) {
        debug_assert_eq!(out.len() % 8, 0);
        let n = out.len() / 8 * 8;
        let [a, b, c, d] = rows.map(|r| &r[..n]);
        let out = &mut out[..n];
        // Under Kani, dispatch inside one loop instead of macro-expanding 100+
        // auto-vectorization arms (250 loops per copy) that stall goto-instrument.
        #[cfg(kani)]
        {
            let eval_bin = |op: Binary, x: f32, y: f32| match op {
                Binary::Add => x + y,
                Binary::Sub => x - y,
                Binary::Mul => x * y,
                Binary::Div => divide(x, y),
            };
            let eval_opt = |op: Option<Binary>, x: f32, y: f32| match op {
                Some(op) => eval_bin(op, x, y),
                None => x,
            };
            let mask = valid.map(|m| &m[..out.len()]);
            for i in 0..out.len() {
                let v = eval_bin(
                    self.op,
                    eval_opt(self.lhs, a[i], b[i]),
                    eval_opt(self.rhs, c[i], d[i]),
                );
                out[i] = if mask.is_some_and(|m| m[i] == 0) {
                    f32::NAN
                } else {
                    v
                };
            }
        }
        #[cfg(not(kani))]
        {
            macro_rules! operator {
                ($op:expr,$next:ident $(,$args:expr)*) => {
                    match $op {
                        Some(Binary::Add) => $next!($($args,)* |x,y| x+y),
                        Some(Binary::Sub) => $next!($($args,)* |x,y| x-y),
                        Some(Binary::Mul) => $next!($($args,)* |x,y| x*y),
                        Some(Binary::Div) => $next!($($args,)* divide),
                        None => $next!($($args,)* |x,_| x),
                    }
                }
            }
            macro_rules! right {
                ($l:expr) => {
                    operator!(self.rhs, root, $l)
                };
            }
            macro_rules! root {
                ($l:expr,$r:expr) => {
                    operator!(Some(self.op), execute, $l, $r)
                };
            }
            macro_rules! execute {
                ($l:expr,$r:expr,$f:expr) => {{
                    if let Some(mask) = valid {
                        let mask = &mask[..out.len()];
                        for i in 0..out.len() {
                            let v = $f($l(a[i], b[i]), $r(c[i], d[i]));
                            out[i] = if mask[i] == 0 { f32::NAN } else { v };
                        }
                    } else {
                        for i in 0..out.len() {
                            out[i] = $f($l(a[i], b[i]), $r(c[i], d[i]));
                        }
                    }
                }};
            }
            operator!(self.lhs, right)
        }
    }
}

// Each kernel sees only its own operands, starting at the destination.
// Registry entries select the existing simd128 kernels when available.
macro_rules! pilot_row_arm_body {
    (Unary, Elementwise($func:path), $stack:ident, $n:ident) => {{
        let s = &mut $stack[0];
        for i in 0..$n {
            s[i] = $func(s[i]);
        }
    }};
    (Binary, Elementwise($func:path), $stack:ident, $n:ident) => {{
        let (lo, hi) = $stack.split_at_mut(1);
        let lhs = &mut lo[0];
        let rhs = &hi[0];
        for i in 0..$n {
            lhs[i] = $func(lhs[i], rhs[i]);
        }
    }};
    (
        Unary,
        Specialized(wasm_simd = $wasm_fn:ident, fallback = $fallback_fn:path $(,)?),
        $stack:ident,
        $n:ident
    ) => {{
        let s = &mut $stack[0];
        #[cfg(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(feature = "force-scalar")
        ))]
        $wasm_fn(s);
        #[cfg(not(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(feature = "force-scalar")
        )))]
        for i in 0..$n {
            s[i] = $fallback_fn(s[i]);
        }
    }};
    (
        Binary,
        Specialized(wasm_simd = $wasm_fn:ident, fallback = $fallback_fn:path $(,)?),
        $stack:ident,
        $n:ident
    ) => {{
        let (lo, hi) = $stack.split_at_mut(1);
        let lhs = &mut lo[0];
        let rhs = &hi[0];
        #[cfg(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(feature = "force-scalar")
        ))]
        $wasm_fn(lhs, rhs);
        #[cfg(not(all(
            target_arch = "wasm32",
            target_feature = "simd128",
            not(feature = "force-scalar")
        )))]
        for i in 0..$n {
            lhs[i] = $fallback_fn(lhs[i], rhs[i]);
        }
    }};
}

macro_rules! dispatch_vm_row_inner {
    (
        [ $op:expr, $stack:ident, $n:ident, { $($rest:tt)* } ]
        $($variant:ident $(as $call:ident)?: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        match $op {
            $(
                Op::$variant => pilot_row_arm_body!(
                    $arity,
                    $vm_row_kind($($vm_row_arg)*),
                    $stack,
                    $n
                ),
            )*
            $($rest)*
        }
    };
}

macro_rules! dispatch_vm_row {
    ($op:expr, $stack:ident, $n:ident, { $($rest:tt)* }) => {
        crate::ops::with_pilot_expr_ops!(
            dispatch_vm_row_inner,
            $op, $stack, $n, { $($rest)* }
        )
    };
}

#[inline(always)]
fn apply<const N: usize>(op: Op, stack: &mut [[f32; N]]) {
    macro_rules! unary {
        ($f:expr) => {{
            for x in &mut stack[0] {
                *x = $f(*x);
            }
        }};
    }
    macro_rules! binary {
        ($f:expr) => {{
            let (lhs, rest) = stack.split_at_mut(1);
            let rhs = &rest[0];
            for i in 0..N {
                lhs[0][i] = $f(lhs[0][i], rhs[i]);
            }
        }};
    }
    macro_rules! compare {
        ($cmp:tt) => {
            binary!(|a: f32, b: f32| if a.is_nan() | b.is_nan() {
                f32::NAN
            } else if a $cmp b { 1.0 } else { 0.0 })
        };
    }

    dispatch_vm_row!(op, stack, N, {
        Op::PushConst(_) | Op::LoadBand(_) | Op::LoadStage(_) => unreachable!(),
        Op::Add => binary!(|a, b| a + b),
        Op::Sub => binary!(|a, b| a - b),
        Op::Mul => binary!(|a, b| a * b),
        Op::Div => binary!(divide),
        Op::FloorDiv => binary!(scalar32::floor_div),
        Op::Mod => binary!(scalar32::tile_mod),
        Op::ModPow2(c) => {
            let c = c.get();
            let r = c.recip();
            unary!(|a| mod_pow2_finish(a, c, a * r));
        }
        Op::Pow => pilot_row_arm_body!(Binary,
            Specialized(wasm_simd = eval_pow_row_wasm, fallback = eval_pow_f32), stack, N),
        Op::Lt => compare!(<),
        Op::Le => compare!(<=),
        Op::Gt => compare!(>),
        Op::Ge => compare!(>=),
        Op::Eq => compare!(==),
        Op::Ne => compare!(!=),
        Op::Neg => unary!(|x: f32| -x),
        Op::IsFinite => unary!(|x: f32| if x.is_finite() { 1.0 } else { 0.0 }),
        Op::IsNan => unary!(|x: f32| if x.is_nan() { 1.0 } else { 0.0 }),
        Op::IsInf => unary!(|x: f32| if x.is_infinite() { 1.0 } else { 0.0 }),
        Op::BitNot => unary!(|x: f32| if x.is_nan() {
            f32::NAN
        } else if x == 0.0 { 1.0 } else { 0.0 }),
        Op::Clip => {
            let [values, lo, hi, ..] = stack else { unreachable!() };
            for i in 0..N {
                values[i] = scalar32::clip(values[i], lo[i], hi[i]);
            }
        }
        Op::Where => {
            let [cond, yes, no, ..] = stack else { unreachable!() };
            for i in 0..N {
                let c = cond[i];
                let v = if c != 0.0 { yes[i] } else { no[i] };
                cond[i] = if c.is_nan() { f32::NAN } else { v };
            }
        }
        Op::In(n) => {
            let (lhs, rest) = stack.split_at_mut(1);
            let choices = &rest[..n.usize()];
            for i in 0..N {
                let x = lhs[0][i];
                lhs[0][i] = if x.is_nan() {
                    f32::NAN
                } else if choices.iter().any(|row| row[i] == x) { 1.0 } else { 0.0 };
            }
        }
        Op::Median(n) | Op::Var(n) | Op::Std(n) => {
            let mut tmp = [0.0; MAX_EXPR_BANDS];
            let values = &mut tmp[..n.usize()];
            for i in 0..N {
                for (v, row) in values.iter_mut().zip(stack.iter()) {
                    *v = row[i];
                }
                stack[0][i] = scalar32::reduce(op, values);
            }
        }
    });
}
