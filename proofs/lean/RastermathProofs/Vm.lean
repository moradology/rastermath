import Std

namespace RastermathProofs.Vm

/-- The nonzero operand count stored by wire::Arity. -/
abbrev Arity := { n : Nat // 1 ≤ n ∧ n ≤ 16 }

def arityNew (n : Nat) : Option Arity :=
  if h : 1 ≤ n ∧ n ≤ 16 then some ⟨n, h⟩ else none

theorem arity_roundtrip (n m : Nat) :
    (arityNew n).map Subtype.val = some m ↔ 1 ≤ n ∧ n ≤ 16 ∧ m = n := by
  unfold arityNew
  split
  · change some n = some m ↔ _
    rw [Option.some.injEq]
    omega
  · constructor
    · intro h
      change (none : Option Nat) = some m at h
      contradiction
    · intro h
      exfalso
      omega

/-- Each class pushes one result. Loads and constants are pushes, Clip and
Where are ternary, and Median, Std and Var are reductions. -/
inductive OpEffect where
  | push | unary | binary | ternary
  | member (n : Arity)
  | reduce (n : Arity)

def OpEffect.pops : OpEffect → Nat
  | .push => 0
  | .unary => 1
  | .binary => 2
  | .ternary => 3
  | .member n => n.val + 1
  | .reduce n => n.val

/-- Depth checks from validate_ops, with an explicit bound on the entry state. -/
def validateStack (ops : List OpEffect) (depth maxDepth : Nat) : Bool :=
  match ops with
  | [] => decide (depth ≤ maxDepth ∧ depth = 1)
  | op :: rest =>
    decide (depth ≤ maxDepth ∧ op.pops ≤ depth ∧ depth - op.pops + 1 ≤ maxDepth) &&
      validateStack rest (depth - op.pops + 1) maxDepth

structure Step where
  sp : Nat
  op : OpEffect
  afterDepth : Nat

/-- Unchecked execution records every transition and returns the exit depth.
Natural subtraction saturates, so underflow must be ruled out separately. -/
def execDepth (ops : List OpEffect) (depth : Nat) : List Step × Nat :=
  match ops with
  | [] => ([], depth)
  | op :: rest =>
    let afterDepth := depth - op.pops + 1
    let tail := execDepth rest afterDepth
    (⟨depth, op, afterDepth⟩ :: tail.1, tail.2)

def Step.safe (s : Step) (limit : Nat) : Prop :=
  s.op.pops ≤ s.sp ∧ s.sp ≤ limit ∧ s.afterDepth = s.sp - s.op.pops + 1 ∧ s.afterDepth ≤ limit

theorem validateStack_sound (ops : List OpEffect) (depth maxDepth : Nat)
    (accepted : validateStack ops depth maxDepth = true) :
    (∀ s ∈ (execDepth ops depth).1, Step.safe s maxDepth) ∧
    (execDepth ops depth).2 = 1 := by
  induction ops generalizing depth with
  | nil =>
    simp only [validateStack, decide_eq_true_eq] at accepted
    exact ⟨by simp [execDepth], accepted.2⟩
  | cons op rest ih =>
    simp only [validateStack, Bool.and_eq_true, decide_eq_true_eq] at accepted
    obtain ⟨⟨entry, enough, room⟩, tail⟩ := accepted
    obtain ⟨safeTail, exitDepth⟩ := ih _ tail
    refine ⟨?_, exitDepth⟩
    intro s hs
    simp only [execDepth, List.mem_cons] at hs
    rcases hs with rfl | later
    · exact ⟨enough, entry, rfl, room⟩
    · exact safeTail s later

/-- Plan::compile writes pending[base]. Plan::lower may load any argument
at base + i. Both indices also fit the u8 destination used by emit. -/
theorem fused_slots (ops : List OpEffect) (accepted : validateStack ops 0 32 = true)
    (s : Step) (hs : s ∈ (execDepth ops 0).1) :
    let base := s.sp - s.op.pops
    base + s.op.pops = s.sp ∧ base < 32 ∧ base < 256 ∧
    ∀ i < s.op.pops, base + i < s.sp ∧ base + i < 32 ∧ base + i < 256 := by
  obtain ⟨enough, entry, afterDepth, room⟩ := (validateStack_sound ops 0 32 accepted).1 s hs
  dsimp only
  refine ⟨by omega, by omega, by omega, ?_⟩
  intro i hi
  omega

/-- Binary32 fields, represented as natural numbers before any narrowing. -/
def powerBits (k : Int) : Nat := (k + 127).toNat <<< 23

def exponent (bits : Nat) : Nat := (bits >>> 23) &&& 0xff

def fraction (bits : Nat) : Nat := bits &&& 0x7fffff

theorem powerBits_eq (k : Int) : powerBits k = (k + 127).toNat * 8388608 :=
  Nat.shiftLeft_eq (k + 127).toNat 23

theorem fraction_mod (bits : Nat) : fraction bits = bits % 8388608 :=
  Nat.and_two_pow_sub_one_eq_mod bits 23

theorem exponent_mod (bits : Nat) : exponent bits = bits / 8388608 % 256 := by
  unfold exponent
  rw [Nat.shiftRight_eq_div_pow]
  exact Nat.and_two_pow_sub_one_eq_mod (bits / 8388608) 8

/-- The integer lane of wasm128 exp after the range check. -/
theorem powerBits_fields (k : Int) (lo : -126 ≤ k) (hi : k ≤ 127) :
    powerBits k < 2^32 ∧ (powerBits k >>> 31) = 0 ∧
    exponent (powerBits k) = (k + 127).toNat ∧
    1 ≤ exponent (powerBits k) ∧ exponent (powerBits k) ≤ 254 ∧
    fraction (powerBits k) = 0 := by
  have bias : (k + 127).toNat < 256 := by omega
  have field : exponent (powerBits k) = (k + 127).toNat := by
    rw [exponent_mod, powerBits_eq, Nat.mul_div_cancel _ (show 0 < 8388608 by decide), Nat.mod_eq_of_lt bias]
  refine ⟨?_, ?_, field, ?_, ?_, ?_⟩
  · rw [powerBits_eq]
    change (k + 127).toNat * 8388608 < 4294967296
    omega
  · rw [Nat.shiftRight_eq_div_pow, powerBits_eq]
    change (k + 127).toNat * 8388608 / 2147483648 = 0
    omega
  · rw [field]
    omega
  · rw [field]
    omega
  · rw [fraction_mod, powerBits_eq]
    exact Nat.mul_mod_left _ _

/-- Valid wasm32 slices occupy at most isize::MAX bytes. -/
theorem chunk_bounds (len i : Nat) (valid : 4 * len ≤ 2147483647)
    (full : i + 4 ≤ len) :
    i + 4 < 4294967296 ∧ 4 * i + 16 = 4 * (i + 4) ∧
    4 * (i + 4) ≤ 4 * len ∧ 4 * (i + 4) < 4294967296 := by
  omega

/-- Band and u16 both occupy two bytes. The input bound is in elements. -/
theorem band_view_bounds (len : Nat) (valid : len ≤ 2147483647 / 2) :
    2 * len ≤ 2147483647 ∧ 2 * len < 4294967296 := by
  omega

/-- At exponent 99, adjacent binary32 values are spaced by 2^(99 - 23).
The decimal literal lies strictly between the two rounding midpoints. -/
theorem pow2_max_rounding :
    0x7149f2ca = (99 + 127) * 8388608 + (13234890 - 8388608) ∧
    (2 * 13234890 - 1) * 2^76 < 2 * 10^30 ∧
    2 * 10^30 < (2 * 13234890 + 1) * 2^76 := by
  decide

/-- Positive normal floats are ordered by unsigned bits. The inclusive
endpoints are 2^-20 and the nearest binary32 value to 10^30. -/
def pow2New (bits : Nat) : Option Nat :=
  if 1 ≤ exponent bits ∧ exponent bits ≤ 254 ∧
      0x35800000 ≤ bits ∧ bits ≤ 0x7149f2ca ∧ fraction bits = 0
  then some bits else none

theorem pow2_roundtrip (bits result : Nat) :
    pow2New bits = some result ↔
      result = bits ∧ ∃ k : Int, -20 ≤ k ∧ k ≤ 99 ∧ bits = powerBits k := by
  unfold pow2New
  constructor
  · intro h
    split at h
    · rename_i valid
      have hlo : 0x35800000 ≤ bits := valid.2.2.1
      have hhi : bits ≤ 0x7149f2ca := valid.2.2.2.1
      have hfrac : bits % 8388608 = 0 := by
        simpa [fraction_mod] using valid.2.2.2.2
      have eq := Option.some.inj h
      refine ⟨eq.symm, Int.ofNat (bits / 8388608) - 127, ?_, ?_, ?_⟩
      · omega
      · omega
      · rw [powerBits_eq]
        omega
    · contradiction
  · intro h
    rcases h with ⟨hres, k, lo, hi, hbits⟩
    subst hres
    subst hbits
    obtain ⟨_, _, _, emin, emax, frac⟩ := powerBits_fields k (by omega) (by omega)
    have bounds : 0x35800000 ≤ powerBits k ∧ powerBits k ≤ 0x7149f2ca := by
      rw [powerBits_eq]
      omega
    exact if_pos ⟨emin, emax, bounds.1, bounds.2, frac⟩

end RastermathProofs.Vm
