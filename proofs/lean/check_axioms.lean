import Lean
import RastermathProofs.Vm

open Lean

-- Select by defining module so private declarations and helpers are audited too.
run_cmd do
  let env ← getEnv
  let some idx := env.getModuleIdx? `RastermathProofs.Vm
    | throwError "RastermathProofs.Vm was not loaded"
  let some data := env.header.moduleData[idx.toNat]?
    | throwError "Missing module data for RastermathProofs.Vm"
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  let mut count : Nat := 0
  let mut definitions : Nat := 0
  for decl in data.constants do
    match decl with
    | .axiomInfo _ => throwError "Forbidden axiom declaration {decl.name}"
    | .thmInfo _ =>
      if decl.name.getPrefix == `RastermathProofs.Vm then
        count := count + 1
    | .defnInfo _ | .opaqueInfo _ => definitions := definitions + 1
    | _ => pure ()
    -- Only the coverage count is namespace-filtered. Audit every constant.
    for ax in ← collectAxioms decl.name do
      unless allowed.contains ax do
        throwError "{decl.name} depends on forbidden axiom {ax}"
  if count != 10 then
    throwError "Expected 10 named theorems in RastermathProofs.Vm, found {count}"
  logInfo m!"Audited {data.constants.size} declarations in RastermathProofs.Vm ({count} named theorems, {definitions} definitions)"
