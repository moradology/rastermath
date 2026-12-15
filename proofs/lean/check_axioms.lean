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
  for decl in data.constants do
    if let .axiomInfo _ := decl then
      throwError "Forbidden axiom declaration {decl.name}"
    for ax in ← collectAxioms decl.name do
      unless allowed.contains ax do
        throwError "{decl.name} depends on forbidden axiom {ax}"
    if let .thmInfo _ := decl then
      if decl.name.getPrefix == `RastermathProofs.Vm then
        count := count + 1
  if count == 0 then
    throwError "No named theorems found in RastermathProofs.Vm"
  logInfo m!"Audited {data.constants.size} declarations in RastermathProofs.Vm ({count} named theorems)"
