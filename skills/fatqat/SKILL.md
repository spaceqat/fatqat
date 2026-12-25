---
name: fatqat
description: Writes, runs, and speeds up quantum programs with the FatQat Python package (`import fatqat`). Use when code imports fatqat, or when the user asks to build a FatQat Program, simulate a circuit with or without noise, estimate observables, run a variational or parameter-scan study, check a Program against superconducting or neutral-atom hardware rules, compile a circuit, emulate pulses, or make a FatQat simulation faster.
---

# Writing code with FatQat

FatQat is a new package, so models know little about its API. It is not
Qiskit, Cirq, or QuTiP. When you are unsure of a method, look it up in the
installed version instead of guessing:

```python
# guide-test: skip
import fatqat as fq
print(fq.__version__)
help(fq.Program.add)  # or inspect.signature(...) for exact arguments
```

The documentation is at <https://fatqat.readthedocs.io/en/latest/>. Its
examples run in CI. The reference files in this skill cover specific tasks:

| Read | Before you |
| --- | --- |
| [references/workflows.md](references/workflows.md) | write a variational loop, a parameter scan, a data batch, or a noisy study |
| [references/performance.md](references/performance.md) | run anything large, slow, or repeated, or benchmark |
| [references/noise.md](references/noise.md) | build a `NoiseModel` |
| [references/hardware-profiles.md](references/hardware-profiles.md) | use `SCQubitSimulator`, `AtomArraySimulator`, `LOSimulator`, or the compiler |
| [references/pulse-emulation.md](references/pulse-emulation.md) | use `TransmonEmulator` or `Atom2LevelEmulator` |

## The core pattern

A `Program` lists operations in order. A backend runs it and returns a
completed `Job`. Call `.result()` on the Job to get a `Result`.

```pycon
>>> import numpy as np
>>> import fatqat as fq
>>> import fatqat.operations as ops
>>> program = fq.Program(2, 2)            # 2 qubits, 2 classical bits
>>> program.add(ops.H, 0)                 # ops.H is already a gate instance
>>> program.add(ops.CX, (0, 1))           # several targets: one tuple, control first
>>> program.add(ops.RZ(0.3), 1)           # angle gates are constructed, in radians
>>> program.measure_all()
>>> backend = fq.simulator.Simulator()
>>> counts = backend.run(program, shots=1000, execution_config={"seed": 7}).result().get_counts()
>>> sorted(counts)
['00', '11']
```

Rules that differ from other frameworks:

- Add every operation with `program.add(operation, targets)`. There are no
  per-gate methods such as `program.h(0)`. Fixed gates (`ops.H`, `ops.X`,
  `ops.CX`, `ops.CZ`, `ops.Put`) are instances, so do not call them.
  The controlled-X gate is `CX`, not `CNOT`.
- Pass several targets as one tuple: `add(ops.CX, (0, 1))`, never
  `add(ops.CX, 0, 1)`. A plain list such as `add(ops.H, [0, 1, 2])` raises.
- To apply a gate to several slots, index a register: `q[1:3]`, `q[[0, 2]]`, or
  `q.all()`. Each selected slot gets the gate. `fq.broadcast(ops.RX, [0.1, 0.2])`
  gives each slot its own angle.
- Name registers with `fq.QuantumRegister(n, name=...)` and
  `fq.ClassicalRegister(n, name=...)`, pass them to
  `fq.Program([data], [readout])`, and target `data[0]`. A bare integer works
  only while the Program has one register of that kind. The name is a label,
  so keep the register object and use it.
- Feedforward: `program.add(ops.X, 1, condition=(0, 1))` runs when classical
  bit 0 holds 1. Add a reset with `program.add(ops.Reset, 0)`.
- For qudits, create the register with `dim=3` or higher. A measurement writes
  to a classical register of the same `dim`.
- Defaults: `Simulator.run` uses `shots=1024`. `Estimator.run` uses `shots=0`,
  which gives exact values. A Program without measurements returns its final
  state.

## Parameters

Use `fq.Parameter("theta")` or `fq.ParameterVector("theta", n)`. Bind with the
object, not its name: `{theta: 0.4}` or `{vector: array}`.
`assign_parameters` returns a new Program and leaves the template unchanged.
Build the template once:

- **One point at a time** (an optimizer step): use
  `template.assign_parameters({...})` and then `run`.
- **Many known points** (a grid, a scan, a batch of data): make one
  `run_sweep(template, {theta: values})` call. For a `ParameterVector`, pass an
  `(N, M)` array. You get one `Result` per row, in order.
- Emulators have no `run_sweep`. Loop over `assign_parameters` and `run`.

```pycon
>>> theta = fq.Parameter("theta")
>>> template = fq.Program(1)
>>> template.add(ops.RY(theta), 0)
>>> sweep = backend.run_sweep(
...     template,
...     {theta: np.linspace(0, np.pi, 3)},
...     result_config={"counts": False, "final_state": True},
... ).result()
>>> [round(float(abs(r.get_statevector()[1]) ** 2), 3) for r in sweep]
[0.0, 0.5, 1.0]
```

## Expectation values

Use `fq.Estimator(backend)` for energies and correlations. Do not convert
counts by hand or build dense matrices. Pass all observables in one call so they
share one state evolution. The Program must contain no measurements, so keep a
measurement-free copy for estimation.

```pycon
>>> bell = fq.Program(2)
>>> bell.add(ops.H, 0)
>>> bell.add(ops.CX, (0, 1))
>>> estimator = fq.Estimator(fq.simulator.Simulator())
>>> zz = fq.Observable([("ZZ", 1.0)])
>>> energy = fq.Observable([("XX", 0.5), ("ZI", -1.0)])
>>> np.round(estimator.run(bell, [zz, energy]).result().get_expectation(), 6).tolist()
[1.0, 0.5]
```

- A Pauli label lists qubit 0 first, so `"ZI"` is Z on qubit 0. Coefficients
  are real.
- `fq.Observable.from_sparse([("ZZ", (0, 3), 1.0)])` names the qubits a term
  acts on. It also accepts `fatqat.observable.Projector` and `NumberOperator`
  terms.
- With a positive `shots`, call `get_standard_error()` as well as
  `get_expectation()`.
- `Estimator.run_sweep(program, observables, {param: values})` returns
  expectations for each point without storing states.
- The Estimator works with the gate-level simulators, `LOSimulator`, and
  `Atom2LevelEmulator`. It does not work with `TransmonEmulator`.

## Choose the backend for the question

| Question | Backend |
| --- | --- |
| Does the algorithm work, and how does noise change it? | `fq.simulator.Simulator(method=..., noise=...)`. The methods are `"statevector"` (default, alias `"SV"`), `"density_matrix"` (`"DM"`), `"unitary"`, and `"superop"` |
| Does it fit a superconducting chip (native `X`, `SX`, `RZ`, `CZ`, and couplings)? | `fq.simulator.SCQubitSimulator`. Compile logical circuits with `fq.compiler.compile_to_sc` |
| Does it fit a neutral-atom array (atom loading, pairing, loss)? | `fq.simulator.AtomArraySimulator` |
| Photons in optical modes | `fq.simulator.LOSimulator` |
| What happens during the pulses (leakage, timing, blockade)? | `fq.emulator.TransmonEmulator` and `fq.emulator.Atom2LevelEmulator` |

Noise does not need an emulator. Every gate-level simulator accepts a
`NoiseModel`. A backend never rewrites a Program to make it fit. An unsupported
operation, an uncoupled pair, or an unknown configuration key raises a
`BackendValidationError`, or its subclass `UnsupportedOperationError`. Read the
message and fix the Program. Do not catch the error and silently switch backend.

## Read results correctly

- **Order is the reverse of Qiskit.** Classical slot 0 is the leftmost
  character of a count string. Qubit 0 is the most-significant index of a
  state, and the first letter of a Pauli label. A local gate matrix treats its
  first target as most significant. Convert before you compare numbers with
  Qiskit.
- Use `get_counts_as_tuples()` when slots have different dimensions, or when a
  digit can be `2`, as for lost atoms.
- A Result holds only what the run produced. Check `result.available_data`, and
  request fields with `result_config` (`counts`, `final_state`,
  `final_classical_state`). An accessor for a missing field raises
  `ResultFieldUnavailableError`.
- Set `execution_config={"seed": ...}` for repeatable samples. The individual
  samples change with the runtime and the parallel mode, so compare
  distributions, not individual samples.
- A noisy or measurement-dependent statevector run has no single final state.
  Use `method="density_matrix"` for the average, or `shots=1` for one
  trajectory.

## Custom gates

Write a gate defined by a matrix as a frozen dataclass that subclasses
`ops.Operation`, with class attributes `name` and `num_subsystems`. Register a
rule in an implementation map, then pass the map to the simulator.
Start from `fatqat.implementation.default_matrix_implementation_map()`. A map
you pass replaces the default map, so a map without the built-in gates loses
them. Use `CustomOperation` only for a step that is not a matrix. See
<https://fatqat.readthedocs.io/en/latest/api/implementation/#define-your-own-gate>.

## Save, import, and draw

- `program.to_json()` and `fq.Program.from_json(text, parameters=[...])` save a
  Program without loss.
- `fatqat.qasm.from_qasm` and `to_qasm` exchange bound qubit circuits with
  OpenQASM 2 and 3.
- `fatqat.qiskit.circuit_to_program` converts a Qiskit circuit.
- `program.draw()` returns a Matplotlib figure, and `program.draw("text")`
  returns a string. `result.draw()` plots counts.

## Where to look

Find these pages under <https://fatqat.readthedocs.io/en/latest/>:

| Task | Page |
| --- | --- |
| Registers, selections, feedforward, parameters, qudits | `guide/program/` |
| Simulator methods, sampling, sweeps | `guide/simulation/` |
| Noise | `guide/ideal-and-noisy/`, `api/noise/` |
| Expectation values | `guide/interpret-results/`, `api/estimator/` |
| Choosing a backend | `guide/execution-models/` |
| Device rules and compiling | `guide/superconducting-simulation/`, `guide/atom-array-simulation/`, `guide/compiler/` |
| Pulses | `guide/hamiltonian-emulation/`, `guide/transmon-emulation/`, `guide/neutral-atom-emulation/` |
| OpenQASM and Qiskit | `guide/interoperability/` |
| Speed and memory | `guide/performance/` |
| Error messages | `guide/troubleshooting/` |
| Full studies (VQE, QAOA, QNN, surface code, atom loss, pulse calibration, ...) | `tutorials/` |
| Exact signatures, units, and validation rules | `api/` |

When something fails, reduce the problem first. Keep one register and one
operation and run it on the general `Simulator`. Then add back the target
backend and the remaining operations one at a time. The step where the failure
appears shows which part to inspect.
