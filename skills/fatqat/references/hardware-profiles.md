# Hardware-profile simulators and the compiler

Read this file before you run a Program on `SCQubitSimulator`,
`AtomArraySimulator`, or `LOSimulator`, or before you compile a circuit. These
simulators still evolve a statevector or density matrix gate by gate. They also
enforce device rules: native operations, connectivity, placement, and atom
occupancy. They never rewrite a Program to make it fit. A Program that breaks
a rule raises an error.

## Contents

- Superconducting profile
- Neutral-atom array profile
- Linear optics
- Compiling a logical circuit

Guide pages:
<https://fatqat.readthedocs.io/en/latest/guide/superconducting-simulation/>,
<https://fatqat.readthedocs.io/en/latest/guide/atom-array-simulation/>,
<https://fatqat.readthedocs.io/en/latest/guide/linear-optics/>,
<https://fatqat.readthedocs.io/en/latest/guide/compiler/>.

## Superconducting profile

`SCQubitSimulator` takes the number of sites and the coupling graph. Ask the
profile which operations it supports instead of guessing. `H` and `CX` are not
native. The native set is `X`, `SX`, `RZ`, and `CZ`:

```pycon
>>> import numpy as np
>>> import fatqat as fq
>>> import fatqat.operations as ops
>>> couplings = ((0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5))
>>> profile = fq.simulator.SCQubitSimulator(num_qubits=6, couplings=couplings)
>>> profile.implementation_map.supports(ops.H)
False
>>> profile.implementation_map.supports(ops.CZ)
True
```

A `ResourceLayout` places Program qubits on device sites. A two-qubit gate must
act on a coupled pair:

```pycon
>>> q = fq.QuantumRegister(2, name="q")
>>> native = fq.Program([q])
>>> native.add(ops.X, q[0])
>>> native.add(ops.X, q[1])
>>> native.add(ops.CZ, (q[0], q[1]))
>>> try:
...     profile.run(native, resource_layout=fq.ResourceLayout({q[0]: 0, q[1]: 4}))
... except fq.errors.UnsupportedOperationError as error:
...     print(error)
CZGate is not supported on device operands (0, 4)
>>> layout = fq.ResourceLayout({q[0]: 0, q[1]: 1})
>>> state = profile.run(native, resource_layout=layout).result().get_statevector()
>>> int(np.argmax(np.abs(state) ** 2))
3
```

The profile has built-in reference noise:
`fq.simulator.SCQubitSimulator.default_noise_model()`. Pass it as `noise=`,
together with `method="density_matrix"` for small circuits.

## Neutral-atom array profile

`AtomArraySimulator` tracks which sites hold atoms and which atoms are paired.
Its native gates are `RX`, `RY`, `RZ`, and `CZ`. Write `H` and `CX` in terms
of these gates, or compile them with `compile_to_na`. Sites start empty. Use
`Put` to load atoms, and `Pair` before `CZ`. Leaving out `Pair` is a Program
error:

```pycon
>>> atoms = fq.Program(2, 2)
>>> atoms.add(ops.Put, (0, 1))
>>> atoms.add(ops.Pair, (0, 1))
>>> atoms.add(ops.RX(np.pi), 0)
>>> atoms.add(ops.CZ, (0, 1))
>>> atoms.add(ops.Unpair, (0, 1))
>>> atoms.measure_all()
>>> fq.simulator.AtomArraySimulator().run(
...     atoms, shots=8, execution_config={"seed": 7}
... ).result().get_counts()
{'10': 8}
```

- `fq.noise.Loss(p)` removes atoms. A missing atom is not an error: gates find
  nothing to act on, and measurement reports the erasure digit `2`. Expect
  count keys such as `'2'` when you model loss, and use
  `get_counts_as_tuples()` to analyze them. Attach `Loss` to `Put` to model a
  failed load.
- `Estimator` needs a Program without loss. Build a version without
  measurements for it.
- `fq.noise.Depolarizing` attached to `Pair` or `Unpair` changes the state but
  never removes an atom.
- Keep `method="statevector"` on this simulator. Its density-matrix trade-off
  differs from the general simulator's.
- This simulator does not integrate a Hamiltonian or compute atom trajectories.
  For laser-pulse physics, use `Atom2LevelEmulator` (see `pulse-emulation.md`).

## Linear optics

Photonic circuits use `ModeRegister`, `CountRegister`, and `LOSimulator`.
Photons enter through `initial_state`. A mode not listed in the `BasisState`
starts empty:

```pycon
>>> import math
>>> from fatqat.simulator import BasisState, LOSimulator
>>> modes = fq.ModeRegister(2)
>>> photon_counts = fq.CountRegister(2)
>>> splitter = fq.Program([modes], [photon_counts])
>>> splitter.add(ops.BeamSplitter(math.pi / 4), (modes[0], modes[1]))
>>> splitter.measure((modes[0], modes[1]), (photon_counts[0], photon_counts[1]))
>>> LOSimulator().run(
...     splitter, shots=1000, initial_state=BasisState({modes[0]: 1, modes[1]: 1}),
...     execution_config={"seed": 7},
... ).result().get_counts()
{'02': 502, '20': 498}
```

The default method, `"fixed_photon_state"`, stores only arrangements of the
photons you send in. Read the state with `get_fixed_photon_state()` and index it
with `fatqat.simulator.fixed_photon_index`. For photon-count probabilities, use
an `Estimator` with `fatqat.observable.Projector`.

## Compiling a logical circuit

The compiler module is still changing. Pin the FatQat version when results must
be reproducible.

1. Build the circuit as a `fq.LogicalProgram`, not a `Program`. It has the same
   `add` and `measure` interface, and you can simulate it directly.
2. Compile it. Use `fq.compiler.compile_to_sc(circuit, fq.compiler.SCTarget(num_qubits=..., couplings=...), seed=...)`
   for a superconducting target. Use
   `fq.compiler.compile_to_na(circuit, load_architecture("default"))` for neutral
   atoms, importing `load_architecture` from `fatqat.compiler.algorithms`. For
   OpenQASM source, use `compile_qasm_to_sc` or `compile_qasm_to_na`.
3. Run the result on the matching simulator. Give `SCQubitSimulator` the
   target's couplings, or pass the simulator itself to `compile_to_sc` so its
   implementation map constrains routing.

Limits:

- Only static circuits compile, and only with numeric parameters. Call
  `assign_parameters` first.
- Measurements must come at the end.
- Classical conditions, feedforward, mid-circuit measurement, multi-controlled
  gates, and qudits do not compile. They still run on the general simulator.
- An operation that does not compile raises `fq.compiler.PassError`, which
  names the compiler stage.
- `compiled.output` holds the final representation, and `compiled.route` lists
  the stages that ran.
