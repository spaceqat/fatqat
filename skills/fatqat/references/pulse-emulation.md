# Pulse-level emulation

Read this file before you use `TransmonEmulator` or `Atom2LevelEmulator`. An
emulator integrates the model's Hamiltonian, or its Lindblad equation, over
time. A gate in the Program runs as the calibrated pulse from the gate
implementation map. A `PulseOperation` applies controls that you write
directly. One Program can contain both.

Guide pages:
<https://fatqat.readthedocs.io/en/latest/guide/hamiltonian-emulation/>,
<https://fatqat.readthedocs.io/en/latest/guide/transmon-emulation/>,
<https://fatqat.readthedocs.io/en/latest/guide/neutral-atom-emulation/>.
Units, channel limits, and supported noise are listed in
<https://fatqat.readthedocs.io/en/latest/api/pulse-emulator/> and
<https://fatqat.readthedocs.io/en/latest/api/atom-emulators/>.

## Differences from the circuit simulators

- **States are QuTiP `Qobj`s, not NumPy arrays.** Call
  `state.full().ravel()` for an array, or `rho.diag()` for populations.
- **States hold physical levels.** A transmon keeps three levels, and the third
  shows leakage. A Program qubit is not a qutrit. Every subsystem of the model
  stays in the state, even the ones the Program does not address. Example: one
  `RX` on the two-transmon reference model returns a `(9, 1)` ket.
- **Units come from the model and its channels.** The transmon models use ns and
  rad/ns. The atom model uses µs and rad/µs, and µm for positions. Do not pass
  frequencies in GHz or MHz where the model expects an angular rate.
- **Program resources bind to model subsystems in declaration order.** Pass a
  `ResourceLayout` to choose other subsystems. A `PulseControl` names its
  physical channel directly, for example `model.control.drive("q0")`, so a
  `PulseOperation` takes no quantum targets.
- **Emulators have no `run_sweep` and no `initial_state`.** Start from the
  ground state and prepare the input with gates or pulses. To scan values, loop
  over `run`.
- **Measurement maps level 2 to the digit 1.** Measuring a transmon reports
  levels `0`, `1`, `2` as `0`, `1`, `1`. Read leakage from the final state, not
  from the counts.
- `Estimator` supports `Atom2LevelEmulator` but not `TransmonEmulator`.
- The packaged models (`load_model_document("transmon.reference")`,
  `"transmon.single"`, `"atom2level.reference"`) are reproducible examples.
  They do not describe any real device. Call
  `fq.emulator.available_model_documents()` to list them.

## Contents

- Transmon: calibrated gate and direct pulse
- Neutral atoms: Rydberg blockade
- Noise

## Transmon: calibrated gate and direct pulse

```pycon
>>> import numpy as np
>>> import fatqat as fq
>>> import fatqat.operations as ops
>>> model = fq.emulator.TransmonModel.from_document(
...     fq.emulator.load_model_document("transmon.single")
... )
>>> backend = fq.emulator.TransmonEmulator(model, method="density_matrix")
>>> rotation = fq.Program(1)
>>> rotation.add(ops.RX(np.pi / 2), 0)
>>> rho = backend.run(rotation).result().get_density_matrix()
>>> np.round(np.real(rho.diag())[:2], 3)
array([0.5, 0.5])
>>> duration = 10.0                                  # ns
>>> times = np.linspace(0.0, duration, 41)
>>> rabi = (np.pi / duration) * np.sin(np.pi * times / duration) ** 2  # rad/ns
>>> control = fq.emulator.PulseControl(
...     model.control.drive("q0"), fq.emulator.SampledWaveform(tuple(times), tuple(rabi))
... )
>>> direct = fq.Program(1)
>>> direct.add(ops.PulseOperation(duration, (control,)))
>>> populations = np.real(backend.run(direct).result().get_density_matrix().diag())
>>> f"{100 * populations[2]:.2f}%"
'0.07%'
```

- `SampledWaveform(times, values)` interpolates between its samples. Real
  values drive the X component and imaginary values drive Y.
- Several `PulseOperation` blocks on the same channel run one after another, in
  Program order. Blocks on independent resources can overlap. To schedule
  blocks as early or as late as possible, set `"ASAP"` or `"ALAP"` in
  `execution_config`. Use `start_offset` to delay a control within its block.
- For a grid of transmons, `fq.emulator.generate_transmon_grid_documents(shape=..., frequency_groups_ghz=..., seed=...)`
  returns a model document and a matching calibration document. Pass them to
  `TransmonModel.from_document`, `TransmonCalibration`, and
  `default_transmon_gate_implementation_map`. The generated pulses are analytic
  recipes. They are not optimized calibrations.
- The cost grows as `3**N` for `N` transmons, and as `9**N` with a density
  matrix.

## Neutral atoms: Rydberg blockade

```pycon
>>> atom_model = fq.emulator.Atom2LevelModel.from_document(
...     fq.emulator.load_model_document("atom2level.reference")
... )
>>> drive = fq.emulator.SampledWaveform((0.0, 0.5, 1.0), (0.0, 3.0, 0.0))  # µs, rad/µs
>>> pulse = fq.Program(2)
>>> pulse.add(ops.PulseOperation(1.0, (fq.emulator.PulseControl(atom_model.control.drive(), drive),)))
>>> arrangement = fq.emulator.AtomArrangement.chain(2, spacing=4.0)  # µm
>>> emulator = fq.emulator.Atom2LevelEmulator(atom_model, arrangement=arrangement)
>>> probabilities = np.abs(emulator.run(pulse).result().get_statevector().full().ravel()) ** 2
>>> bool(probabilities[3] < 1e-4)   # |rr> is blockaded at 4 µm
True
```

- The `AtomArrangement` holds the positions. Build one with `chain`,
  `rectangular`, `from_coordinates` (2D or 3D), or `combine`, which keeps labeled
  groups.
- `model.control.drive()` and `model.control.detuning()` act on every atom.
- Every pair of atoms interacts. To drop pairs that are farther apart, pass
  `execution_config={"interaction_cutoff": distance}`.

## Noise

Emulators accept rate or time forms only, in the inverse of the model's
`time_unit`. Read `model.time_unit` instead of guessing from a value's size.
Continuous noise acts over elapsed time and not once per gate. When a classical condition is false, its control block is
skipped, but the time still passes and drift and noise keep acting. Before you
reuse a noise model, check
<https://fatqat.readthedocs.io/en/latest/api/noise/backend-support/> to see
which declarations each emulator accepts.
