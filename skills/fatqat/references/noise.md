# Noise models

Read this file before you build a `fq.NoiseModel`. The full rules are in
<https://fatqat.readthedocs.io/en/latest/api/noise/model/> and
<https://fatqat.readthedocs.io/en/latest/api/noise/backend-support/>.

## Contents

- Three scopes
- Probability form or rate form
- Things that surprise agents
- Example: gate, idle, and readout noise

## Three scopes

`noise.add(declaration, *, operation=None, targets=None, target_positions=None)`
chooses the scope:

| Scope | Call | Notes |
| --- | --- | --- |
| After a matching operation | `add(channel, operation=ops.CX)` | `operation=ops.RX` matches every `RX`, whatever its angle. `targets` limits the rule to exact operands. `target_positions=1` picks the second operand only |
| At measurement | `add(fq.noise.ReadoutConfusion(matrix))` | No `operation`. Add `targets=q[0]` for one qubit only |
| Over elapsed time (background) | `add(channel_with_rate, targets=q[0])` | Pulse emulators only. Exactly one target |

`add` without `operation` means background or readout noise. It does not mean
"after every gate". Matrix simulators reject background channels. To put noise
after every gate, register one rule for each gate type.

## Probability form or rate form

| Backend family | Accepts | Rejects |
| --- | --- | --- |
| `Simulator`, `SCQubitSimulator`, `AtomArraySimulator`, `LOSimulator` | Probability forms: `Depolarizing(p=)`, `AmplitudeDamping(p=)`, `PhaseDamping(p=)`, `PauliChannel`, `TransitionRelaxation(p=)`, and `ReadoutConfusion`. `Loss(p=)` on `AtomArraySimulator` only | Every `rate=` form and `ThermalRelaxation` |
| `TransmonEmulator`, `Atom2LevelEmulator` | Rate or time forms, in the inverse of the model's `time_unit` (ns for transmons, µs for atoms) | Probability forms, `PauliChannel`, and `Loss` |

To use T1 and T2 on a gate-level simulator, convert them to a probability for a
chosen duration, in the same time unit as T1 and T2:

```pycon
>>> import fatqat as fq
>>> import fatqat.operations as ops
>>> relaxation = fq.noise.ThermalRelaxation(t1=50e-6, t2=70e-6)
>>> amplitude = fq.noise.AmplitudeDamping(rate=relaxation.amplitude_rate)
>>> dephasing = fq.noise.PhaseDamping(rate=relaxation.pure_dephasing_rate)
>>> idle = 1e-6
>>> idle_noise = fq.NoiseModel()
>>> idle_noise.add(fq.noise.AmplitudeDamping(p=amplitude.as_probability(idle)), operation=ops.I)
>>> idle_noise.add(fq.noise.PhaseDamping(p=dephasing.as_probability(idle)), operation=ops.I)
```

Here the noise acts on each explicit `ops.I` that you add to the Program as an
idle step. `SCQubitSimulator` has no `I` gate, so the surface-code tutorial adds
an identity rule to that simulator's implementation map.

## Things that surprise agents

- **A backend copies the model when it is built.** Calling `noise.add(...)`
  after you create the simulator has no effect on that simulator. Build a new
  backend instead.
- In `ReadoutConfusion`, columns are the true digits and rows are the reported
  digits. Each column sums to 1.
- `Depolarizing(p)` acts jointly on all selected operands. On `CX` it is
  two-qubit depolarizing. For independent single-qubit noise, add one rule for
  each `target_positions`.
- `method="unitary"` rejects any channel that matches the Program.
- `statevector` samples one noise trajectory per shot. `density_matrix` applies
  the channels exactly. Below about 10 qubits, a density matrix is usually
  faster for the same precision.
- `fq.simulator.SCQubitSimulator.default_noise_model()` returns the built-in
  reference noise for the superconducting profile.
- Rules of the same type that overlap in the same scope are rejected. Call
  `backend.validate_noise_model(noise)` to check a model without running a
  Program.

## Example: gate, idle, and readout noise

```pycon
>>> bell = fq.Program(2, 2)
>>> bell.add(ops.H, 0)
>>> bell.add(ops.CX, (0, 1))
>>> bell.measure_all()
>>> noise = fq.NoiseModel()
>>> noise.add(fq.noise.Depolarizing(p=0.12), operation=ops.CX)
>>> noise.add(fq.noise.ReadoutConfusion([[0.98, 0.04], [0.02, 0.96]]))
>>> noisy = fq.simulator.Simulator(method="density_matrix", noise=noise)
>>> noisy.run(bell, shots=4_000, execution_config={"seed": 7}).result().get_counts()
{'00': 1853, '01': 201, '10': 204, '11': 1742}
```
