# Common FatQat workflows

Read this file before you write a variational loop, a parameter scan, a batch
over data, or a noisy study. Each pattern is a condensed version of a tutorial
at <https://fatqat.readthedocs.io/en/latest/tutorials/>.

## Contents

- Variational optimization (VQE)
- Scan a grid of parameter values
- Evaluate a batch of data (QNN)
- Compare ideal and noisy runs
- Mid-circuit measurement and feedforward

The examples share these imports:

```pycon
>>> import numpy as np
>>> import fatqat as fq
>>> import fatqat.operations as ops
```

## Variational optimization (VQE)

Tutorial: `tutorials/vqe-h2/`.

- Build the ansatz once, with a `ParameterVector`. Keep it free of
  measurements.
- Each optimizer step binds the current values and makes one `Estimator.run`
  call with every Hamiltonian term. A sequential optimizer needs one result
  before it can choose the next point, so `assign_parameters` plus `run` is the
  right pattern here.
- Store coefficients in a NumPy array and combine them classically, or put the
  whole Hamiltonian into one `Observable`.

```pycon
>>> theta = fq.ParameterVector("theta", 4)
>>> ansatz = fq.Program(2)
>>> for layer in range(2):
...     for qubit in range(2):
...         ansatz.add(ops.RY(theta[2 * layer + qubit]), qubit)
...     ansatz.add(ops.CX, (0, 1))
>>> terms = [
...     fq.Observable.from_sparse([("Z", (1,), 1.0)]),
...     fq.Observable.from_sparse([("Z", (0,), 1.0)]),
...     fq.Observable.from_sparse([("ZZ", (0, 1), 1.0)]),
...     fq.Observable.from_sparse([("XX", (0, 1), 1.0)]),
... ]
>>> coefficients = np.array([0.4, -0.4, 0.2, 0.1])   # placeholder Hamiltonian
>>> estimator = fq.Estimator(fq.simulator.Simulator())
>>> def energy(values):
...     bound = ansatz.assign_parameters({theta: values})
...     return float(coefficients @ estimator.run(bound, terms).result().get_expectation())
>>> round(energy(np.zeros(4)), 6)
0.2
```

Pass `energy` to `scipy.optimize.minimize`. For a sampled energy, add
`shots=...` and `execution_config={"seed": ...}` to `estimator.run`, and report
`get_standard_error()` alongside the value.

## Scan a grid of parameter values

When every point is known in advance, use one `run_sweep` call instead of a
Python loop that rebuilds or rebinds the Program. The simulator prepares the
Program once and binds each row. For an energy landscape, use
`Estimator.run_sweep`. It returns expectations without storing a state for each
point.

```pycon
>>> gamma, beta = fq.Parameter("gamma"), fq.Parameter("beta")
>>> qaoa = fq.Program(2)
>>> qaoa.add(ops.H, 0)
>>> qaoa.add(ops.H, 1)
>>> qaoa.add(ops.CX, (0, 1))
>>> qaoa.add(ops.RZ(gamma), 1)
>>> qaoa.add(ops.CX, (0, 1))
>>> qaoa.add(ops.RX(beta), 0)
>>> qaoa.add(ops.RX(beta), 1)
>>> g, b = np.meshgrid(np.linspace(0, np.pi, 7), np.linspace(0, np.pi, 5), indexing="ij")
>>> cost = fq.Observable([("ZZ", 1.0)])
>>> rows = fq.Estimator(fq.simulator.Simulator()).run_sweep(
...     qaoa, cost, {gamma: g.ravel(), beta: b.ravel()}
... ).result()
>>> landscape = np.array([row.get_expectation() for row in rows]).reshape(g.shape)
>>> landscape.shape
(7, 5)
```

Every entry in the binding map supplies one value per row, so all the arrays
must have the same length. Flatten a grid as shown, then reshape the results.

## Evaluate a batch of data (QNN)

Tutorials: `tutorials/qnn-digits/` and `tutorials/quantum-admet/`. Bind the
trained weights, then sweep the data features as a `(N, M)` array:

```pycon
>>> features = fq.ParameterVector("x", 2)
>>> weights = fq.ParameterVector("w", 2)
>>> model = fq.Program(2)
>>> for i in range(2):
...     model.add(ops.RY(features[i]), i)
...     model.add(ops.RY(weights[i]), i)
>>> model.add(ops.CX, (0, 1))
>>> X = np.array([[0.0, 0.0], [np.pi, 0.0], [0.0, np.pi]])
>>> bound = model.assign_parameters({weights: np.zeros(2)})
>>> results = fq.Estimator(fq.simulator.Simulator()).run_sweep(
...     bound, [fq.Observable([("ZI", 1.0)]), fq.Observable([("IZ", 1.0)])], {features: X}
... ).result()
>>> np.round([r.get_expectation() for r in results], 6).tolist()
[[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]]
```

## Compare ideal and noisy runs

Tutorials: `guide/ideal-and-noisy/` and `tutorials/surface-code-memory/`.

- Run the same Program on two backends, one with `noise=` and one without. Do
  not change the Program.
- Use `density_matrix` below about 10 qubits. Use `statevector` with many shots
  above that.
- For many noisy shots with mid-circuit measurement, a surface-code-sized run
  uses
  `execution_config={"shot_parallelism": "threads", "kernel_parallelism": "serial", "seed": ...}`.
  See `performance.md`.

## Mid-circuit measurement and feedforward

A measurement can appear anywhere in the Program. A later operation can depend
on its value through `condition=(clbit, value)`. Such a Program runs each shot
separately, so it needs repeated shots, and its statevector exists only with
`shots=1`.

```pycon
>>> dynamic = fq.Program(2, 2)
>>> dynamic.add(ops.H, 0)
>>> dynamic.measure(0, 0)
>>> dynamic.add(ops.X, 1, condition=(0, 1))
>>> dynamic.add(ops.Reset, 0)
>>> dynamic.measure(1, 1)
>>> sorted(fq.simulator.Simulator().run(dynamic, shots=100, execution_config={"seed": 7}).result().get_counts())
['00', '11']
```

The compiler does not accept conditions or mid-circuit measurement. Programs
like this run directly on the general simulator, or on another backend that
supports classical control.
