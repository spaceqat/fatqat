# FatQat performance checklist

Use this list before you write a large simulation, a parameter scan, a
variational loop, or a benchmark. The full explanation is in
<https://fatqat.readthedocs.io/en/latest/guide/performance/>, and the exact
options are in
<https://fatqat.readthedocs.io/en/latest/api/simulator/#runtime-and-execution>.

## 1. Estimate the memory first

For subsystem dimensions `d0, d1, ...`, the state-space size is
`D = d0 * d1 * ...`. Each qubit doubles `D` and each qutrit triples it.

| Method | Complex entries | 20 qubits (complex128) |
| --- | --- | --- |
| `statevector` | `D` | about 16 MiB |
| `density_matrix` | `D**2` | about 16 TiB |
| `unitary` | `D**2` | about 16 TiB |
| `superop` | `D**4` | not feasible |

Temporary arrays add to these numbers. If the estimate is near the machine's
memory, change the method before you tune anything else.

## 2. Pick the method for noisy runs

- Below about 10 qubits, use `density_matrix`. One run applies each noise
  channel exactly, and it is usually faster than enough statevector trajectories
  to reach the same precision.
- At larger sizes, use `statevector` and accept the sampling uncertainty. Each
  shot is then one noisy trajectory.
- `AtomArraySimulator` is an exception. Keep `statevector` there.
- Photonic circuits should use `LOSimulator`. Its fixed-photon states are far
  smaller than the full Fock space.

## 3. Request only what you need

- For counts only, pass `result_config={"counts": True, "final_state": False}`.
- For energies or correlations, use `Estimator` and pass every observable in one
  call. A matrix simulation evaluates local factors and never builds a dense
  operator for the full system.
- A sweep that requests final states keeps one state per point. Use
  `Estimator.run_sweep` when you only need expectations.

## 4. Do not rebuild in a loop

Build the Program once, with `fq.Parameter` or `fq.ParameterVector` in place of
the varying angles.

- When all points are known in advance (a grid, a scan, a batch of data), call
  `run_sweep` or `Estimator.run_sweep` once. The simulator prepares the Program
  once and only binds values for each row.
- An optimizer that picks each point from the previous result calls
  `assign_parameters` and then `run` for each step. Never rebuild the Program
  inside the loop.
- Emulators have no `run_sweep`, so loop over `run` there.

A Python loop that builds a new Program for each point is the most common reason
a FatQat script is slow.

## 5. Runtime: Numba and NumPy

- The default runtime is Numba. It compiles kernels on first use, which pays off
  for repeated runs, sweeps, and many noisy or measurement-dependent shots.
- Use NumPy (`Simulator(..., runtime="numpy")`) for a single short run, where
  compilation time would dominate.
- Custom Python callbacks always run in Python, whichever runtime you choose.

## 6. Parallelism

Start with the automatic settings. Use `execution_config={"max_workers": n}` to
cap the worker count. An explicit mode that cannot apply to the run raises a
`BackendValidationError`. It is never ignored. For example,
`shot_parallelism="threads"` on a noiseless circuit with only final measurements
raises. Change the settings only after a measurement:

| Workload | Setting |
| --- | --- |
| Large state with Numba | `kernel_parallelism="threads"`, `shot_parallelism="serial"` |
| Many independent shots, counts only | `shot_parallelism="threads"` (Numba statevector) or `"processes"`, with kernel parallelism serial |
| Little work, or a serial baseline | both `"serial"` |

Parallelize one axis at a time. A circuit with no noise and only final
measurements evolves once and then samples, so more shots do not repeat the
evolution.

## 7. Gate fusion

`execution_config={"fusion": True}` lets the engine merge adjacent operations
into one matrix. It is off by default. It works best when gates on the same
qubits are next to each other in the Program: write `RX(q0), RZ(q0), RX(q1), RZ(q1)`
rather than `RX(q0), RX(q1), RZ(q0), RZ(q1)`. `AtomArraySimulator` rejects
fusion. Measure whether it helps before you keep it.

## 8. Benchmark honestly

```python
import statistics
import time


def median_seconds(run, repeats=5):
    run()  # warm-up: Numba compilation and first-use setup
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)
```

- Compare runtimes with the same method and the same `result_config`.
- Time the first call in a fresh process separately if startup matters.
- Check that the two runtimes agree. Compare final states with `np.allclose`,
  and compare sampled runs by their distributions, not by individual samples.
