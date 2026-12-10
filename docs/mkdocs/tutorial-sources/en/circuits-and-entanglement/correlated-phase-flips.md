---
title: Can two identical error rates hide different logical noise?
description: Compare independent and shared phase flips at fixed single-qubit error rates using the coherence of an encoded qubit.
figure_alts:
  - Shared flips preserve logical coherence at every error rate. Independent flips suppress it most strongly at one half. Both models keep the same populations.
---

# Can two identical error rates hide different logical noise?

> For words, like Nature, half reveal<br>
> And half conceal the Soul within.
>
> Alfred, Lord Tennyson, [In Memoriam A. H. H., V](https://rpo.library.utoronto.ca/content/memoriam-h-h-obiit-mdcccxxxiii-5)

A single-qubit error rate tells half the story. Two devices can report the same rate on each qubit while one preserves the encoded phase and the other erases it. The missing detail is how often the flips coincide.

Two qubits each suffer a phase flip with probability $p$ after a CZ gate.
Does the encoded qubit retain its phase? The answer depends on how often
only **one** qubit flips. We can test this with a density matrix, without
sampling individual errors.

## Prepare a phase-sensitive state

Encode $|0_L\rangle=|01\rangle$ and $|1_L\rangle=|10\rangle$.
Prepare $(|0_L\rangle+i|1_L\rangle)/\sqrt{2}$. A CZ leaves this subspace
unchanged, so each CZ provides one place to apply a noise rule.
The phase $i$ lets us check the sign of the imaginary coherence.

```python
import matplotlib.pyplot as plt
import numpy as np

import fatqat as fq
import fatqat.operations as ops


def prepare(rounds):
    circuit = fq.Program(2)
    circuit.add(ops.H, 0)
    circuit.add(ops.S, 0)
    circuit.add(ops.CX, (0, 1))
    circuit.add(ops.X, 1)
    for _ in range(rounds):
        circuit.add(ops.CZ, (0, 1))
    return circuit
```

## Hold the marginal error rates fixed

A shared flip applies $ZZ$ with probability $p$. It contributes the same
minus sign to both codewords. Independent flips apply exactly one $Z$
with probability $2p(1-p)$, reversing the relative sign. FatQat assigns
the unused probability to $II$ in both channels.

```python
def evolve(circuit, p, shared):
    terms = {"ZZ": p} if shared else {
        "ZI": p * (1 - p), "IZ": p * (1 - p), "ZZ": p**2
    }
    noise = fq.NoiseModel()
    noise.add(fq.noise.PauliChannel(terms), operation=ops.CZ)
    backend = fq.simulator.Simulator("DM", runtime="numpy", noise=noise)
    return backend.run(circuit).result().get_density_matrix()
```

## Compare the entire state with the prediction

Write $C=-2\,\mathrm{Im}\,\rho_{01,10}$. The initial value is one.
Each independent round multiplies $C$ by $1-4p(1-p)=(1-2p)^2$.
After $m$ fresh rounds the predicted coherence is $(1-2p)^{2m}$.
Shared flips leave $C=1$. Both populations stay at one half.

```python
rates = np.linspace(0, 1, 21)
curves = {}
errors = []
for shared, rounds in [(True, 3), (False, 1), (False, 3)]:
    circuit = prepare(rounds)
    values = []
    for p in rates:
        rho = evolve(circuit, float(p), shared)
        c = 1.0 if shared else (1 - 2 * p) ** (2 * rounds)
        expected = np.zeros((4, 4), complex)
        expected[1:3, 1:3] = np.array([[1, -1j * c], [1j * c, 1]]) / 2
        np.testing.assert_allclose(rho, expected, atol=1e-12, rtol=0)
        errors.append(np.max(np.abs(rho - expected)))
        values.append(-2 * rho[1, 2].imag)
    label = "Shared, 3 rounds" if shared else f"Independent, m = {rounds}"
    curves[label] = values
    print(f"{label}, C at p = 0.5: {values[10]:z.3f}")
print(f"{len(errors)} density matrices, largest entry error {max(errors):.2e}")
```

```python
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
for (label, values), marker in zip(curves.items(), ["o", "s", "^"]):
    ax.plot(rates, values, marker=marker, markersize=4, label=label)
ax.set(xlabel="Single-qubit flip probability p", ylabel="Logical coherence C",
       ylim=(-0.05, 1.08), title="Equal local error rates, different logical coherence")
ax.legend(loc="center", framealpha=0.95)
plt.show()
```

At $p=1/2$ the independent channel removes all logical coherence. A
computational-basis histogram would still give the same two populations
as the shared channel. To distinguish the models experimentally, measure
logical $Y$, which equals $Y\otimes X$ on this code space.

At $p=1$ both models always apply $ZZ$ and the curves meet again. This
example assumes ideal preparation, fresh discrete Pauli errors after
each CZ, and no leakage. A continuous thermal bath would require its own
dynamics.
