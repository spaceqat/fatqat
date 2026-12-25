---
title: Does teleportation preserve entanglement in every branch?
description: Keep the two measurement bits and use a Bell measurement to identify a missing or miswired correction in a teleportation circuit.
figure_alts:
  - A table of measured Bell labels by sender outcome. Correct feedforward gives 00 in all four branches. A missing Z or swapped controls produces a distinct branch pattern.
---

# Does teleportation preserve entanglement in every branch?

> If they be two, they are two so<br>
> As stiff twin compasses are two
>
> John Donne, [A Valediction: Forbidding Mourning](https://poets.org/poem/valediction-forbidding-mourning)

Donne follows the moving foot of a compass by keeping the other fixed. We leave one qubit untouched and teleport its partner. Their final Bell measurement tells us whether the relationship survived.

A receiver can have the correct populations even when a teleportation
circuit loses phase information. Entangle the input with a reference
qubit and leave the reference untouched during transmission. If the
protocol succeeds, the receiver and reference should share the original
Bell state. Keep the sender's two bits so a failed check can be traced
to a particular correction.

## Teleport half of a Bell pair

Qubit 0 is the reference, 1 the input, 2 the sender's half of the
resource pair, and 3 the receiver. The sender measures bits $a,b$.
The receiver needs $X^b$ followed by $Z^a$.

```python
import matplotlib.pyplot as plt
import numpy as np

import fatqat as fq
import fatqat.operations as ops


def circuit(mode):
    p = fq.Program(4, 4)
    for left, right in [(0, 1), (2, 3)]:
        p.add(ops.H, left)
        p.add(ops.CX, (left, right))
    p.add(ops.CX, (1, 2))
    p.add(ops.H, 1)
    p.measure(1, 0)
    p.measure(2, 1)
    x_bit, z_bit = (0, 1) if mode == "swapped" else (1, 0)
    p.add(ops.X, 3, condition=(x_bit, 1))
    if mode != "omit Z":
        p.add(ops.Z, 3, condition=(z_bit, 1))

    # Undo Bell preparation on the reference and receiver, then read Z and X errors.
    p.add(ops.CX, (0, 3))
    p.add(ops.H, 0)
    p.measure(0, 2)
    p.measure(3, 3)
    return p
```

## Predict the two verification bits

Up to a global phase, the uncorrected receiver carries $X^b Z^a$.
If the circuit actually applies $X^x$ and $Z^z$, the remaining Pauli
error has phase bit $a\oplus z$ and bit-flip bit $b\oplus x$.
The inverse Bell circuit returns these bits in that order.

| Correction | Expected verification bits |
| --- | --- |
| Correct | $00$ |
| Omit Z | $(a,0)$ |
| Swap controls | $(a\oplus b,a\oplus b)$ |

This prediction uses only Pauli algebra. Check it against every
observed four-bit count key and require all four sender outcomes.

```python
modes = ["correct", "omit Z", "swapped"]
observed = np.full((3, 4), -1, dtype=int)
for method in ["SV", "DM"]:
    backend = fq.simulator.Simulator(method, runtime="numpy")
    for row, mode in enumerate(modes):
        result = backend.run(
            circuit(mode), shots=256, execution_config={"seed": 66}
        ).result()
        counts = result.get_counts_as_tuples()
        seen = set()
        failures = 0
        for (a, b, phase, flip), weight in counts.items():
            predicted = {
                "correct": (0, 0),
                "omit Z": (a, 0),
                "swapped": (a ^ b, a ^ b),
            }[mode]
            assert (phase, flip) == predicted
            seen.add((a, b))
            observed[row, 2 * a + b] = 2 * phase + flip
            if phase or flip:
                failures += weight
        assert len(seen) == 4
        assert (failures == 0) == (mode == "correct")
        print(f"{method} {mode}: {failures}/256 failed Bell checks, all 4 branches seen")
```

```python
from matplotlib.colors import ListedColormap

fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
ax.imshow(observed, cmap=ListedColormap(["#c9eddd", "#dddddd", "#ffdeac", "#f6b5ba"]),
          vmin=0, vmax=3, aspect="auto")
for (row, col), value in np.ndenumerate(observed):
    ax.text(col, row, f"{value:02b}", ha="center", va="center", fontsize=14)
ax.set_xticks(range(4), ["00", "01", "10", "11"])
ax.set_yticks(range(3), modes)
ax.set(xlabel="Sender bits ab", title="Bell check bits (phase, flip)")
plt.show()
```

A missing Z fails exactly when $a=1$. Swapping the controls fails exactly
when $a$ and $b$ differ. Both mistakes therefore fail half the time on
average in the ideal circuit. Keeping the branch labels tells them apart.

The final Bell measurement is a joint verification operation on the
reference and receiver. It requires bringing them together or implementing
an equivalent measurement. The simulated circuits assume ideal preparation,
gates and readout. Finite samples check the predicted branches without
certifying an arbitrary noisy device.
