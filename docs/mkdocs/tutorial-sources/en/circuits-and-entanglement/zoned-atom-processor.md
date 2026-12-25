---
title: "Model a zoned neutral-atom processor"
description: "Define the operations of a zoned neutral-atom processor, follow its atoms, and build a simulator, a noise model and a time and error budget for it on FatQat."
icon: material-atom
figure_alts:
  - "The traps of the model processor: a readout zone with an extra row, a storage zone, and an entangling zone of gate sites with two traps each."
  - "The Bell-pair program drawn as a circuit of processor operations: Load, Raman, Pickup, Move, Rydberg, LocalRaman, Dropoff and measurements."
  - "The equivalent circuit: RY on every qubit, four CZ gates, RY on the moved qubits, a barrier and eight measurements."
  - "Animation of the Bell-pair program: the storage atoms move along the lane to the entangling zone, the atoms light up at the Raman pulses, the Rydberg pulse and the measurement, and all atoms move to readout."
  - "Total time and success probability of the Bell-pair program for grids up to 800 atoms: the time grows slowly and the success probability falls exponentially."
---

# Model a zoned neutral-atom processor

Neutral-atom processors can move their qubits during a computation. This makes it possible to bring any two atoms together for a two-qubit gate, and recent machines use it to divide the chip into zones with different roles. A program for such a processor is not a list of gates: it loads atoms, moves them between zones and fires laser pulses, and which atoms get entangled depends on where they are at that moment.

In this tutorial we model a small processor of this kind and write programs in its own operations. We will

- define the operations of the processor as FatQat operations,
- describe the processor: where its traps are and how long each step takes,
- follow the atoms through a program and check it against the processor's rules,
- build a simulator backend for the processor on top of FatQat's `Simulator`,
- estimate how long a program takes and how well it works, for hundreds of atoms, and
- animate the atoms as they move.

Everything is built from scratch in this notebook. Lengths are in µm and times in µs.

## The processor

Each qubit is a single atom held in a static optical trap. To move atoms, the processor has an acousto-optic deflector (AOD), which makes a movable grid of tweezers: one at every crossing of a set of columns and a set of rows. The AOD lifts atoms out of their traps, carries them across the chip and sets them down in other traps. Because the tweezers form a grid, the AOD cannot lift two atoms at opposite corners of a square without also lifting the other two corners. Each transfer takes a few hundred microseconds and may lose the atom, so moving atoms is slow compared with gates.

A global Raman beam rotates every atom at once, and a focused Raman beam rotates selected atoms. A Rydberg laser pulse applies a `CZ` gate to every pair of atoms that sit within a few micrometres of each other in the region it lights, while atoms further apart are unaffected. Which atoms get entangled is therefore decided by where the atoms are, not by naming them in the program.

Following Bluvstein et al., *Nature* 626, 58 (2024), the chip is divided into three zones:

- a **storage zone**, where atoms wait away from the Rydberg laser,
- an **entangling zone**, lit by the Rydberg laser and divided into gate sites, each with two traps 2 µm apart for the two atoms of a pair,
- a **readout zone**, where atoms are measured.

A typical computation loads the atoms, brings pairs together on gate sites, fires a Rydberg pulse, moves the atoms on, and finally carries them to readout. Each of these steps becomes an operation in the next section, and each restriction above becomes a rule that our model checks.

```python
from dataclasses import dataclass, field
from itertools import pairwise
from math import dist, exp, pi, sqrt

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

import fatqat as fq
import fatqat.operations as ops
from fatqat.emulator import AtomArrangement
from fatqat.errors import BackendValidationError as RuleError
```

## Operations

A FatQat operation is a frozen dataclass. Gates given by a matrix subclass `ops.Operation`; steps that are not a matrix, like ours, subclass `ops.CustomOperation`. The class sets the number of targets in `num_subsystems`, where `None` allows any positive number of targets and `0` allows none, and it is named after the class. Parameters are ordinary dataclass fields. An operation only describes a step of the program; what the step does is decided by the code that runs the program, which we write below.

Our processor has seven operations:

| Operation | Targets | What it does |
|---|---|---|
| `Load(positions)` | atoms | places one atom in each of the given traps |
| `Pickup(aod)` | atoms | the AOD lifts these atoms out of their traps |
| `Move(aod, by)` | none | shifts everything the AOD holds by `by = (dx, dy)` |
| `Dropoff(aod)` | none | puts the atoms back into the traps below them |
| `Raman(rotation)` | none | the global beam rotates every atom |
| `LocalRaman(rotation)` | atoms | the focused beam rotates the given atoms |
| `Rydberg()` | none | a pulse that applies `CZ` on every occupied gate site |

`Move` and `Rydberg` take no targets. Which atoms they affect depends on where the atoms are, and that is for the processor to work out.

```python
@dataclass(frozen=True)
class Load(ops.CustomOperation):
    num_subsystems = None
    positions: tuple


@dataclass(frozen=True)
class Pickup(ops.CustomOperation):
    num_subsystems = None
    aod: str


@dataclass(frozen=True)
class Move(ops.CustomOperation):
    num_subsystems = 0
    aod: str
    by: tuple


@dataclass(frozen=True)
class Dropoff(ops.CustomOperation):
    num_subsystems = 0
    aod: str


@dataclass(frozen=True)
class Raman(ops.CustomOperation):
    num_subsystems = 0
    rotation: ops.Operation


@dataclass(frozen=True)
class LocalRaman(ops.CustomOperation):
    num_subsystems = None
    rotation: ops.Operation


@dataclass(frozen=True)
class Rydberg(ops.CustomOperation):
    num_subsystems = 0
```

## The model of the processor

`ZonedAtomModel` collects everything we need to know about a particular processor. The traps are an `AtomArrangement`, and the group labels of the arrangement name the zones. The i-th trap of `entangling_left` and the i-th trap of `entangling_right` form one gate site.

The other fields give the names of the AODs, how fast an AOD can accelerate, how long each step takes, the error probability of each step, and the coherence time $T_2$. The numbers are typical of current machines but do not describe a particular one.

```python
@dataclass(frozen=True)
class ZonedAtomModel:
    traps: AtomArrangement
    aods: tuple = ("AOD",)
    # µm/µs²; a move over d µm takes sqrt(6 d / acceleration) µs
    acceleration: float = 0.0165
    # µs
    durations: dict = field(default_factory=lambda: dict(
        transfer=300, rydberg=0.27, raman=5, local_raman=6, measure=500))
    # per atom, except per pair for cz
    error_probabilities: dict = field(default_factory=lambda: dict(
        transfer=1e-3, cz=5e-3, raman=1e-4, local_raman=1e-3, measure=2e-3))
    # µs; an atom that waits for a time t has an error probability t / t2
    t2: float = 1.5e6
```

For our examples we place the three zones side by side, each a grid of sites 10 µm apart. The readout zone has an extra row of traps halfway between its rows, so that the two atoms of a pair can be imaged 5 µm apart.

```python
PITCH = 10.0  # µm between sites
GAP = 2.0     # µm between the two traps of a gate site


def grid(x0, rows, cols):
    return [(x0 + PITCH * c, PITCH * r) for r, c in np.ndindex(rows, cols)]


def span(cols):
    return PITCH * cols + 20  # distance between the zones


def zoned_model(rows, cols):
    s = span(cols)
    readout, left = grid(0, rows, cols), grid(2 * s, rows, cols)
    zones = {
        "readout": readout + [(x, y + PITCH / 2) for x, y in readout],
        "storage": grid(s, rows, cols),
        "entangling_left": left,
        "entangling_right": [(x + GAP, y) for x, y in left],
    }
    traps = AtomArrangement.combine(*(
        AtomArrangement.from_coordinates(points, label=zone)
        for zone, points in zones.items()))
    return ZonedAtomModel(traps)


model = zoned_model(2, 2)
```

To see the layout we write a small drawing function. It draws the traps as open circles and labels the zones. Optionally it also draws atoms as dots, orange while an AOD holds them, a yellow disc behind each pair that receives a `CZ`, a purple disc behind each atom that a Raman pulse rotates, and a green disc behind each atom that is measured. We will use the same function for the animation at the end.

```python
def draw(ax, model, positions=(), held=(), pairs=(), rotated=(), measured=(),
         title=""):
    # positions: {atom: (x, y)}; held: atoms in an AOD; pairs: CZ pairs;
    # rotated: atoms a Raman pulse rotates; measured: atoms being measured
    ax.clear()
    ax.set_aspect("equal")
    ax.axis("off")
    points = [c[:2] for c in model.traps.coordinates]
    xs, ys = zip(*points)
    for zone, sites in model.traps.groups.items():
        x, y = zip(*(points[i] for i in sites))
        ax.scatter(x, y, s=50, facecolors="none", edgecolors="0.6")
        if not zone.endswith("_right"):
            name = zone.split("_")[0]
            ax.text(x[0], max(ys) + 7, name, color="0.4", fontsize=11)
    positions = dict(positions)
    for a, b in pairs:
        (xa, ya), (xb, yb) = positions[a], positions[b]
        middle = ((xa + xb) / 2, (ya + yb) / 2)
        ax.scatter(*middle, s=500, color="gold", alpha=0.45, zorder=1)
    for atoms, color in ((rotated, "tab:purple"), (measured, "tab:green")):
        for atom in atoms:
            x, y = positions[atom]
            ax.scatter(x, y, s=200, color=color, alpha=0.3, zorder=1)
    for atom, (x, y) in positions.items():
        color = "tab:orange" if atom in held else "tab:blue"
        ax.scatter(x, y, s=35, color=color, zorder=2)
    ax.set(xlim=(min(xs) - 6, max(xs) + 6), ylim=(min(ys) - 6, max(ys) + 14))
    ax.set_title(title, loc="left", fontsize=11)


fig, ax = plt.subplots(figsize=(9, 2.4))
draw(ax, model, title="The traps of the processor")
plt.show()
```

## Bell pairs from one pulse

Our program prepares a Bell pair on every gate site with a single Rydberg pulse. Half of the atoms start on the left traps of the gate sites and the other half in storage. A global Raman pulse rotates all of them to $|+\rangle$. The AOD then lifts the storage atoms, carries them along the empty lane between two rows of sites, and holds them above the right traps, next to their partners. Moving atoms take this detour because tweezers that pass directly over occupied traps can disturb the atoms in them; that is why each trip is made of several `Move` instructions. The atoms stay in the tweezers for the Rydberg pulse, which saves two slow transfers: the pulse only cares where the atoms are. It applies `CZ` on every site, and a local Raman pulse on the moved atoms turns each pair into the Bell state $(|00\rangle - |11\rangle)/\sqrt{2}$. Finally the moved atoms travel along the lane to the extra row of the readout zone, the other atoms follow to the rows below, and all of them are measured.

We write the program as a function of the size of the grid, because we will build much larger versions later. Its positions assume a model of the same size, made with `zoned_model(rows, cols)`. It can be drawn like any FatQat program. Operations without targets, such as `Move` and `Rydberg`, act on the whole array and appear as boxes across all atoms.

```python
def bell_pairs(rows, cols):
    n, s = rows * cols, span(cols)
    program = fq.Program(2 * n, 2 * n)
    q = program.quantum_registers[0]
    moving = q[n:]
    # the left traps of the gate sites, then storage
    positions = grid(2 * s, rows, cols) + grid(s, rows, cols)
    program.add(Load(tuple(positions)), q.all())
    program.add(Raman(ops.RY(pi / 2)))                # |0> -> |+> on every atom
    program.add(Pickup("AOD"), moving)                # the atoms in storage
    # along the lane to the right traps
    for by in [(0, PITCH / 2), (s + GAP, 0), (0, -PITCH / 2)]:
        program.add(Move("AOD", by=by))
    program.add(Rydberg())                            # CZ on every gate site
    program.add(LocalRaman(ops.RY(-pi / 2)), moving)  # (|00> - |11>)/sqrt(2)
    # along the lane to readout
    for by in [(0, PITCH / 2), (-2 * s - GAP, 0)]:
        program.add(Move("AOD", by=by))
    program.add(Dropoff("AOD"))
    program.add(Pickup("AOD"), q[:n])                 # the atoms that stayed
    program.add(Move("AOD", by=(-2 * s, 0)))
    program.add(Dropoff("AOD"))
    program.measure(q.all(), tuple(range(2 * n)))
    return program


program = bell_pairs(2, 2)
program.draw();
```

## Following the atoms

What happens when this program runs? Two different things. Loading, picking up, moving and dropping off atoms changes where the atoms are; it takes time, but it leaves their quantum state alone. The laser pulses change the quantum state, and which atoms a pulse affects depends on where the atoms are at that moment. So to understand a program, we first follow its atoms.

The class `AtomTracker` does this. It stores the position of each atom, the atoms each AOD holds, and the time and expected errors accumulated so far. Its method `apply` processes one instruction of a program: it checks the instruction against the model, updates the positions, and returns the gates the instruction performs as a list of `(operation, targets)` pairs.

The checks are the rules of the processor. An atom must be loaded before it is used, and only once. `Load` and `Dropoff` must put every atom into an empty trap, and `Move` and `Dropoff` need an AOD that holds atoms. An AOD holds atoms on a grid, with one tweezer at every crossing of the columns and rows of the atoms it lifts, so `Pickup` fails if another atom sits on one of those crossings. The Raman beams apply only the rotations `RX`, `RY` and `RZ`. Atoms can only be measured in the readout zone. The processor has no feedback during a program, so conditional instructions are refused, and so is any operation the processor does not have.

The `CZ` gates of a Rydberg pulse come from the gate sites: the two atoms of every site whose left and right traps are both occupied are entangled. `Pickup` and `Dropoff` return a `Transfer` marker on each atom; we explain it when we add noise.

```python
@dataclass(frozen=True)
class Transfer(ops.Operation):
    num_subsystems = 1


def label(atom):
    return f"{atom.register.name}[{atom.index}]"


class AtomTracker:
    def __init__(self, model):
        self.model = model
        points = [c[:2] for c in model.traps.coordinates]
        groups = model.traps.groups
        # trap position -> zone
        self.zones = {points[i]: zone.split("_")[0]
                      for zone, sites in groups.items() for i in sites}
        left, right = groups["entangling_left"], groups["entangling_right"]
        self.gate_sites = [(points[i], points[j]) for i, j in zip(left, right)]
        self.positions = {}  # atom -> (x, y)
        self.held = {}       # AOD -> atoms it holds
        self.time = 0.0
        self.errors = {}     # kind of error -> expected number

    def apply(self, step):
        if isinstance(step, ops.Measurement):
            return self.measure(step.targets)
        name = step.operation.name
        if step.condition is not None:
            raise RuleError(f"{name} must be unconditional")
        match step.operation:
            case Load(positions=positions):
                return self.load(step.targets, positions)
            case Pickup(aod=aod):
                return self.pickup(aod, step.targets)
            case Move(aod=aod, by=(dx, dy)):
                return self.move(aod, dx, dy)
            case Dropoff(aod=aod):
                return self.dropoff(aod)
            case Raman(rotation=rotation):
                return self.rotate(rotation, list(self.positions), "raman")
            case LocalRaman(rotation=rotation):
                return self.rotate(rotation, step.targets, "local_raman")
            case Rydberg():
                return self.rydberg()
        raise RuleError(f"{name} is not an operation of this processor")

    def spend(self, duration, kind=None, count=0):
        self.time += duration
        if kind is not None:
            expected = count * self.model.error_probabilities[kind]
            self.errors[kind] = self.errors.get(kind, 0.0) + expected

    def zone(self, point):
        nearest_trap = min(self.zones, key=lambda trap: dist(trap, point))
        return self.zones[nearest_trap]

    def loaded(self, name, atoms):
        for atom in atoms:
            if atom not in self.positions:
                raise RuleError(f"{name}: {label(atom)} has not been loaded")

    def holding(self, name, aod):
        if aod not in self.held:
            raise RuleError(f"{name}: AOD {aod!r} holds no atoms")
        return self.held[aod]

    def atom_at(self, point, ignore=()):
        for atom, position in self.positions.items():
            if position == point and atom not in ignore:
                return atom
        return None

    def load(self, atoms, positions):
        for atom, point in zip(atoms, positions, strict=True):
            if atom in self.positions:
                raise RuleError(f"Load: {label(atom)} is already loaded")
            if point not in self.zones:
                raise RuleError(f"Load: {point} is not a trap")
            if (other := self.atom_at(point)) is not None:
                raise RuleError(
                    f"Load: the trap at {point} already holds {label(other)}")
            self.positions[atom] = point
        return []  # a new atom starts in |0>, like every simulated qubit

    def pickup(self, aod, atoms):
        if aod not in self.model.aods:
            raise RuleError(f"Pickup: the processor has no AOD {aod!r}")
        if aod in self.held:
            count = len(self.held[aod])
            raise RuleError(f"Pickup: AOD {aod!r} already holds {count} atoms")
        self.loaded("Pickup", atoms)
        columns = {self.positions[a][0] for a in atoms}
        rows = {self.positions[a][1] for a in atoms}
        for point in sorted((x, y) for x in columns for y in rows):
            if (other := self.atom_at(point, ignore=atoms)) is not None:
                raise RuleError(
                    f"Pickup: AOD {aod!r} would have a tweezer at {point}, "
                    f"which also lifts {label(other)}")
        self.held[aod] = list(atoms)
        self.spend(self.model.durations["transfer"], "transfer", len(atoms))
        return [(Transfer(), (atom,)) for atom in atoms]

    def move(self, aod, dx, dy):
        for atom in self.holding("Move", aod):
            x, y = self.positions[atom]
            self.positions[atom] = (x + dx, y + dy)
        self.spend(sqrt(6 * max(abs(dx), abs(dy)) / self.model.acceleration))
        return []

    def dropoff(self, aod):
        atoms = self.holding("Dropoff", aod)
        del self.held[aod]
        for atom in atoms:
            point = self.positions[atom]
            other = self.atom_at(point, ignore=[atom])
            if point not in self.zones or other is not None:
                raise RuleError(
                    f"Dropoff: no empty trap below {label(atom)} at {point}")
        self.spend(self.model.durations["transfer"], "transfer", len(atoms))
        return [(Transfer(), (atom,)) for atom in atoms]

    def rotate(self, rotation, atoms, kind):
        if not isinstance(rotation, (ops.RX, ops.RY, ops.RZ)):
            raise RuleError(
                f"{rotation.name} is not a rotation the Raman beams can apply")
        self.loaded("LocalRaman", atoms)
        self.spend(self.model.durations[kind], kind, len(atoms))
        return [(rotation, (atom,)) for atom in atoms]

    def rydberg(self):
        occupied = {p: a for a, p in self.positions.items()}
        pairs = []
        for left, right in self.gate_sites:
            if left in occupied and right in occupied:
                pairs.append((occupied[left], occupied[right]))
        self.spend(self.model.durations["rydberg"], "cz", len(pairs))
        return [(ops.CZ, pair) for pair in pairs]

    def measure(self, atoms):
        self.loaded("Measure", atoms)
        for atom in atoms:
            zone = self.zone(self.positions[atom])
            if zone != "readout":
                raise RuleError(
                    f"Measure: {label(atom)} is in {zone}, not in readout")
        self.spend(self.model.durations["measure"], "measure", len(atoms))
        return []
```

## Scheduling a program

The function `schedule` follows the atoms of a program once from start to finish. It lets an `AtomTracker` process every instruction and records the processor after each one: the time, the positions of the atoms, the atoms in the AOD, the gates performed, the atoms a Raman pulse rotates or a measurement reads, and the expected errors so far. The result is a list with one step per instruction. In it, atoms are numbered across all quantum registers of the program.

Everything that follows reads this schedule: the simulator takes its gates, the budget its times and errors, and the animation its positions. FatQat's neutral-atom compiler works the same way: `fq.compiler.compile_to_na` produces a schedule that both the simulator and the animation read.

```python
def schedule(model, program):
    tracker = AtomTracker(model)
    # number the atoms across all quantum registers
    atoms = [r[i] for r in program.quantum_registers for i in range(r.size)]
    number = {atom: n for n, atom in enumerate(atoms)}
    steps = []
    for instruction in program.instructions:
        gates = tracker.apply(instruction)
        measure = isinstance(instruction, ops.Measurement)
        held = [a for atoms in tracker.held.values() for a in atoms]
        cz = [targets for operation, targets in gates if operation is ops.CZ]
        rotated = [targets[0] for operation, targets in gates
                   if isinstance(operation, (ops.RX, ops.RY, ops.RZ))]
        measured = instruction.targets if measure else ()
        steps.append({
            "instruction": instruction,
            "operation": "Measure" if measure else instruction.operation.name,
            "time": tracker.time,
            "positions": {number[a]: p for a, p in tracker.positions.items()},
            "held": {number[a] for a in held},
            "gates": gates,
            "pairs": [tuple(number[t] for t in pair) for pair in cz],
            "rotated": {number[a] for a in rotated},
            "measured": {number[a] for a in measured},
            "errors": dict(tracker.errors),
        })
    return steps


steps = schedule(model, program)
for step in steps:
    time, name, pairs = step["time"], step["operation"], step["pairs"]
    print(f"{time:7.1f} µs  {name:<11}{pairs or ''}")
```

## The quantum part is a circuit

The schedule shows that every quantum effect of the processor is an ordinary gate. A Raman pulse rotates each atom it reaches, and a Rydberg pulse applies `CZ` on each occupied gate site. Loading and moving atoms only change their positions; they leave only the `Transfer` markers, which do nothing to the state. The positions follow from the program alone: they do not depend on measurement results. So the gates of every step are known before the program runs, and the quantum part of a program is an ordinary circuit, the same in every shot. We call it the equivalent circuit of the program: it has the same effect on the qubits as the program, but leaves out the positions and the timing. The function `equivalent_circuit` collects it from the schedule.

```python
def equivalent_circuit(program, steps, transfers=True):
    circuit = fq.Program(program.quantum_registers, program.classical_registers)
    for step in steps:
        for operation, targets in step["gates"]:
            if transfers or not isinstance(operation, Transfer):
                circuit.add(operation, targets)
        instruction = step["instruction"]
        if isinstance(instruction, ops.Measurement):
            # the barrier lines the measurements up in the drawing
            circuit.add(ops.Barrier, instruction.targets)
            circuit.measure(instruction.targets, instruction.outputs)
    return circuit


equivalent_circuit(program, steps, transfers=False).draw();
```

The circuit contains what the pulses did: an `RY` on every atom, a `CZ` on each of the four gate sites, an `RY` back on the moved atoms, and the measurements. The drawing leaves out the `Transfer` markers. The moves are gone: they decide which gates happen, and they cost time and errors, but they are not part of the ideal quantum evolution.

This is why we turn the program into its equivalent circuit. FatQat's simulator already runs circuits of this kind, so we do not have to write any state-vector code. The parts that are special to the processor, the positions, the time and the rules, stay in the schedule.

## A simulator for the processor

Now we wrap all this in a backend for the processor. `ZonedAtomSimulator` inherits from FatQat's `Simulator`. Its `run` schedules the program, which checks the rules and works out the atom positions once for the whole program, and runs the equivalent circuit on the state-vector simulator it inherits. Shots, seeds, result options and noise models work as for `Simulator`. The constructor also tells the simulator the matrix of the `Transfer` marker: the identity, since it does nothing to the state.

```python
class ZonedAtomSimulator(fq.simulator.Simulator):
    def __init__(self, model, **options):
        gates = fq.implementation.default_matrix_implementation_map()
        gates.add(Transfer, np.eye(2))
        super().__init__(implementation_map=gates, **options)
        self.model = model

    def run(self, program, **options):
        steps = schedule(self.model, program)
        return super().run(equivalent_circuit(program, steps), **options)


simulator = ZonedAtomSimulator(model)
```

Atom $i$ and atom $i + 4$ form a pair, so in every outcome each atom should agree with its partner. In the outcome strings, classical bit 0 comes first.

```python
def pairs_agree(counts, n):
    agree = sum(k for bits, k in counts.items() if bits[:n] == bits[n:])
    return agree / sum(counts.values())


options = {"execution_config": {"seed": 7}, "result_config": {"counts": True}}
counts = simulator.run(program, shots=2000, **options).result().get_counts()
print(f"{len(counts)} different outcomes, for example {sorted(counts)[:3]}")
print(f"fraction of shots in which every pair agrees: {pairs_agree(counts, 4)}")
```

### Noise

FatQat attaches noise to operations: a rule in a `NoiseModel` names an operation, and the simulator applies the noise channel after every occurrence of it. In our equivalent circuit, Rydberg errors therefore attach to `CZ`, Raman errors to the rotations, and measurement errors to the readout.

Transfers are harder: handing an atom between a trap and the AOD can disturb it, but it is not a gate, so the equivalent circuit would have nothing to attach the noise to. This is what the `Transfer` marker is for. `AtomTracker` puts one on every atom at each pickup and dropoff, so transfer errors can attach to it like to any other gate.

The function `noise_model` builds these rules from the error probabilities of the model. A depolarizing channel with parameter $p = e\,d^2/(d^2 - 1)$ on $d$ levels has error probability exactly $e$, so the simulation uses the same numbers as the budget below, with two exceptions. Both Raman beams produce the same rotation gates, so all rotations get the error probability of the focused beam. And errors from waiting are left out: a FatQat simulator has no clock, so it cannot turn a duration into noise.

```python
def depolarizing(error, levels):
    # the channel on `levels` levels with error probability `error`
    return fq.noise.Depolarizing(p=error * levels**2 / (levels**2 - 1))


def noise_model(model):
    e = model.error_probabilities
    noise = fq.NoiseModel()
    noise.add(depolarizing(e["cz"], 4), operation=ops.CZ)
    for rotation in (ops.RX, ops.RY, ops.RZ):
        noise.add(depolarizing(e["local_raman"], 2), operation=rotation)
    noise.add(depolarizing(e["transfer"], 2), operation=Transfer)
    m = e["measure"]
    noise.add(fq.noise.ReadoutConfusion([[1 - m, m], [m, 1 - m]]))
    return noise


noisy = ZonedAtomSimulator(model, noise=noise_model(model))
counts = noisy.run(program, shots=4000, **options).result().get_counts()
agree = pairs_agree(counts, 4)
print(f"with noise, every pair agrees in a fraction {agree} of the shots")
```

Depolarizing noise is the simplest choice, but any other channel is added the same way. `fq.noise.AmplitudeDamping(p=...)` models relaxation from $|1\rangle$ to $|0\rangle$, `fq.noise.PhaseDamping(p=...)` models dephasing, and `fq.noise.PauliChannel` gives each Pauli error its own probability. A channel FatQat does not have can be defined as a subclass of `fq.noise.Channel` with its Kraus operators.

## Breaking the rules

When a program breaks one of the processor's rules, `AtomTracker` stops with a message that names the atom and the problem, and the simulator refuses to run the program. Each of the following programs contains one such mistake.

```python
def loaded():
    program = fq.Program(8, 8)
    q = program.quantum_registers[0]
    s = span(2)
    program.add(Load(tuple(grid(2 * s, 2, 2) + grid(s, 2, 2))), q.all())
    return program, q


def diagonal_pickup():
    program, q = loaded()
    # opposite corners of the grid: the other two corners would come too
    program.add(Pickup("AOD"), q[[0, 3]])
    return program


def measure_in_storage():
    program, q = loaded()
    # q[4] is still in the storage zone
    program.measure(q[[4]], (0,))
    return program


def hadamard():
    program, q = loaded()
    # the Raman beams apply RX, RY and RZ only
    program.add(LocalRaman(ops.H), q[[0]])
    return program


for build in (diagonal_pickup, measure_in_storage, hadamard):
    try:
        simulator.run(build())
    except RuleError as error:
        print(f"{build.__name__}: {error}")
```

## Time, errors and success probability

The simulator works well for our eight atoms, but it cannot go much further. A state vector of $n$ qubits holds $2^n$ amplitudes, so a laptop runs out of memory at around 30 to 40 qubits, and a processor with hundreds of atoms is far out of reach. The schedule does not have this problem: it only tracks positions, times and error counts, so its cost grows with the length of the program, not exponentially with the number of atoms. We therefore use it to estimate how well a program works without simulating it.

The schedule tells us how long a program takes and how well it is likely to work. The last step holds the total time and the expected number of errors of every kind. To these we add the errors from waiting: every atom loses coherence for the whole duration of the program.

From the expected errors we estimate the success probability of the program: the probability that no error happens at all. If the errors are independent and each is rare, it is $P \approx e^{-N}$, where $N$ is the total expected number of errors. It is a lower bound on the fidelity of the final state, because a state with an error can still overlap the intended one.

We package this as a second backend, `ZonedAtomBudget`. Like any FatQat backend it has a `run` method that returns a job. It does not inherit from `Simulator`, because it simulates nothing.

```python
class ZonedAtomBudget:
    def __init__(self, model):
        self.model = model

    def run(self, program):
        steps = schedule(self.model, program)
        empty = {"time": 0.0, "positions": {}, "errors": {}}
        last = steps[-1] if steps else empty
        time = last["time"]
        idle = len(last["positions"]) * time / self.model.t2
        errors = last["errors"] | {"idle": idle}
        success = exp(-sum(errors.values()))
        data = {"time": time, "errors": errors, "success_probability": success}
        return fq.Job("DONE", fq.Result(data=data))


result = ZonedAtomBudget(model).run(program).result()
print(f"total time {result.get_data('time'):.0f} µs")
for kind, expected in result.get_data("errors").items():
    print(f"  expected {kind} errors: {expected:.4f}")
print(f"success probability {result.get_data('success_probability'):.3f}")
```

The success probability is lower than the fraction of noisy shots in which every pair agrees. It counts every error, including the idle errors that the simulation leaves out, while many errors, such as a phase flip just before a measurement, leave the pairs in agreement.

## Animating the program

The schedule also makes it easy to animate any program for this processor. The function `animate` takes a schedule and draws each scene with `draw`. During a `Move` the atoms slide from their old to their new positions; every other instruction is shown for a moment, and the atoms each pulse or measurement acts on light up.

```python
def animate(model, steps, slide=10, pause=4):
    def between(p, q, u):  # the point a fraction u of the way from p to q
        return tuple(a + u * (b - a) for a, b in zip(p, q))

    keys = ("positions", "held", "pairs", "rotated", "measured")
    scenes = []
    for before, after in pairwise(steps):
        scene = {key: after[key] for key in keys}
        scene["title"] = after["operation"]
        if after["operation"] == "Move":
            start, end = before["positions"], after["positions"]
            for k in range(1, slide + 1):
                u = k / slide
                positions = {a: between(start[a], end[a], u) for a in start}
                scenes.append(scene | {"positions": positions})
        else:
            scenes += [scene] * pause
    fig, ax = plt.subplots(figsize=(9, 2.4))

    def show(scene):
        draw(ax, model, **scene)

    animation = FuncAnimation(fig, show, frames=scenes, interval=150)
    plt.close(fig)
    return animation


plt.rcParams["animation.html"] = "jshtml"  # play animations in Jupyter
animation = animate(model, steps)
animation
```

## Larger processors

Because the budget needs no quantum state, we can now look at processors far too large to simulate. We repeat the Bell-pair program on grids of up to 20 × 20 sites, which is 800 atoms. The moves get longer as the zones move apart, but a single Rydberg pulse still entangles all pairs, so the time grows slowly. The success probability falls quickly, because every atom adds its own errors.

```python
sizes = [2, 4, 8, 12, 16, 20]
atoms, times, successes = [], [], []
for size in sizes:
    budget = ZonedAtomBudget(zoned_model(size, size))
    result = budget.run(bell_pairs(size, size)).result()
    atoms.append(2 * size * size)
    times.append(result.get_data("time"))
    successes.append(result.get_data("success_probability"))

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4))
left.plot(atoms, times, "o-")
left.set(xlabel="atoms", ylabel="time (µs)")
right.semilogy(atoms, successes, "o-", color="tab:red")
right.set(xlabel="atoms", ylabel="success probability")
fig.tight_layout()
plt.show()
```
