# Write quantum computations with Program

[`Program`][fatqat.Program] is the object used to describe a quantum computation
in FatQat. If you are used to a `Circuit` class, this is FatQat's broader
equivalent: it can contain circuit gates, measurements, classical conditions,
symbolic parameters, qubits and qudits, and direct physical controls.

## Declare the program's resources

For a small program, pass the number of quantum and classical slots directly:

```python
import fatqat as fq

program = fq.Program(2, 2)  # two qubits and two classical bits
```

As a Program grows, explicit registers give its resources useful names and let
it contain more than one quantum or classical register:

```pycon
>>> import fatqat as fq
>>> import fatqat.operations as ops
>>> data = fq.QuantumRegister(2, name="data")
>>> readout = fq.ClassicalRegister(2, name="readout")
>>> program = fq.Program([data], [readout])
```

Indexing a register identifies one of its slots. Explicit references such as
`data[0]` remain unambiguous as the Program grows. Use a bare integer only
when the Program has a single register of that kind.

!!! tip "Need rows and columns?"

    A [`GridRegister`][fatqat.GridRegister] adds row and column views:

    ```pycon
    >>> grid = fq.GridRegister(2, 3, name="grid")
    >>> grid_program = fq.Program([grid])
    >>> grid_program.add(ops.RX(0.2), grid.row(1))
    ```

    The row view groups several targets for one operation. It describes
    structure inside the Program, not placement on a physical device. Choose
    physical placement when executing the Program.

## Compose operations in order

Add operations in the order they should occur:

```pycon
>>> program.add(ops.H, data[0])
>>> program.add(ops.RY(0.3), data[1])
>>> program.add(ops.CX, (data[0], data[1]))
```

Fixed gates such as `H` and `CX` can be added directly. Create a
parameterized gate such as `RY` by passing its angle. For an operation with
several targets, pass one tuple in operand order. For `CX`, the control comes
first and the target second.

These few operations illustrate the calling pattern. The
[operations API reference](../api/operations.md) lists the complete
operation set and exact definitions.

## Apply one operation to several slots

Index a quantum register with a slice or a list to select several slots. A
gate added on such a selection acts on each selected slot. For a gate with
several targets, pass one selection per operand; the gate acts on the slots
at each position:

```pycon
>>> atoms = fq.QuantumRegister(4, name="atoms")
>>> bits = fq.ClassicalRegister(2, name="bits")
>>> array_program = fq.Program([atoms], [bits])
>>> array_program.add(ops.RY(0.4), atoms[1:3])
>>> array_program.add(ops.CZ, (atoms[[0, 2]], atoms[[1, 3]]))
>>> array_program.measure(atoms[[0, 2]], bits[0:2])
```

The `CZ` acts on slots 0 and 1 and on slots 2 and 3. Selections used
together must have the same length and share no slot. The measurement
writes slots 0 and 2 to classical slots 0 and 1. See
[register selections](../api/registers.md#register-selections) for the
accepted forms.

To give each selected slot its own value, wrap the gate type and the values
in [`fq.broadcast`][fatqat.broadcast]. Here `RX` turns slot 0 by 0.1 and
slot 3 by 0.2:

```pycon
>>> array_program.add(fq.broadcast(ops.RX, [0.1, 0.2]), atoms[[0, 3]])
```

## Use mid-circuit measurement and feedforward

A measurement is an ordered Program instruction, just like a gate. It can end
a circuit or store a value that controls a later operation:

```pycon
>>> dynamic = fq.Program(2, 2)
>>> dynamic.add(ops.H, 0)
>>> dynamic.measure(0, 0)
>>> dynamic.add(ops.X, 1, condition=(0, 1))
>>> dynamic.add(ops.Reset, 0)
>>> dynamic.measure(1, 1)
```

On each shot, the first measurement writes the result from qubit 0 to
classical bit 0. When that value is `1`, `X` flips qubit 1. Reset then returns
qubit 0 to `|0>` without changing the stored value. The final measurement
writes qubit 1 to classical bit 1, so the two classical bits agree:

```pycon
>>> counts = (
...     fq.simulator.Simulator()
...     .run(dynamic, shots=100, execution_config={"seed": 7})
...     .result()
...     .get_counts()
... )
>>> sorted(counts)
['00', '11']
>>> sum(counts.values())
100
```

Not every backend supports this mid-program behavior. If measurement, reset,
or classical feedforward is unavailable, the backend rejects the Program
rather than silently changing it.

Mid-circuit measurement can make execution dynamic because later operations
may depend on a sampled outcome. Estimating the resulting distribution
therefore requires repeated shots of the same Program.

## Reuse a parameterized Program

A [`Parameter`][fatqat.Parameter] acts as a placeholder for a numeric
operation argument. Calling `assign_parameters` returns a new Program, so the
original template remains available for other values:

```pycon
>>> import numpy as np
>>> theta = fq.Parameter("theta")
>>> template = fq.Program(1)
>>> template.add(ops.RY(theta), 0)
>>> quarter_turn = template.assign_parameters({theta: np.pi / 2})
>>> half_turn = template.assign_parameters({theta: np.pi})
>>> template_backend = fq.simulator.Simulator("SV")
>>> quarter_state = template_backend.run(quarter_turn).result().get_statevector()
>>> half_state = template_backend.run(half_turn).result().get_statevector()
>>> round(float(abs(quarter_state[1]) ** 2), 3)
0.5
>>> round(float(abs(half_state[1]) ** 2), 3)
1.0
```

The binding map uses the parameter object, as in `{theta: value}`, rather
than its display name. Reuse one object in several gates when they should share
a value. Use [`ParameterVector`][fatqat.ParameterVector] for an explicitly
ordered group. The [simulation chapter](simulation.md) shows how
[`run_sweep`][fatqat.simulator.Simulator.run_sweep] evaluates a batch of
parameter values from the same template without rebuilding the Program.

## Mix qubits and qutrits

A register's `dim` gives the number of states available to each slot. With
the default `dim=2`, a quantum slot is a qubit and a classical slot is a bit.
Setting `dim=3` creates a qutrit or a classical trit. Registers with different
dimensions can coexist in one Program:

```pycon
>>> qubit = fq.QuantumRegister(1, name="qubit")
>>> qutrit = fq.QuantumRegister(1, name="qutrit", dim=3)
>>> bit = fq.ClassicalRegister(1, name="bit")
>>> trit = fq.ClassicalRegister(1, name="trit", dim=3)
>>> hybrid = fq.Program([qubit, qutrit], [bit, trit])
>>> hybrid.add(ops.X, qubit[0])
>>> hybrid.add(ops.Shift(2), qutrit[0])
>>> hybrid.measure(
...     (qubit[0], qutrit[0]),
...     (bit[0], trit[0]),
... )
```

`X` prepares the qubit in `|1>`, while the dimension-generic `Shift(2)` maps
the qutrit from `|0>` to `|2>`. Measurement pairs each quantum slot with a
classical slot of the same dimension:

```pycon
>>> hybrid_result = (
...     fq.simulator.Simulator("SV")
...     .run(hybrid, shots=20, execution_config={"seed": 7})
...     .result()
... )
>>> hybrid_result.get_counts_as_tuples()
{(1, 2): 20}
>>> hybrid_result.get_counts()
{'12': 20}
```

Tuple keys list the flattened classical slots in declaration order, making
the qubit value `1` and qutrit value `2` explicit. String keys use the same
left-to-right order. Each operation determines which local dimensions it
accepts, so consult the [qudit operation reference](../api/operations/qudit-gates.md)
when you move beyond `Shift`.

## Draw a Program

Drawing lets you check the instruction order and classical conditions before
execution. Under the hood, FatQat adapts the Program to QuTiP-QIP's
circuit-drawing tools. The examples below use this Program:

```python
import fatqat as fq
import fatqat.operations as ops

program = fq.Program(2, 2)
program.add(ops.H, 0)
program.measure(0, 0)
program.add(ops.X, 1, condition=(0, 1))
program.add(ops.Reset, 0)
program.measure(1, 1)
```

### Text renderer

Pass `"text"` to return a terminal-friendly string, then print it:

```python
diagram = program.draw("text")
print(diagram)
```

```text
--8<-- "docs/mkdocs/en/assets/generated/guide/program-drawing.txt"
```

??? example "Reproduce this output"

    ```python
    import fatqat as fq
    import fatqat.operations as ops

    program = fq.Program(2, 2)
    program.add(ops.H, 0)
    program.measure(0, 0)
    program.add(ops.X, 1, condition=(0, 1))
    program.add(ops.Reset, 0)
    program.measure(1, 1)

    print(program.draw("text"), end="")
    ```

The condition appears directly on `X`, and the vertical connector shows that
classical bit 0 controls whether the gate is applied.

### Matplotlib renderer

With no renderer argument, `draw()` returns a Matplotlib figure:

```python
import matplotlib.pyplot as plt

figure = program.draw()
plt.show()
```

![Circuit drawing of a two-qubit Program with measurement, classical feedforward, reset, and final measurement.](../assets/generated/guide/program-drawing.png)

??? example "Reproduce this figure"

    ```python
    import fatqat as fq
    import fatqat.operations as ops
    import matplotlib.pyplot as plt

    program = fq.Program(2, 2)
    program.add(ops.H, 0)
    program.measure(0, 0)
    program.add(ops.X, 1, condition=(0, 1))
    program.add(ops.Reset, 0)
    program.measure(1, 1)

    figure = program.draw()
    plt.show()
    ```

!!! important

    The circuit drawing uses one wire per quantum or classical slot and does not
    display a register's local dimension. Qubit and qutrit wires therefore look
    the same. Qudit and custom operations appear as labeled boxes. A
    [`PulseOperation`][fatqat.operations.PulseOperation] cannot be represented by this
    circuit renderer.

A Program can also contain direct physical controls. Add them as
`PulseOperation` instructions without quantum targets; their control channels
identify the physical resources. The
[Hamiltonian-emulation chapter](hamiltonian-emulation.md) visualizes these
controls as waveforms and timelines instead.

## Save and reload a Program

[`to_json`][fatqat.Program.to_json] writes a Program as JSON text, and
[`Program.from_json`][fatqat.Program.from_json] reads it back. Unlike OpenQASM
export, nothing is lost: qudit registers, custom operations, conditions, and
unbound parameters all come back. Pass your parameter objects when loading so
you can bind the restored Program with them:

```pycon
>>> text = template.to_json()
>>> restored = fq.Program.from_json(text, parameters=[theta])
>>> restored.assign_parameters({theta: np.pi}).instructions[0].operation
RY(theta=3.141592653589793)
```

To keep a Program in a file, write the text with
`Path("program.json").write_text(text)` and read it back with `read_text()`. A
custom operation is saved by its module and class name, so the package that
defines it must be installed where you load the file. See
[Program files](../api/program-files.md) for details.

## Understand validation

`Program` validates structure as you build it: references must belong to the
Program, each operation must receive the expected number of targets, and
measured quantum and classical dimensions must agree. The selected backend
then checks whether it supports those operations, dimensions, controls, and
classical behavior.

See the [Program API](../api/program.md) for accepted input forms and validation
rules.
