---
title: "Registers"
---

# Registers

A register groups the slots a [`Program`][fatqat.Program] can address.
Quantum slots are where operations act. Classical slots store measurement
results and values that conditions can read. Use the same register object
you passed to the program when selecting a slot: names are labels, and two
registers with the same name are still distinct.

## Register types

| Type | When to use it |
| --- | --- |
| [`QuantumRegister`][fatqat.QuantumRegister] | Use a fixed number of qubits, or specify a larger `dim` for qudits. |
| [`ClassicalRegister`][fatqat.ClassicalRegister] | Store measurement results in bits or in digits with a larger `dim`. |
| [`GridRegister`][fatqat.GridRegister] | Organize quantum slots in rows and columns so you can select parts of a grid. |
| [`ModeRegister`][fatqat.ModeRegister] | Represent optical modes in an [`LOSimulator`](simulators/linear-optics.md) program. |
| [`CountRegister`][fatqat.CountRegister] | Store photon counts measured from a `ModeRegister`. |

[`Register`][fatqat.Register] is the shared base class. Pass a concrete
quantum or classical register to `Program`.

## Register selections

Index a register, for example `q[0]`, to get a
[`RegisterRef`][fatqat.RegisterRef] for one slot. Index a register with
several indices, or use [`all()`][fatqat.QuantumRegister.all] or a grid
selection helper, to get a [`RegisterView`](#fatqat.RegisterView) for a group
of slots. See [`Program.add()`][fatqat.Program.add] for which operations
accept views and how views combine. A view of a classical register is
accepted only by [`Program.measure()`][fatqat.Program.measure].

For a `QuantumRegister(6)` named `q`:

| Expression | Selected indices, in order |
| --- | --- |
| `q[2:6:2]` | `(2, 4)` |
| `q[[4, 0, 2]]` | `(4, 0, 2)` |
| `q[[True, False, True, False, False, False]]` | `(0, 2)` |

A view keeps the order of its indices, so `q[[0, 2]]` and `q[[2, 0]]` are
different views.
[`QuantumRegister`][fatqat.QuantumRegister] lists every accepted form.

A grid organizes logical slots. It does not place qubits on a device. Flat
indices run across each row, then continue on the next, and indexing a grid
with several indices uses these flat indices. For a `GridRegister(2, 3)`, the
helpers select these slots:

| Expression | Selected indices, in order |
| --- | --- |
| `grid.all()` | `(0, 1, 2, 3, 4, 5)` |
| `grid.row(1)` | `(3, 4, 5)` |
| `grid.column(1)` | `(1, 4)` |
| `grid.block((0, 2), (1, 3))` | `(1, 2, 4, 5)` |

## API reference { #reference }

### Register classes

::: fatqat.QuantumRegister
    options:
      heading_level: 4
      inherited_members: true
      show_bases: true
      merge_init_into_class: true
      filters:
        - "!^_"
        - "^(?:__getitem__)$"

::: fatqat.ClassicalRegister
    options:
      heading_level: 4
      inherited_members: true
      show_bases: true
      merge_init_into_class: true
      filters:
        - "!^_"

::: fatqat.GridRegister
    options:
      heading_level: 4
      inherited_members: true
      show_bases: true
      merge_init_into_class: true
      filters:
        - "!^_"

::: fatqat.ModeRegister
    options:
      heading_level: 4
      inherited_members: true
      show_bases: true
      merge_init_into_class: false
      filters:
        - "!^_"

::: fatqat.CountRegister
    options:
      heading_level: 4
      inherited_members: true
      show_bases: true
      merge_init_into_class: false
      filters:
        - "!^_"

::: fatqat.Register
    options:
      heading_level: 4
      inherited_members: true
      show_bases: true
      merge_init_into_class: true
      filters:
        - "!^_"
        - "^(?:__getitem__)$"

### References and views

::: fatqat.RegisterRef
    options:
      heading_level: 4
      inherited_members: true
      show_bases: true
      merge_init_into_class: false
      filters:
        - "!^_"

<a id="fatqat.registers.RegisterView"></a>
#### class `fatqat.RegisterView` { #fatqat.RegisterView }

Immutable, hashable selection returned by indexing a register with several
indices and by the quantum-register selection helpers. Its
[`register`](#fatqat.RegisterView.register) attribute identifies the selected
register. `len(view)` is the number of selected slots, and iterating
over a view gives their [`RegisterRef`][fatqat.RegisterRef] values in order.
Obtain views by indexing or from register helpers; direct construction is
unsupported.

<a id="fatqat.registers.RegisterView.register"></a>
##### attribute `register` { #fatqat.RegisterView.register }

**Type:** `fatqat.Register`

Register containing the selected members.

### Resource layouts

Use [`ResourceLayout`][fatqat.ResourceLayout] to map individual quantum slots
to device labels when the backend's default placement is not suitable.

::: fatqat.ResourceLayout
    options:
      heading_level: 4
      inherited_members: true
      show_bases: true
      merge_init_into_class: true
      filters:
        - "!^_"

#### type `fatqat.DeviceOperand` { #fatqat.DeviceOperand }

Backend-defined opaque, hashable label for one device resource.
