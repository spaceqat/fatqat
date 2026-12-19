"""Tests for saving and loading programs with Program.to_json and from_json."""

from __future__ import annotations

import importlib
import json
import math
import sys
import textwrap
from dataclasses import dataclass

import numpy as np
import pytest

import fatqat as fq
import fatqat.operations as ops
from fatqat.emulator import PulseControl, SampledWaveform
from fatqat.operations import Measurement


def _describe(program):
    """Return a comparable description of a program through its public API."""
    registers = program.quantum_registers + program.classical_registers

    def ref(target):
        if isinstance(target, fq.RegisterView):
            return (registers.index(target.register), target.selector)
        position = next(i for i, reg in enumerate(registers) if reg is target.register)
        return (position, target.index)

    def instruction(item):
        if isinstance(item, Measurement):
            return (
                "measure",
                [ref(t) for t in item.targets],
                [ref(o) for o in item.outputs],
            )
        condition = item.condition and [(ref(c), value) for c, value in item.condition]
        return (item.operation, [ref(t) for t in item.targets], condition)

    return (
        type(program),
        [(type(r), r.size, r.name, r.dim, r.metadata) for r in registers],
        [instruction(item) for item in program.instructions],
        program.metadata,
    )


def _round_trip(program, **kwargs):
    return type(program).from_json(program.to_json(), **kwargs)


def test_round_trip_preserves_registers_operations_and_metadata():
    grid = fq.GridRegister(2, 3, name="grid", metadata={"zone": "a"})
    qutrit = fq.QuantumRegister(1, name="qutrit", dim=3)
    modes = fq.ModeRegister(2, name="modes")
    bits = fq.ClassicalRegister(2, name="bits")
    trit = fq.ClassicalRegister(1, dim=3)
    counts = fq.CountRegister(2)
    program = fq.Program(
        [grid, qutrit, modes],
        [bits, trit, counts],
        metadata={"label": "demo", "values": (math.inf, 1 - 2j), "nested": {"a": 1}},
    )
    program.add(ops.H, grid.all())
    program.add(ops.CX, (grid.row(0), grid.row(1)))
    program.add(ops.X, (grid.block((0, 1), (1, 3)),))
    program.add(ops.CZ, (grid[[5, 3, 4]], grid.row(0)))
    program.add(ops.Barrier, (grid[0], grid[1]))
    program.add(ops.SubspaceRX(0.3, (0, 2)), qutrit[0])
    program.add(ops.BeamSplitter(0.4, 0.1), (modes[0], modes[1]))
    program.measure((grid[0], grid[1]), (bits[0], bits[1]))
    program.add(ops.Z, grid[2], condition=((bits[0], 1), (bits[1], 0)))
    program.measure(qutrit[0], trit[0])
    program.measure((modes[0], modes[1]), (counts[0], counts[1]))

    assert _describe(_round_trip(program)) == _describe(program)


def test_logical_program_keeps_its_type():
    program = fq.LogicalProgram(2, 2)
    program.add(ops.H, 0)
    program.add(ops.CX, (0, 1))
    program.measure_all()

    assert type(fq.Program.from_json(program.to_json())) is fq.LogicalProgram
    assert _describe(_round_trip(program)) == _describe(program)
    with pytest.raises(ValueError, match="holds a Program"):
        fq.LogicalProgram.from_json(fq.Program(1).to_json())


def test_pulse_operation_round_trips():
    model = fq.emulator.TransmonModel.from_document(
        fq.emulator.load_model_document("transmon.reference")
    )
    waveform = SampledWaveform((0.0, 10.0, 20.0), (0.0, 0.02 + 0.01j, 0.0))
    control = PulseControl(model.control.drive("q0"), waveform, start_offset=1.0)
    program = fq.Program(1)
    program.add(ops.PulseOperation(duration=25.0, controls=(control,)))

    assert _describe(_round_trip(program)) == _describe(program)


def test_saved_text_records_its_schema_and_writer():
    data = json.loads(fq.Program(1).to_json())

    assert data["format"] == "fatqat-program"
    assert data["writer"] == {"name": "fatqat", "version": fq.__version__}


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("format", "something-else", "not a FatQat program"),
        ("schema_version", "999.0", "cannot be read by this release"),
    ],
)
def test_other_formats_and_schema_versions_are_rejected(key, value, message):
    data = json.loads(fq.Program(1).to_json())
    data[key] = value

    with pytest.raises(ValueError, match=message):
        fq.Program.from_json(json.dumps(data))


def test_shared_parameters_stay_shared_and_keep_their_names():
    theta = fq.Parameter("theta")
    program = fq.Program(2)
    program.add(ops.RX(theta), 0)
    program.add(ops.RY(theta), 1)

    first, second = (i.operation.theta for i in _round_trip(program).instructions)

    assert first is second
    assert first is not theta
    assert first.name == "theta"


def test_supplied_parameters_bind_the_loaded_program():
    theta = fq.Parameter("theta")
    angles = fq.ParameterVector("angles", 2)
    program = fq.Program(2)
    program.add(ops.RX(theta), 0)
    program.add(ops.RY(angles[0]), 0)
    program.add(ops.RZ(angles[1]), 1)

    loaded = _round_trip(program, parameters=[theta, angles])
    bound = loaded.assign_parameters({theta: 0.1, angles: [0.2, 0.3]})

    assert [i.operation for i in bound.instructions] == [
        ops.RX(0.1),
        ops.RY(0.2),
        ops.RZ(0.3),
    ]


@dataclass(frozen=True)
class _ValueOperation(ops.CustomOperation):
    name = "TestValue"
    value: object
    label: str


def test_broadcast_round_trips_with_values_per_element():
    angles = fq.ParameterVector("angles", 2)
    atoms = fq.QuantumRegister(4, name="atoms")
    program = fq.Program([atoms])
    program.add(fq.broadcast(ops.RY, [0.1, angles[0], 0.3]), atoms[0:3])
    program.add(fq.broadcast(ops.CPhase, angles), (atoms[[0, 1]], atoms[[3, 2]]))
    program.add(fq.broadcast(ops.U, np.array([0.1, 0.2]), angles[1], 0.0), atoms[1:3])
    positions = [(0.0, 167.5), (14.0, 167.5)]
    program.add(fq.broadcast(_ValueOperation, positions, label="E1"), atoms[[0, 2]])
    program.add(fq.broadcast(_ValueOperation, (0.0, 1.0), ["E1", "E2"]), atoms[[1, 3]])

    loaded = _round_trip(program, parameters=[angles])

    def elements(program):
        return [
            (element.operation, [target.index for target in element.targets])
            for step in program._instructions
            for element in step.elements()
        ]

    assert elements(loaded) == elements(program)
    assert [len(item.operation) for item in loaded.instructions] == [3, 2, 2, 2, 2]
    assert loaded.instructions[2].operation.element(1) == ops.U(0.2, angles[1], 0.0)


def test_supplied_parameter_must_match_one_stored_parameter():
    program = fq.Program(2)
    program.add(ops.RX(fq.Parameter("theta")), 0)
    program.add(ops.RX(fq.Parameter("theta")), 1)

    with pytest.raises(ValueError, match="more than one stored parameter"):
        _round_trip(program, parameters=[fq.Parameter("theta")])


@dataclass(frozen=True)
class _MatrixOperation(ops.CustomOperation):
    name = "TestMatrix"
    num_subsystems = 1
    matrix: np.ndarray

    def __eq__(self, other):
        return type(other) is type(self) and np.array_equal(self.matrix, other.matrix)

    def __hash__(self):
        return 0


@dataclass(frozen=True, init=False)
class _PositionalOperation(ops.CustomOperation):
    name = "TestPositional"
    num_subsystems = None
    positions: tuple

    def __init__(self, *positions):
        object.__setattr__(self, "positions", tuple(positions))


def test_custom_operations_round_trip_without_setup():
    matrix = np.array([[0, 1j], [-1j, 0]], dtype=np.complex64)
    program = fq.Program(2)
    program.add(_MatrixOperation(matrix), 0)
    program.add(_PositionalOperation((0.0, 1.5), (4.0, 1.5)), (0, 1))

    loaded = _round_trip(program)

    assert _describe(loaded) == _describe(program)
    assert loaded.instructions[0].operation.matrix.dtype == np.complex64


_ATOMS_V1 = """
    from dataclasses import dataclass
    import fatqat.operations as ops

    @dataclass(frozen=True)
    class Load(ops.CustomOperation):
        name = "Load"
        num_subsystems = 1
        x: float
"""


@pytest.mark.parametrize(
    ("new_source", "outcome"),
    [
        (
            _ATOMS_V1 + "        speed: float = 1.0\n",
            "x=2.0, speed=1.0",
        ),
        (
            _ATOMS_V1.replace("x: float", "y: float"),
            "has no field",
        ),
        (
            _ATOMS_V1 + "        speed: float\n",
            "no value for field 'speed'",
        ),
        (
            _ATOMS_V1
            + "        def __post_init__(self):\n"
            + "            if self.x > 1:\n"
            + "                raise ValueError('x is too large')\n",
            "x is too large",
        ),
        (None, "cannot import module"),
    ],
    ids=["field-added", "field-renamed", "required-field-added", "stricter", "moved"],
)
def test_loading_after_a_custom_class_changes(
    tmp_path, monkeypatch, new_source, outcome
):
    # Each package version lives in its own folder, as after an upgrade, so
    # the second import cannot reuse bytecode cached for the first.
    module_name = "fatqat_test_changing_atoms"
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    (old / f"{module_name}.py").write_text(textwrap.dedent(_ATOMS_V1))
    if new_source is not None:
        (new / f"{module_name}.py").write_text(textwrap.dedent(new_source))
    monkeypatch.syspath_prepend(str(old))
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    program = fq.Program(1)
    program.add(importlib.import_module(module_name).Load(2.0), 0)
    text = program.to_json()

    sys.path.remove(str(old))
    monkeypatch.syspath_prepend(str(new))
    del sys.modules[module_name]

    if outcome.startswith("x="):
        assert outcome in repr(fq.Program.from_json(text).instructions[0].operation)
    else:
        with pytest.raises(ValueError, match=outcome):
            fq.Program.from_json(text)


def test_type_that_is_not_a_dataclass_is_not_loaded():
    program = fq.Program(1)
    program.add(ops.H, 0)
    data = json.loads(program.to_json())
    data["instructions"][0]["operation"] = {"$": "subprocess:Popen", "args": "x"}

    with pytest.raises(ValueError, match="not a dataclass"):
        fq.Program.from_json(json.dumps(data))


def test_loading_checks_operation_values():
    program = fq.Program(1)
    program.add(ops.RX(0.2), 0)
    data = json.loads(program.to_json())
    data["instructions"][0]["operation"]["theta"] = "large"

    with pytest.raises(ValueError, match="theta"):
        fq.Program.from_json(json.dumps(data))


def test_values_that_cannot_be_loaded_again_are_rejected_when_saving():
    @dataclass(frozen=True)
    class Local(ops.CustomOperation):
        name = "Local"

    with_local_class = fq.Program(1)
    with_local_class.add(Local(), 0)
    with_object = fq.Program(1, metadata={"handle": object()})

    with pytest.raises(TypeError, match=r"instructions\[0\]\.operation.*module level"):
        with_local_class.to_json()
    with pytest.raises(TypeError, match=r"metadata\['handle'\].*dataclass"):
        with_object.to_json()


def test_program_subclasses_cannot_be_saved():
    class Derived(fq.Program):
        pass

    with pytest.raises(TypeError, match="Derived"):
        Derived(1).to_json()
