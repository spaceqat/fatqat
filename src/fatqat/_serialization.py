"""Native program format behind `Program.to_json` and `Program.from_json`.

A document is a JSON object. Its ``format`` and ``schema_version`` keys are
read before anything else and keep their meaning in every schema version, so
a loader can always recognize a document and decide whether it can read it.

Inside a document, a JSON object with a ``"$"`` key is a typed value; any
other object is a dictionary with string keys. ``"$"`` holds either a value
tag (``float``, ``complex``, ``ndarray``, ``parameter``, ``broadcast``) or a
type: a short name for a built-in operation or pulse value, or
``module:Class`` for any other dataclass. The remaining keys of a typed
object are its fields.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import MISSING, fields, is_dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from . import operations as ops
from ._broadcast import Broadcast, _per_element
from ._pulse_values import PulseControl
from ._waveforms import SampledWaveform
from .operations import Measurement, Operation
from .parameters import Parameter, ParameterVector
from .registers import (
    AllSelector,
    BlockSelector,
    ClassicalRegister,
    ColumnSelector,
    CountRegister,
    GridRegister,
    IndexSelector,
    ModeRegister,
    QuantumRegister,
    Register,
    RegisterRef,
    RegisterView,
    RowSelector,
)

if TYPE_CHECKING:
    from .program import Program

__all__: list[str] = []

FORMAT_NAME = "fatqat-program"
SCHEMA_VERSION = "0.1"
"""Version of the native program schema written by this release."""

_TAG = "$"


def _builtin_types() -> dict[str, type]:
    """Map the short document name of each built-in type to its class."""
    types: dict[str, type] = {}
    for public_name in ops.__all__:
        value = getattr(ops, public_name)
        if isinstance(value, Operation):
            cls = type(value)
        elif (
            isinstance(value, type)
            and issubclass(value, Operation)
            and value not in (Operation, ops.CustomOperation)
        ):
            cls = value
        else:
            continue
        types[cls.name] = cls
    types["SampledWaveform"] = SampledWaveform
    types["PulseControl"] = PulseControl
    return types


_BUILTIN_BY_NAME: dict[str, type] = _builtin_types()
_BUILTIN_NAMES: dict[type, str] = {cls: name for name, cls in _BUILTIN_BY_NAME.items()}

# Program classes by stored name. `program.py` and `logical_program.py` add
# their classes when imported, so this module never imports them.
_PROGRAM_TYPES: dict[str, type[Program]] = {}


def _add_builtin_type(name: str, cls: type) -> None:
    """Store ``cls`` by short ``name``; called by modules this one cannot import."""
    _BUILTIN_BY_NAME[name] = cls
    _BUILTIN_NAMES[cls] = name


def _add_program_type(cls: type[Program]) -> None:
    _PROGRAM_TYPES[cls.__name__] = cls


def _writer_version() -> str:
    try:
        return importlib.metadata.version("fatqat")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


class _Writer:
    """Encode values, collecting parameters and register positions."""

    def __init__(self, program: Program) -> None:
        self.parameters: dict[Parameter, int] = {}
        self.quantum = {id(reg): i for i, reg in enumerate(program.quantum_registers)}
        self.classical = {
            id(reg): i for i, reg in enumerate(program.classical_registers)
        }

    def value(self, value: Any, path: str) -> Any:
        if value is None or isinstance(value, (bool, str)):
            return value
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            return _encode_float(float(value))
        if isinstance(value, (complex, np.complexfloating)):
            number = complex(value)
            parts = [_encode_float(number.real), _encode_float(number.imag)]
            return {_TAG: "complex", "value": parts}
        if isinstance(value, (tuple, list)):
            return [self.value(item, f"{path}[{i}]") for i, item in enumerate(value)]
        if isinstance(value, dict):
            for key in value:
                if not isinstance(key, str) or key == _TAG:
                    raise TypeError(
                        f"{path}: dictionary keys must be strings other than "
                        f"{_TAG!r}, got {key!r}"
                    )
            return {
                key: self.value(item, f"{path}[{key!r}]") for key, item in value.items()
            }
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "biufc":
                raise TypeError(
                    f"{path}: NumPy arrays of dtype {value.dtype} cannot be saved"
                )
            return {
                _TAG: "ndarray",
                "dtype": value.dtype.str,
                "shape": list(value.shape),
                "data": [self.value(x, path) for x in value.ravel().tolist()],
            }
        if isinstance(value, Parameter):
            index = self.parameters.setdefault(value, len(self.parameters))
            return {_TAG: "parameter", "id": index}
        if isinstance(value, Broadcast):
            return {
                _TAG: "broadcast",
                "type": _type_name(value.operation_type, path),
                "common": self.value(value._common, path),
                "per_element": self.value(value._per_element, path),
            }
        return self.object(value, path)

    def object(self, value: Any, path: str) -> dict[str, Any]:
        encoded = {_TAG: _type_name(type(value), path)}
        for field_info in fields(value):
            encoded[field_info.name] = self.value(
                getattr(value, field_info.name), f"{path}.{field_info.name}"
            )
        return encoded

    def ref(self, ref: RegisterRef, quantum: bool) -> list[int]:
        table = self.quantum if quantum else self.classical
        return [table[id(ref.register)], ref.index]

    def target(self, target: RegisterRef | RegisterView) -> Any:
        if isinstance(target, RegisterRef):
            return self.ref(target, quantum=True)
        return {
            "register": self.quantum[id(target.register)],
            "selector": _encode_selector(target.selector),
        }

    def register(self, reg: Register, path: str) -> dict[str, Any]:
        if type(reg) not in _REGISTER_TYPES:
            raise TypeError(
                f"{path}: register type {type(reg).__qualname__} cannot be saved"
            )
        data: dict[str, Any] = {"type": type(reg).__name__}
        if isinstance(reg, GridRegister):
            data["rows"], data["cols"] = reg.rows, reg.cols
        else:
            data["size"] = reg.size
        if reg.name is not None:
            data["name"] = reg.name
        if reg.dim is not None:
            data["dim"] = reg.dim
        if reg.metadata:
            data["metadata"] = self.value(dict(reg.metadata), f"{path}.metadata")
        return data


def _type_name(cls: type, path: str) -> str:
    """Return the stored name of a class, checking that it can be loaded."""
    name = _BUILTIN_NAMES.get(cls)
    if name is not None:
        return name
    if not is_dataclass(cls):
        raise TypeError(
            f"{path}: {cls.__module__}.{cls.__qualname__} cannot be "
            "saved; only dataclass operations and values can be saved"
        )
    if "<locals>" in cls.__qualname__:
        raise TypeError(
            f"{path}: {cls.__qualname__} is defined inside a function "
            "and could not be found when loading; define it at module "
            "level"
        )
    return f"{cls.__module__}:{cls.__qualname__}"


def _encode_float(number: float) -> float | dict[str, str]:
    if math.isfinite(number):
        return number
    return {_TAG: "float", "value": repr(number)}


def _encode_selector(selector: Any) -> dict[str, Any]:
    if isinstance(selector, AllSelector):
        return {"kind": "all"}
    if isinstance(selector, RowSelector):
        return {"kind": "row", "row": selector.row}
    if isinstance(selector, ColumnSelector):
        return {"kind": "column", "col": selector.col}
    if isinstance(selector, BlockSelector):
        return {
            "kind": "block",
            "rows": list(selector.rows),
            "cols": list(selector.cols),
        }
    if isinstance(selector, IndexSelector):
        return {"kind": "indices", "indices": selector.selected.tolist()}
    raise TypeError(f"unknown register selector {selector!r}")  # pragma: no cover


_REGISTER_TYPES = (
    QuantumRegister,
    GridRegister,
    ModeRegister,
    ClassicalRegister,
    CountRegister,
)


def _to_dict(program: Program) -> dict[str, Any]:
    """Convert a program to JSON-compatible native-format data."""
    if type(program) not in _PROGRAM_TYPES.values():
        raise TypeError(
            "to_json supports fatqat.Program and fatqat.LogicalProgram, got "
            f"{type(program).__name__!r}"
        )
    writer = _Writer(program)
    quantum = [
        writer.register(reg, f"quantum_registers[{i}]")
        for i, reg in enumerate(program.quantum_registers)
    ]
    classical = [
        writer.register(reg, f"classical_registers[{i}]")
        for i, reg in enumerate(program.classical_registers)
    ]
    instructions = []
    for index, instruction in enumerate(program.instructions):
        if isinstance(instruction, Measurement):
            instructions.append(
                {
                    "kind": "measure",
                    "targets": [writer.ref(ref, True) for ref in instruction.targets],
                    "outputs": [writer.ref(ref, False) for ref in instruction.outputs],
                }
            )
            continue
        entry: dict[str, Any] = {
            "kind": "apply",
            "operation": writer.value(
                instruction.operation, f"instructions[{index}].operation"
            ),
            "targets": [writer.target(target) for target in instruction.targets],
        }
        if instruction.condition is not None:
            entry["condition"] = [
                [writer.ref(ref, False), value] for ref, value in instruction.condition
            ]
        instructions.append(entry)
    metadata = writer.value(dict(program.metadata), "metadata")
    return {
        "format": FORMAT_NAME,
        "schema_version": SCHEMA_VERSION,
        "writer": {"name": "fatqat", "version": _writer_version()},
        "program_type": type(program).__name__,
        "parameters": [parameter.name for parameter in writer.parameters],
        "quantum_registers": quantum,
        "classical_registers": classical,
        "instructions": instructions,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


class _Reader:
    """Rebuild values, registers, and references from native data."""

    def __init__(self, parameters: list[Parameter]) -> None:
        self.parameters = parameters
        self.quantum: list[Register] = []
        self.classical: list[Register] = []

    def value(self, data: Any, path: str) -> Any:
        if data is None or isinstance(data, (bool, str, int, float)):
            return data
        if isinstance(data, list):
            return tuple(
                self.value(item, f"{path}[{i}]") for i, item in enumerate(data)
            )
        if not isinstance(data, dict):
            raise ValueError(f"{path}: unrecognized value {data!r}")
        if _TAG not in data:
            return {
                key: self.value(item, f"{path}[{key!r}]") for key, item in data.items()
            }
        tag = data[_TAG]
        if tag == "float":
            if data["value"] not in ("nan", "inf", "-inf"):
                raise ValueError(f"{path}: unknown float value {data['value']!r}")
            return float(data["value"])
        if tag == "complex":
            real, imag = self.value(data["value"], path)
            return complex(real, imag)
        if tag == "ndarray":
            items = [self.value(item, path) for item in data["data"]]
            return np.array(items, dtype=np.dtype(data["dtype"])).reshape(
                tuple(data["shape"])
            )
        if tag == "parameter":
            return self.parameters[_index(data["id"], len(self.parameters), path)]
        if tag == "broadcast":
            cls = _BUILTIN_BY_NAME.get(data["type"]) or _resolve_class(
                data["type"], path
            )
            per_element = self.value(data["per_element"], path)
            return Broadcast(
                cls,
                self.value(data["common"], path),
                {name: _per_element(values) for name, values in per_element.items()},
            )
        return self.object(data, path)

    def object(self, data: Mapping[str, Any], path: str) -> Any:
        name = data[_TAG]
        values = {
            key: self.value(item, f"{path}.{key}")
            for key, item in data.items()
            if key != _TAG
        }
        builtin = _BUILTIN_BY_NAME.get(name)
        if builtin is not None:
            # Built-in constructors take their fields and validate them.
            return builtin(**values)
        cls = _resolve_class(name, path)
        values = _complete_fields(cls, values, name, path)
        # Rebuild as a dataclass __init__ would, without calling a custom
        # constructor: set every field, then run __post_init__ if defined.
        instance = object.__new__(cls)
        for key, item in values.items():
            object.__setattr__(instance, key, item)
        post_init = getattr(instance, "__post_init__", None)
        if post_init is not None:
            post_init()
        return instance

    def ref(self, data: Any, quantum: bool, path: str) -> RegisterRef:
        registers = self.quantum if quantum else self.classical
        register_index, slot = data
        return registers[_index(register_index, len(registers), path)][slot]

    def target(self, data: Any, path: str) -> RegisterRef | RegisterView:
        if isinstance(data, list):
            return self.ref(data, True, path)
        owner = self.quantum[_index(data["register"], len(self.quantum), path)]
        selector = data["selector"]
        kind = selector["kind"]
        if kind == "all":
            return owner.all()
        if kind == "indices":
            return owner[list(selector["indices"])]
        if not isinstance(owner, GridRegister):
            raise ValueError(f"{path}: a {kind!r} view needs a GridRegister")
        if kind == "row":
            return owner.row(selector["row"])
        if kind == "column":
            return owner.column(selector["col"])
        if kind == "block":
            return owner.block(tuple(selector["rows"]), tuple(selector["cols"]))
        raise ValueError(f"{path}: unknown view kind {kind!r}")

    def register(self, data: Mapping[str, Any], quantum: bool, path: str) -> Register:
        kind = data["type"]
        allowed = (
            ("QuantumRegister", "GridRegister", "ModeRegister")
            if quantum
            else ("ClassicalRegister", "CountRegister")
        )
        if kind not in allowed:
            raise ValueError(f"{path}: unexpected register type {kind!r}")
        options = {
            "name": data.get("name"),
            "metadata": self.value(data.get("metadata", {}), f"{path}.metadata"),
        }
        if kind == "GridRegister":
            return GridRegister(data["rows"], data["cols"], dim=data["dim"], **options)
        if kind == "ModeRegister":
            return ModeRegister(data["size"], **options)
        if kind == "CountRegister":
            return CountRegister(data["size"], **options)
        cls = QuantumRegister if kind == "QuantumRegister" else ClassicalRegister
        return cls(data["size"], dim=data["dim"], **options)


def _resolve_class(path_text: str, path: str) -> type:
    """Import the class named by ``module:qualname`` and check it can be rebuilt."""
    module_name, _, qualname = path_text.partition(":")
    if not module_name or not qualname:
        raise ValueError(f"{path}: unknown type {path_text!r}")
    try:
        target: Any = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(
            f"{path}: cannot import module {module_name!r} for type "
            f"{path_text!r} ({exc})"
        ) from exc
    for part in qualname.split("."):
        target = getattr(target, part, None)
        if target is None:
            raise ValueError(f"{path}: module {module_name!r} has no {qualname!r}")
    if not isinstance(target, type) or not is_dataclass(target):
        raise ValueError(f"{path}: {path_text!r} is not a dataclass")
    return target


def _complete_fields(
    cls: type, values: dict[str, Any], name: str, path: str
) -> dict[str, Any]:
    """Check stored fields against ``cls`` and fill missing ones from defaults.

    A field added to a class after a document was written loads with its
    default. A stored field the class no longer has, or a missing field
    without a default, is an error.
    """
    class_fields = {field_info.name: field_info for field_info in fields(cls)}
    unknown = sorted(set(values) - set(class_fields))
    if unknown:
        raise ValueError(
            f"{path}: {name!r} has no field(s) {unknown}; the class may have "
            "changed since the document was written"
        )
    completed = dict(values)
    for field_name, field_info in class_fields.items():
        if field_name in completed:
            continue
        if field_info.default is not MISSING:
            completed[field_name] = field_info.default
        elif field_info.default_factory is not MISSING:
            completed[field_name] = field_info.default_factory()
        else:
            raise ValueError(
                f"{path}: the document has no value for field {field_name!r} "
                f"of {name!r}, and the field has no default"
            )
    return completed


def _index(value: Any, length: int, path: str) -> int:
    if type(value) is not int or not 0 <= value < length:
        raise ValueError(f"{path}: reference {value!r} is out of range")
    return value


def _check_header(data: Mapping[str, Any]) -> None:
    if data.get("format") != FORMAT_NAME:
        raise ValueError(
            f"not a FatQat program document (format {data.get('format')!r})"
        )
    # Schema 0.x is experimental: each version may break, so only the exact
    # version is read.
    version = data.get("schema_version")
    if version != SCHEMA_VERSION:
        writer = data.get("writer", {})
        raise ValueError(
            f"schema version {version!r} (written by {writer.get('name')} "
            f"{writer.get('version')}) cannot be read by this release, which "
            f"reads schema version {SCHEMA_VERSION}"
        )


def _load_parameters(
    names: list[str], supplied: Iterable[Parameter | ParameterVector]
) -> list[Parameter]:
    """Return one parameter per stored name, reusing supplied ones by name."""
    by_name: dict[str, Parameter] = {}
    for item in supplied:
        if isinstance(item, ParameterVector):
            members: Iterable[Parameter] = item
        elif isinstance(item, Parameter):
            members = (item,)
        else:
            raise TypeError(
                "parameters must contain Parameter or ParameterVector objects, got "
                f"{type(item).__name__!r}"
            )
        for parameter in members:
            if by_name.setdefault(parameter.name, parameter) is not parameter:
                raise ValueError(
                    "parameters contains more than one parameter named "
                    f"{parameter.name!r}"
                )
    loaded = []
    for name in names:
        if name not in by_name:
            loaded.append(Parameter(name))
        elif names.count(name) > 1:
            raise ValueError(
                f"the supplied parameter {name!r} matches more than one stored "
                "parameter"
            )
        else:
            loaded.append(by_name[name])
    return loaded


def _from_dict(
    data: Any,
    cls: type[Program],
    parameters: Iterable[Parameter | ParameterVector],
) -> Program:
    """Rebuild a program of type ``cls`` or a subclass from native data.

    The header is checked before any other key is read.
    """
    if not isinstance(data, Mapping):
        raise ValueError(f"expected a JSON object, got {type(data).__name__!r}")
    _check_header(data)
    try:
        reader = _Reader(_load_parameters(data["parameters"], parameters))
        reader.quantum = [
            reader.register(item, True, f"quantum_registers[{i}]")
            for i, item in enumerate(data["quantum_registers"])
        ]
        reader.classical = [
            reader.register(item, False, f"classical_registers[{i}]")
            for i, item in enumerate(data["classical_registers"])
        ]
        program_type = data["program_type"]
        saved_cls = _PROGRAM_TYPES.get(program_type)
        if saved_cls is None:
            raise ValueError(f"unknown program_type {program_type!r}")
        if not issubclass(saved_cls, cls):
            raise ValueError(
                f"the document holds a {program_type}, which "
                f"{cls.__name__}.from_json cannot return; use "
                f"{program_type}.from_json or Program.from_json"
            )
        program = saved_cls(
            reader.quantum,
            reader.classical,
            metadata=reader.value(data["metadata"], "metadata"),
        )
        for index, item in enumerate(data["instructions"]):
            _load_instruction(reader, program, item, f"instructions[{index}]")
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"malformed program document: {exc!r}") from exc
    return program


def _load_instruction(
    reader: _Reader, program: Program, item: Mapping[str, Any], path: str
) -> None:
    kind = item["kind"]
    if kind == "measure":
        program.measure(
            tuple(reader.ref(ref, True, path) for ref in item["targets"]),
            tuple(reader.ref(ref, False, path) for ref in item["outputs"]),
        )
        return
    if kind != "apply":
        raise ValueError(f"{path}: unknown instruction kind {kind!r}")
    operation = reader.value(item["operation"], f"{path}.operation")
    if not isinstance(operation, (Operation, Broadcast)):
        raise ValueError(f"{path}.operation: loaded value is not an Operation")
    targets = tuple(reader.target(target, path) for target in item["targets"])
    condition = item.get("condition")
    if condition is not None:
        condition = tuple(
            (reader.ref(ref, False, path), value) for ref, value in condition
        )
    try:
        program.add(operation, targets, condition=condition)
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _to_json(program: Program, indent: int | None) -> str:
    return json.dumps(_to_dict(program), indent=indent, allow_nan=False)


def _from_json(
    text: str | bytes,
    cls: type[Program],
    parameters: Iterable[Parameter | ParameterVector],
) -> Program:
    return _from_dict(json.loads(text), cls, parameters)
