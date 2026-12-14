"""Values given per element of an operation on register views."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .parameters import ParameterVector

if TYPE_CHECKING:
    from .operations import Operation

__all__ = ["Broadcast", "broadcast"]


@dataclass(frozen=True, eq=False)
class Broadcast:
    """Give each element of register views its own operation.

    Create it with `fatqat.broadcast` and add it with `Program.add` to the
    views. Direct construction is unsupported. ``len()`` gives the number of
    elements.

    Attributes:
        operation_type: The `fatqat.operations.Operation` subclass of every
            element.
    """

    operation_type: type[Operation]
    _common: dict[str, Any]
    _per_element: dict[str, np.ndarray | tuple]
    # The operations, built once here, which also checks every element.
    _elements: tuple[Operation, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        length = len(next(iter(self._per_element.values())))
        elements = tuple(self._build(index) for index in range(length))
        object.__setattr__(self, "_elements", elements)

    def _build(self, index: int) -> Operation:
        values = {}
        for argument, entries in self._per_element.items():
            entry = entries[index]
            if isinstance(entry, np.generic):
                entry = entry.item()
            values[argument] = entry
        return self.operation_type(**self._common, **values)

    def __len__(self) -> int:
        """Return the number of elements."""
        return len(self._elements)

    def element(self, index: int) -> Operation:
        """Return the operation of element ``index``.

        Args:
            index: Position of the element.

        Returns:
            The operation built from entry ``index`` of each per-element value.
        """
        return self._elements[index]


def broadcast(
    operation_type: type[Operation], /, *args: Any, **kwargs: Any
) -> Broadcast:
    """Give values per element to an operation applied to register views.

    The arguments are those of the constructor of ``operation_type``. A list,
    a NumPy array, or a `ParameterVector` gives one value per element, along
    its first axis. Any other value, a tuple included, is the same for every
    element. The operation of every element is checked when the broadcast is
    made and added. The constructor must take these values by name, so an
    operation whose constructor takes ``*args`` cannot be broadcast.

    Args:
        operation_type: A `fatqat.operations.Operation` subclass.
        *args: Positional constructor arguments.
        **kwargs: Keyword constructor arguments.

    Returns:
        A `Broadcast` to add with `Program.add` to views of an operation with
        a fixed number of targets, one entry per position of the views.

    Raises:
        TypeError: If ``operation_type`` is not an ``Operation`` subclass, or
            the arguments do not fit its constructor.
        ValueError: If no value is given per element, the per-element values
            differ in length, or they are empty. The constructor of ``operation_type``
            also raises its own errors for the values of an element.
    """
    # Imported here: the operations package imports this module indirectly.
    from .operations import Operation  # pylint: disable=import-outside-toplevel

    if not (isinstance(operation_type, type) and issubclass(operation_type, Operation)):
        raise TypeError(
            f"broadcast takes an Operation subclass, got {operation_type!r}"
        )
    name = operation_type.name
    signature = inspect.signature(operation_type)
    try:
        arguments = signature.bind(*args, **kwargs).arguments
    except TypeError as exc:
        raise TypeError(f"broadcast of {name}: {exc}") from None
    common, per_element = {}, {}
    for argument, value in arguments.items():
        kind = signature.parameters[argument].kind
        if kind not in (kind.POSITIONAL_OR_KEYWORD, kind.KEYWORD_ONLY):
            raise TypeError(
                f"broadcast of {name}: argument {argument!r} cannot be given by name"
            )
        if isinstance(value, (list, np.ndarray, ParameterVector)):
            per_element[argument] = _per_element(value)
        else:
            common[argument] = value
    if not per_element:
        raise ValueError(
            f"broadcast of {name} has no value per element; add the operation "
            "itself to give every element the same values"
        )
    lengths = {argument: len(values) for argument, values in per_element.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(
            f"broadcast of {name} has values per element of different lengths "
            f"{lengths}"
        )
    if 0 in lengths.values():
        raise ValueError(f"broadcast of {name} has no elements")
    return Broadcast(operation_type, common, per_element)


def _per_element(value: Any) -> np.ndarray | tuple:
    """Store values per element: numbers of one type as a read-only array.

    That is a NumPy array that does not hold objects, or a sequence whose
    entries are all ``float`` or all ``int``. Any other sequence is kept as a
    tuple of its entries, unchanged.
    """
    if not isinstance(value, np.ndarray):
        entries = tuple(value)
        if set(map(type, entries)) not in ({float}, {int}):
            return entries
        try:
            value = np.array(entries)
        except OverflowError:
            return entries
    if value.dtype == object:
        return tuple(value)
    if value.ndim == 0:
        raise ValueError("a NumPy array of values per element needs an axis")
    array = np.array(value)
    array.flags.writeable = False
    return array


def _element_operation(operation: Any, index: int) -> Any:
    """Return the operation of element ``index`` of an operation on views.

    That is ``operation`` itself, or the element of a `Broadcast`. Every
    element has the same type, so element 0 also tells the kind of operation.
    """
    return operation.element(index) if isinstance(operation, Broadcast) else operation


def _holds_objects(values: np.ndarray | tuple) -> bool:
    """Return whether per-element ``values`` may hold a `Parameter`."""
    return not isinstance(values, np.ndarray) or values.dtype == object
