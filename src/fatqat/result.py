"""Result values returned by FATQAT execution APIs."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from .errors import BackendValidationError, ResultFieldUnavailableError

if TYPE_CHECKING:
    from qutip import Qobj

    from .simulator import ClassicalState


@dataclass(frozen=True)
class _ResultConfig:
    """Internal normalized request for data returned by one execution.

    ``counts`` is a hardware-readable result artifact. ``final_state`` is a
    simulator-only result field: its concrete representation is selected by
    the backend's ``method``. Hardware backends can derive a more specific
    config dataclass to expose additional result artifacts; a subclass that
    adds fields must validate those fields in its ``__post_init__``.
    """

    counts: bool | None = None
    final_state: bool | None = None

    def __post_init__(self) -> None:
        for name, value in (("counts", self.counts), ("final_state", self.final_state)):
            if value is not None and type(value) is not bool:
                raise BackendValidationError(
                    f"{name} must be bool or None, got {value!r}"
                )


def _decode_engine_indices_to_clbit_rows(
    indices: Iterable[int],
    measurements: Sequence[tuple[int, int]],
    system_dims: Sequence[int],
    n_clbits: int,
) -> np.ndarray:
    """Decode private engine basis indices into per-shot clbit rows.

    Each measured subsystem's digit is extracted by its own radix
    ``system_dims[engine_index]`` via the engine's little-endian place value.
    This private decoder intentionally uses prefix-product strides; it is not
    a public state-array ordering conversion. Later writes to the same clbit
    replace earlier ones; unwritten clbits stay 0.

    Args:
        indices: Sampled flat basis-state indices.
        measurements: ``(engine_index, clbit_index)`` pairs in program order.
        system_dims: Dimensions in private engine subsystem-index order.
        n_clbits: Number of classical bits in the result key.

    Returns:
        One row per shot, with clbit 0 in column 0.
    """
    index_array = np.asarray(
        indices if isinstance(indices, np.ndarray) else list(indices), dtype=int
    )
    rows = np.zeros((len(index_array), n_clbits), dtype=int)
    if len(index_array) == 0:
        return rows

    strides = _radix_strides(system_dims)
    for q, c in measurements:
        rows[:, c] = (index_array // strides[q]) % system_dims[q]
    return rows


def reduce_to_counts(
    rows: Iterable[Sequence[int]] | np.ndarray,
    row_counts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce clbit rows to distinct rows and counts.

    ``row_counts`` gives the number of shots each row stands for; by default
    every row is one shot.
    """
    row_array = np.asarray(rows, dtype=int)
    if row_array.ndim == 1:
        row_array = (
            row_array.reshape((0, 0))
            if row_array.size == 0
            else row_array.reshape((1, -1))
        )
    if row_array.shape[0] == 0:
        return row_array, np.zeros(0, dtype=int)
    # Row-wise `np.unique` compares rows field by field. Viewing each row of
    # one-byte digits as a single byte string gives the same lexicographic
    # order while sorting a flat array. Keys come from the original rows.
    if row_array.size == 0 or row_array.min() < 0 or row_array.max() > 255:
        _keys, first, inverse = np.unique(
            row_array, axis=0, return_index=True, return_inverse=True
        )
    else:
        digits = np.ascontiguousarray(row_array, dtype=np.uint8)
        keys = digits.view(np.dtype((np.void, digits.shape[1]))).ravel()
        _keys, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    counts = np.bincount(inverse.ravel(), weights=row_counts, minlength=len(first))
    return row_array[first], counts.astype(int)


def counts_dict_from_arrays(
    outcome_keys: np.ndarray,
    outcome_counts: np.ndarray,
) -> dict[tuple[int, ...], int]:
    """Package engine count arrays into the public tuple-keyed dict shape."""
    return {
        tuple(row): count
        for row, count in zip(outcome_keys.tolist(), outcome_counts.tolist())
    }


def _radix_strides(dims: Sequence[int]) -> list[int]:
    """Return the mixed-radix place value (stride) for each subsystem."""
    strides = [1] * len(dims)
    for q in range(1, len(dims)):
        strides[q] = strides[q - 1] * dims[q - 1]
    return strides


def format_count_key(key: tuple[int, ...], classical_dims: Sequence[int]) -> str:
    """Render a tuple-keyed count in public classical-slot order.

    Classical slot 0 is leftmost, matching tuple position 0. Digits are
    concatenated when every classical dimension is <= 9; commas delimit them
    once any classical dimension is >= 10. The trigger is ``classical_dims``
    (never quantum ``system_dims``).

    Args:
        key: Tuple-keyed count in ascending flat clbit index order.
        classical_dims: Per-clbit classical dimensions, used only to decide
            the rendering form.

    Returns:
        A string with classical slot 0 first (leftmost).
    """
    order = range(len(key))
    if all(d <= 9 for d in classical_dims):
        return "".join(str(key[c]) for c in order)
    return ",".join(str(key[c]) for c in order)


class Result:
    """Expose the data produced by one backend or estimator run.

    Check ``available_data`` before reading an optional field. Its accessor
    raises ``ResultFieldUnavailableError`` if the field is absent. Accessors
    generally return stored objects. ``get_counts()`` returns a new dictionary.

    Attributes:
        available_data: Immutable set of the available field names.
        metadata: Mutable dictionary of run information. Direct simulator and
            emulator results record the normalized ``execution_config`` and
            ``result_config``. The deprecated ``simulation_config`` key holds a
            copy of ``execution_config`` until its removal before FatQat 0.1.0.
            For states and operators, ``state_axes`` lists physical subsystems
            from most to least significant, with their ``device_operand`` and
            program ``register_ref`` (or ``None`` for an unused physical
            subsystem). Pulse results can report QuTiP ``solver`` and
            ``solver_options`` in ``runtime_details``. Multiple solver names
            are returned as a tuple. When present, ``max_step`` is the
            integration cap, half the shortest interval between consecutive
            control samples in the model's time unit.
    """

    def __init__(
        self,
        counts: dict[tuple[int, ...], int] | None = None,
        statevector: np.ndarray | Qobj | None = None,
        available: frozenset[str] = frozenset(),
        metadata: Mapping[str, Any] | None = None,
        classical_dims: Sequence[int] = (),
        density_matrix: np.ndarray | Qobj | None = None,
        unitary: np.ndarray | Qobj | None = None,
        superop: np.ndarray | None = None,
        data: Mapping[str, Any] | None = None,
        classical_state: ClassicalState | None = None,
        fixed_photon_state: np.ndarray | None = None,
    ) -> None:
        """Create a result from produced fields.

        Most users receive a ``Result`` from ``Job.result()``. ``metadata`` and
        ``data`` are shallow-copied; count dictionaries and arrays are retained
        by reference.

        Args:
            counts: Counts keyed by tuples in ascending flat classical-slot
                order.
            statevector: Statevector field, if produced.
            available: Core field names that their accessors may return.
            metadata: Producer-specific run metadata.
            classical_dims: Per-slot classical dimensions used to format count
                strings.
            density_matrix: Density-matrix field, if produced.
            unitary: Unitary field, if produced.
            superop: Super-operator field, if produced.
            data: Additional named fields. These names are added to
                ``available_data`` automatically and are read with
                ``get_data`` or a dedicated accessor.
            classical_state: Final classical state of one shot, if produced.
            fixed_photon_state: Fixed-photon amplitudes, if produced.

        Raises:
            BackendValidationError: If ``data`` uses ``"counts"``,
                ``"final_state"``, ``"classical_state"``, ``"statevector"``,
                ``"density_matrix"``, ``"unitary"``, ``"superop"``, or
                ``"fixed_photon_state"``, which are reserved for core fields.
        """
        self._data = dict(data) if data is not None else {}
        reserved = {
            "counts",
            "final_state",
            "classical_state",
            "statevector",
            "density_matrix",
            "unitary",
            "superop",
            "fixed_photon_state",
        }
        collisions = reserved & self._data.keys()
        if collisions:
            names = ", ".join(sorted(collisions))
            raise BackendValidationError(
                f"backend-specific data cannot replace reserved field(s) {names}"
            )
        self._counts = counts
        self._statevector = statevector
        self._density_matrix = density_matrix
        self._unitary = unitary
        self._superop = superop
        self._fixed_photon_state = fixed_photon_state
        self._classical_state = classical_state
        self.available_data = frozenset(available) | frozenset(self._data)
        self.metadata = dict(metadata) if metadata is not None else {}
        self._classical_dims = tuple(classical_dims)

    def get_data(self, name: str) -> Any:
        """Return an additional result field by name.

        Core fields such as counts and statevectors use their dedicated
        accessors.

        Args:
            name: Additional backend-specific field name.

        Returns:
            The field value.

        Raises:
            ResultFieldUnavailableError: If ``name`` is not an additional
                field in this result.
        """
        if name not in self._data:
            raise ResultFieldUnavailableError(f"{name} not available in this result")
        return self._data[name]

    def get_expectation(self) -> Any:
        """Return expectation values produced by an estimator.

        One observable produces a scalar. A list or tuple produces a
        one-dimensional NumPy array in input order.

        Raises:
            ResultFieldUnavailableError: If this result did not come from an
                estimator run.
        """
        if "expectation" not in self._data:
            raise ResultFieldUnavailableError(
                "expectation not available in this result; it is produced by "
                "Estimator.run, not by a backend run"
            )
        return self._data["expectation"]

    def get_standard_error(self) -> Any:
        """Return estimator standard errors.

        The shape matches ``get_expectation()``. Exact runs report zero.
        A sampled value reports the standard error of the estimate. It is
        ``nan`` if a nonconstant term was sampled only once.

        Raises:
            ResultFieldUnavailableError: If this result did not come from an
                estimator run.
        """
        if "standard_error" not in self._data:
            raise ResultFieldUnavailableError(
                "standard_error not available in this result; it is produced by "
                "Estimator.run, not by a backend run"
            )
        return self._data["standard_error"]

    def get_counts(self) -> dict[str, int]:
        """Return a new counts dictionary with display-string keys.

        Classical slot 0 appears on the left, matching tuple position 0.
        Digits are concatenated when every classical dimension is at most 9;
        otherwise commas separate them.

        Returns:
            A newly created dictionary; changing it does not change this
            result.

        Raises:
            ResultFieldUnavailableError: If counts were not produced.

        Examples:
            >>> import fatqat as fq
            >>> import fatqat.operations as ops
            >>> program = fq.Program(1, 1)
            >>> program.add(ops.X, 0)
            >>> program.measure(0, 0)
            >>> result = fq.simulator.Simulator("SV").run(program, shots=10).result()
            >>> result.get_counts()
            {'1': 10}
        """
        if "counts" not in self.available_data:
            raise ResultFieldUnavailableError("counts not available in this result")
        return {
            format_count_key(key, self._classical_dims): n
            for key, n in self._counts.items()
        }

    def get_counts_as_tuples(self) -> dict[tuple[int, ...], int]:
        """Return counts keyed by ascending flat classical-slot index.

        Returns:
            The stored dictionary, where tuple position 0 is classical
            index 0. Copy it before editing if you need the original counts.

        Raises:
            ResultFieldUnavailableError: If counts were not produced.
        """
        if "counts" not in self.available_data:
            raise ResultFieldUnavailableError("counts not available in this result")
        return self._counts

    def draw(
        self,
        view: str = "counts",
        *,
        stat: str = "counts",
        number_to_keep: int | None = None,
        sort: str = "key",
        ax: Any = None,
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
    ) -> Any:
        """Draw measurement outcomes as a bar chart.

        The default Matplotlib color cycle uses FATQAT's palette. An explicitly
        configured Matplotlib color cycle and other ``rcParams`` are preserved.

        Args:
            view: Result view to draw. Must be ``"counts"``.
            stat: ``"counts"`` (default) shows raw counts.
                ``"frequencies"`` divides each count by the total shot count.
            number_to_keep: Keep the most frequent outcomes and combine the
                remainder into an ``"other"`` bar. ``None`` keeps all outcomes.
            sort: Display outcomes by ``"key"`` or descending ``"count"``.
            ax: Existing Matplotlib axis, or ``None`` to create a figure.
            title: Optional plot title.
            figsize: Figure size used only when creating a new figure.

        Returns:
            A Matplotlib ``Figure``.

        Raises:
            ResultFieldUnavailableError: If counts were not produced.
            ValueError: If the view or drawing options are invalid.
            TypeError: If an option has the wrong type.
        """
        if view != "counts":
            raise ValueError(f"unsupported Result view {view!r}; expected 'counts'")

        from .visualization._counts import _draw_result_counts

        return _draw_result_counts(
            self,
            stat=stat,
            number_to_keep=number_to_keep,
            sort=sort,
            ax=ax,
            title=title,
            figsize=figsize,
        )

    def get_statevector(self) -> np.ndarray | Qobj:
        """Return the produced statevector.

        Simulator backends return a length-``D`` array, where ``D`` is the
        product of subsystem dimensions. Pulse emulators return a QuTiP ket
        ``Qobj`` of shape ``(D, 1)`` whose ``dims`` list the subsystem
        dimensions; use ``.full().ravel()`` for a flat array. Basis indices and
        ``metadata["state_axes"]`` use public most-significant-first subsystem
        order.

        Returns:
            The statevector array, or a ket ``Qobj`` for pulse emulators.

        Raises:
            ResultFieldUnavailableError: If a statevector was not produced.

        """
        if "statevector" not in self.available_data:
            raise ResultFieldUnavailableError(
                "statevector not available in this result"
            )
        return self._statevector

    def get_density_matrix(self) -> np.ndarray | Qobj:
        """Return the produced density matrix.

        Simulator backends return a ``(D, D)`` array, where ``D`` is the
        product of subsystem dimensions. Pulse emulators return a QuTiP
        operator ``Qobj`` of the same shape; use ``.full()`` for an array. Both
        matrix axes and ``metadata["state_axes"]`` use public
        most-significant-first subsystem order.

        Returns:
            The density-matrix array, or an operator ``Qobj`` for pulse
            emulators.

        Raises:
            ResultFieldUnavailableError: If a density matrix was not produced.

        """
        if "density_matrix" not in self.available_data:
            raise ResultFieldUnavailableError(
                "density_matrix not available in this result"
            )
        return self._density_matrix

    def get_unitary(self) -> np.ndarray | Qobj:
        """Return the program's unitary matrix.

        Rows and columns use the same public most-significant-first basis as
        returned statevectors.

        Returns:
            A ``(D, D)`` array, or an operator ``Qobj`` for pulse emulators,
            where ``D`` is the product of the subsystem dimensions. Column
            ``j`` is the state prepared from basis state ``|j>``. To compare
            column 0 with a statevector from a pulse emulator, use the
            backend's frame convention for each output.

        Raises:
            ResultFieldUnavailableError: If a unitary was not produced.

        """
        if "unitary" not in self.available_data:
            raise ResultFieldUnavailableError("unitary not available in this result")
        return self._unitary

    def get_superop(self) -> np.ndarray:
        """Return the program's super-operator matrix.

        The representation uses column stacking: flatten both input and output
        density matrices with ``reshape(-1, order="F")``. A unitary program's
        super-operator is ``numpy.kron(U.conj(), U)``. The underlying density
        matrix axes use the public most-significant-first basis.

        Returns:
            A ``(D**2, D**2)`` array, where ``D`` is the product of the
            subsystem dimensions.

        Raises:
            ResultFieldUnavailableError: If a super-operator was not produced.

        """
        if "superop" not in self.available_data:
            raise ResultFieldUnavailableError("superop not available in this result")
        return self._superop

    def get_fixed_photon_state(self) -> np.ndarray:
        """Return the produced fixed-photon state.

        A fixed-photon state is not a product of subsystem spaces: it holds
        one amplitude for each occupation with the run's total photon number,
        ``metadata["num_photons"]``. Rows list the occupations, in
        ``metadata["state_axes"]`` order, lexicographically: the statevector
        basis order, so the amplitudes equal a statevector's entries for those
        occupations. `fatqat.simulator.fixed_photon_index` and
        `fatqat.simulator.fixed_photon_occupation` convert between rows and
        occupations.

        Returns:
            A length-``D`` array, where ``D`` is the number of occupations.

        Raises:
            ResultFieldUnavailableError: If a fixed-photon state was not
                produced.
        """
        if "fixed_photon_state" not in self.available_data:
            raise ResultFieldUnavailableError(
                "fixed_photon_state not available in this result"
            )
        return self._fixed_photon_state

    def get_classical_state(self) -> ClassicalState:
        """Return the classical state at the end of the run.

        Simulators produce it when ``result_config`` requests
        ``"final_classical_state"``. It holds one shot's register digits in
        ``clbits`` and its site occupancy in ``occupied``, where ``None``
        means every site is occupied.

        Returns:
            A ``fatqat.simulator.ClassicalState``.

        Raises:
            ResultFieldUnavailableError: If a final classical state was not
                produced.

        Examples:
            >>> import fatqat as fq
            >>> import fatqat.operations as ops
            >>> program = fq.Program(1, 1)
            >>> program.add(ops.X, 0)
            >>> program.measure(0, 0)
            >>> result = fq.simulator.Simulator("SV").run(
            ...     program,
            ...     shots=1,
            ...     result_config={"final_classical_state": True},
            ... ).result()
            >>> result.get_classical_state().clbits
            [1]
        """
        if "classical_state" not in self.available_data:
            raise ResultFieldUnavailableError(
                "classical_state not available in this result"
            )
        return self._classical_state
