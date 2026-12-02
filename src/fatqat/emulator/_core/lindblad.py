"""Validate pulse noise and bind resolved Lindblad operators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...errors import BackendValidationError
from ...noise import (
    AmplitudeDamping,
    Depolarizing,
    Loss,
    NoiseModel,
    PauliChannel,
    PhaseDamping,
    TransitionRelaxation,
)
from ...noise.lindblad import LindbladImplementationMap
from ...operations import Reset
from ...noise.transition_relaxation import transition_operator


@dataclass(frozen=True)
class ResolvedLindbladTerm:
    """One local Lindblad operator bound to target subsystems.

    ``local_operator`` acts on one target subsystem. ``engine_indices`` selects
    indices in the owning pulse allocation on which that operator is active.
    Built-in QuTiP allocations use public model/factor order. The matrix is read-only so
    a resolved execution plan cannot be mutated by a simulator. Operation
    scope belongs to the containing ``PulseBlock``.
    """

    local_operator: np.ndarray
    engine_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        operator = np.asarray(self.local_operator, dtype=complex)
        if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
            raise BackendValidationError("Lindblad local operator must be square")
        operator = np.array(operator, dtype=complex, copy=True)
        operator.flags.writeable = False
        indices = tuple(self.engine_indices)
        if (
            not indices
            or len(set(indices)) != len(indices)
            or any(type(index) is not int or index < 0 for index in indices)
        ):
            raise BackendValidationError(
                "Lindblad engine indices must be distinct non-negative ints"
            )
        object.__setattr__(self, "local_operator", operator)
        object.__setattr__(self, "engine_indices", indices)


def bind_lindblad_operators(
    local_operators: tuple[np.ndarray, ...], *, engine_indices: tuple[int, ...]
) -> tuple[ResolvedLindbladTerm, ...]:
    """Bind reusable local collapse operators to pulse-allocation indices.

    One resolved local operator becomes one :class:`ResolvedLindbladTerm` and
    may apply to every index in ``engine_indices``. Tensor expansion remains
    the concrete adapter's responsibility.
    """
    return tuple(
        ResolvedLindbladTerm(operator, engine_indices) for operator in local_operators
    )


def _lindblad_noise_rejection_reasons(
    noise_model: NoiseModel,
    implementation_map: LindbladImplementationMap,
    *,
    local_dimension: int,
    backend_name: str,
    allow_operation_scoped: bool = True,
    supports_readout_confusion: bool,
    readout_confusion_shape: tuple[int, int] | None = None,
) -> tuple[str, ...]:
    """Return rejections from shared pulse-noise rules and family policy."""
    rejection_reasons: list[str] = []

    for channel, operation in noise_model._noise_sources():
        background = operation is None
        channel_type = type(channel)
        built_in_damping = channel_type in (
            AmplitudeDamping,
            PhaseDamping,
            Depolarizing,
            TransitionRelaxation,
        )
        finite_mode = built_in_damping and channel.p is not None
        mode = None
        if built_in_damping:
            mode = "p" if finite_mode else "rate"

        invalid_transition = None
        if channel_type is TransitionRelaxation:
            try:
                transition_operator(channel, local_dimension)
            except BackendValidationError as exc:
                invalid_transition = str(exc)

        qualifiers: list[str] = []
        if mode is not None:
            qualifiers.append(mode)
        if background:
            qualifiers.append("background")
        label = channel_type.__name__
        if qualifiers:
            label += f"({', '.join(qualifiers)})"

        reason = None
        authored_arity = None if isinstance(channel, Loss) else channel.num_subsystems
        if isinstance(channel, Loss):
            reason = "carrier occupancy loss is not a Lindblad generator"
        elif authored_arity is not None and authored_arity != 1:
            reason = "pulse Lindblad declarations must be single-subsystem"
        elif invalid_transition is not None:
            reason = invalid_transition
        elif finite_mode:
            reason = "finite probability mode is not a pulse generator"
        elif channel_type is PauliChannel:
            reason = (
                "pulse-family policy treats PauliChannel as finite-only; a "
                "registered Lindblad implementation does not override that policy"
            )
        elif not background and not allow_operation_scoped:
            reason = "only background generators are supported"
        elif operation is type(Reset):
            reason = "a reset is instantaneous and has no pulse to act during"
        elif implementation_map.implementation_for(channel_type) is None:
            reason = "no registered Lindblad implementation"

        if reason is not None:
            rejection_reasons.append(
                f"{label} is not supported by {backend_name}: {reason}"
            )

    readout_confusions = noise_model._readout_confusions()
    if readout_confusions:
        reason = None
        if not supports_readout_confusion:
            reason = "this family has no readout-confusion boundary"
        elif readout_confusion_shape is not None and any(
            declaration.matrix.shape != readout_confusion_shape
            for declaration in readout_confusions
        ):
            shape = " x ".join(str(dimension) for dimension in readout_confusion_shape)
            reason = f"readout confusion must be a {shape} matrix"
        if reason is not None:
            rejection_reasons.append(
                f"ReadoutConfusion is not supported by {backend_name}: {reason}"
            )

    return tuple(dict.fromkeys(rejection_reasons))
