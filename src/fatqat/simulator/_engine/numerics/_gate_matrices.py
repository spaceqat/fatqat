"""Runtime-neutral gate-matrix facts shared by kernels and plan passes.

Structure codes, the declared structure of each builtin kernel key, and the
dense embedding of a local matrix onto wider targets. This module MUST NOT
import Numba: NumPy engines and plan passes read it without the extra.

Numba's on-disk cache freezes the imported structure codes as constants.
After changing a code value, delete the Numba cache files.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from math import prod

import numpy as np

from ...._backends.steps import BuiltinKernelKey

# Gate-matrix structure codes. A diagonal or (phased) permutation matrix has at
# most one nonzero per row, so its application is a single multiply per amplitude
# instead of the D-term dot product a dense row needs - a machine-independent
# constant-factor win that covers most common gates (Z/S/T/RZ/CPhase/CZ are
# diagonal; X/CX/CCX/SWAP/iSwap are permutations).
_DENSE = 0
_DIAGONAL = 1
_PERMUTATION = 2


# Declared structure per canonical gate identity: the key-to-kernel table.
# The numerical runtime owns these declarations; the key carries only identity.
#
# How kernel selection flows (one classifier, one kernel family):
#   standard path   _apply_matrix_statevector calls _MatrixStructureCache.resolve.
#                   A key declared _DENSE skips the scan; everything else takes ONE
#                   `_classify_matrix` scan at plan preparation, cached per
#                   step - never per application, never per shot.
#   fallback path   _apply_unclassified_matrix handles bare Kraus matrices:
#                   the same single
#                   `_classify_matrix` scan, then the same resolved kernels.
#   compiled path   _compile_dynamic_plan bakes each gate's resolved code into
#                   the plan arrays, so the shots kernel never classifies.
#
# An entry may claim _DIAGONAL or _PERMUTATION only if that structure holds
# for EVERY parameter value of the gate (RZ is diagonal for all theta); a
# parametric gate whose structure varies claims _DENSE, which is always safe
# (RX at theta=pi happens to be a permutation, but _DENSE stays correct).
# The spec-vs-content test in test_kernel_dispatch.py enforces agreement
# with `_classify_matrix` over the whole default map.
_K = BuiltinKernelKey
_KERNEL_SPECS: dict[BuiltinKernelKey, int] = {
    # diagonal for every parameter value
    _K.I: _DIAGONAL,
    _K.Z: _DIAGONAL,
    _K.S: _DIAGONAL,
    _K.SDG: _DIAGONAL,
    _K.T: _DIAGONAL,
    _K.TDG: _DIAGONAL,
    _K.CZ: _DIAGONAL,
    _K.CS: _DIAGONAL,
    _K.RZ: _DIAGONAL,
    _K.PHASE: _DIAGONAL,
    _K.U1: _DIAGONAL,
    _K.CPHASE: _DIAGONAL,
    _K.CLOCK: _DIAGONAL,
    _K.CCLOCK: _DIAGONAL,
    _K.SUBSPACE_RZ: _DIAGONAL,
    _K.PHASE_SHIFTER: _DIAGONAL,
    # exactly one nonzero per row, for every parameter value
    _K.X: _PERMUTATION,
    _K.Y: _PERMUTATION,
    _K.CX: _PERMUTATION,
    _K.CY: _PERMUTATION,
    _K.SWAP: _PERMUTATION,
    _K.ISWAP: _PERMUTATION,
    _K.CCX: _PERMUTATION,
    _K.CSWAP: _PERMUTATION,
    _K.SHIFT: _PERMUTATION,
    _K.SUM: _PERMUTATION,
    _K.SWAP_LEVELS: _PERMUTATION,
    # generically dense
    _K.H: _DENSE,
    _K.SX: _DENSE,
    _K.RX: _DENSE,
    _K.RY: _DENSE,
    _K.U: _DENSE,
    _K.U2: _DENSE,
    _K.U3: _DENSE,
    _K.FOURIER: _DENSE,
    _K.FOURIERDG: _DENSE,
    _K.SUBSPACE_RX: _DENSE,
    _K.SUBSPACE_RY: _DENSE,
    _K.BEAM_SPLITTER: _DENSE,
}


def _local_places(dims: Sequence[int]) -> list[int]:
    """Mixed-radix place values with element 0 most significant."""
    places = [1] * len(dims)
    for i in range(len(dims) - 2, -1, -1):
        places[i] = places[i + 1] * dims[i + 1]
    return places


@lru_cache(maxsize=128)
def _embedding_indices(positions: tuple[int, ...], dims: tuple[int, ...]) -> np.ndarray:
    """Group wide basis indices into copies of a local gate in target order.

    Each row fixes all spectator digits and enumerates the gate's basis.
    Only the relative target positions and local dimensions affect the map.
    """
    spectators = tuple(i for i in range(len(dims)) if i not in positions)
    indices = np.arange(prod(dims)).reshape(dims).transpose(spectators + positions)
    size = prod(dims[i] for i in positions)
    return indices.reshape(-1, size)


def _embed_dense(
    matrix: np.ndarray,
    from_targets: tuple[int, ...],
    to_targets: tuple[int, ...],
    dims: Sequence[int],
) -> np.ndarray:
    """Widen a dense matrix onto ``to_targets``, tensoring identity onto the rest."""
    positions = tuple(to_targets.index(t) for t in from_targets)
    indices = _embedding_indices(positions, tuple(dims[t] for t in to_targets))
    out = np.zeros((indices.size, indices.size), dtype=np.complex128)
    out[indices[:, :, None], indices[:, None, :]] = matrix
    return out
