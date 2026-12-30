"""Step-level gate fusion: limits, block scheduling, fused steps, and engine runs."""

import subprocess
import sys
from dataclasses import replace
from math import prod
from types import SimpleNamespace

import numpy as np
import pytest

import fatqat as fq
import fatqat.operations as ops
from fatqat._backends import steps
from fatqat._backends.steps import ApplyMatrixStep, ApplyParametricMatrixStep
from fatqat._backends.steps import BuiltinKernelKey as Key
from fatqat.errors import BackendValidationError
from fatqat.noise import Depolarizing, NoiseModel, ReadoutConfusion
from fatqat.simulator import (
    AtomArraySimulator,
    ClassicalState,
    EvolutionState,
    Simulator,
)
from fatqat.simulator._engine.binding import _bind_parameter_batch
from fatqat.simulator._engine.engines import base
from fatqat.simulator._engine.engines.numpy_engine import NumpyFixedPhotonEngine
from fatqat.simulator._engine.numerics._gate_matrices import (
    _DENSE,
    _DIAGONAL,
    _KERNEL_SPECS,
    _PERMUTATION,
)
from fatqat.simulator._engine.optimization import fusion
from fatqat.simulator._engine.optimization.fusion import fuse_blocks, schedule
from fatqat.simulator._execution_contract import (
    _GateFusionLimits,
    _KernelCapabilities,
)

# Merging is forced at every size so that each test isolates one rule.
FORCED = _GateFusionLimits(min_size=0, max_dim=8, structure_aware=False)
FORCED_AWARE = replace(FORCED, structure_aware=True)


def _gate(targets, key=None, dims=None, condition=None):
    """An identity matrix step; scheduling reads everything but the matrix."""
    size = prod((dims or {}).get(target, 2) for target in targets)
    return ApplyMatrixStep(
        matrix=np.eye(size, dtype=complex),
        target_indices=tuple(targets),
        condition=condition,
        kernel_key=key,
    )


def _assert_partition(blocks, plan):
    # Each step appears exactly once and each subsystem sees its original
    # sequence, even when independent gates share an earlier block.
    order = [index for block in blocks for index in block]
    assert sorted(order) == list(range(len(plan)))
    latest = {}
    for index in order:
        for target in getattr(plan[index], "target_indices", ()):
            assert latest.get(target, -1) < index
            latest[target] = index


def _schedule(plan, dims, limits):
    blocks = schedule(plan, dims, limits)
    _assert_partition(blocks, plan)
    return blocks


def test_kernel_capabilities_declare_no_gate_fusion_by_default():
    # Engines opt in to gate fusion one at a time, so a capability record
    # that does not mention it must leave plans unfused.
    capabilities = _KernelCapabilities(
        supports_kernel_threads=False, thread_capacity=1, supports_fusion=False
    )

    assert capabilities.gate_fusion is None


def test_gate_fusion_limits_are_hashable_values():
    # Limits live inside the hashable engine capabilities, so equal limits
    # must compare and hash equal.
    first = _GateFusionLimits(
        min_size=4, max_dim=8, structure_aware=True, cost_by_dim=((2, 1.0),)
    )
    second = _GateFusionLimits(
        min_size=4, max_dim=8, structure_aware=True, cost_by_dim=((2, 1.0),)
    )
    capabilities = _KernelCapabilities(
        supports_kernel_threads=False,
        thread_capacity=1,
        supports_fusion=False,
        gate_fusion=first,
    )

    assert first == second and hash(first) == hash(second)
    assert len({first, second}) == 1
    assert hash(capabilities) == hash(replace(capabilities, gate_fusion=second))


# Each pair is (first gate, second gate, blocks when structure-aware). Keys
# are diagonal (RZ, CZ), permutation (X), dense (H, RX), or undeclared (None).
STRUCTURE_PAIRS = [
    ((Key.RZ, (0,)), (Key.H, (0,)), 1),
    ((Key.H, (0,)), (Key.CZ, (0, 1)), 2),
    ((Key.X, (0,)), (Key.H, (0,)), 1),
    ((None, (0,)), (Key.RZ, (0,)), 1),
    ((Key.CX, (1, 0)), (None, (0, 1)), 1),
    ((Key.CZ, (0, 1)), (Key.RY, (0,)), 2),
    ((Key.RY, (0,)), (Key.RZ, (1,)), 2),
    ((Key.RZ, (0,)), (Key.X, (0,)), 1),
    ((Key.RZ, (0,)), (Key.CZ, (0, 1)), 1),
    ((Key.X, (0,)), (Key.CZ, (0, 1)), 1),
    ((Key.H, (0,)), (Key.RX, (0,)), 1),
]


@pytest.mark.parametrize("aware", [False, True], ids=["unaware", "aware"])
def test_adjacent_mixed_gates_merge_only_on_identical_targets(aware):
    limits = replace(FORCED, structure_aware=aware)
    got = [
        len(_schedule((_gate(first, key1), _gate(second, key2)), (2, 2), limits))
        for (key1, first), (key2, second), _blocks in STRUCTURE_PAIRS
    ]

    assert got == [blocks if aware else 1 for _, _, blocks in STRUCTURE_PAIRS]


def test_phases_can_join_an_earlier_dense_block_without_widening_it():
    # The first phase stays with the rotation on 0. Only the phase on 1
    # can move across that rotation and CZ into the earlier dense block.
    plan = (
        _gate((0, 1)),
        _gate((0,), Key.RZ),
        _gate((0,), Key.RY),
        _gate((0, 2), Key.CZ),
        _gate((1,), Key.RZ),
    )
    assert _schedule(plan, (2, 2, 2), FORCED_AWARE) == ((0, 4), (1, 2), (3,))


def test_kernel_specs_use_only_merge_lattice_codes():
    # The structure lattice orders diagonal, permutation, and dense only; a
    # sparse code in the spec table would have no place in it.
    assert set(_KERNEL_SPECS.values()) <= {_DENSE, _DIAGONAL, _PERMUTATION}


def test_width_limit_uses_local_hilbert_dimension():
    four = replace(FORCED, max_dim=4)
    qutrits = {0: 3, 1: 3}
    two_qutrits = (_gate((0,), dims=qutrits), _gate((1,), dims=qutrits))

    assert len(_schedule((_gate((0, 1)), _gate((0, 1))), (2, 2, 2), four)) == 1
    assert len(_schedule((_gate((0, 1)), _gate((1, 2))), (2, 2, 2), four)) == 2
    # Two qutrits span dimension 9, not 2**2.
    assert len(_schedule(two_qutrits, (3, 3), replace(FORCED, max_dim=8))) == 2
    assert len(_schedule(two_qutrits, (3, 3), replace(FORCED, max_dim=9))) == 1
    # A previous three-qubit gate cannot absorb another gate at this
    # width. The final two gates can still share a two-qubit product.
    plan = (_gate((0, 1, 2)), _gate((3,)), _gate((0,)))
    assert len(_schedule(plan, (2,) * 4, four)) == 2


@pytest.mark.parametrize(
    ("cost_by_dim", "blocks"),
    [
        (((2, 1.0), (4, 2.0)), 2),
        (((2, 1.0), (4, 1.5)), 1),
        (((2, 1.0),), 2),
    ],
    ids=["equal cost", "cheaper", "missing dimension"],
)
def test_cost_table_merges_only_when_strictly_cheaper(cost_by_dim, blocks):
    limits = replace(FORCED, cost_by_dim=cost_by_dim)

    assert len(_schedule((_gate((0,)), _gate((1,))), (2, 2), limits)) == blocks


def test_density_matrix_widens_phase_gates_but_keeps_independent_dense_passes():
    limits = Simulator("DM", runtime="numba")._engine.capabilities.kernels.gate_fusion
    plan = (
        _gate((0,), Key.RY),
        _gate((0,), Key.RX),
        _gate((1,), Key.RX),
        _gate((0,), Key.RZ),
        _gate((1,), Key.RZ),
        _gate((2,), Key.RZ),
        _gate((3,), Key.RZ),
    )
    assert schedule(plan, (2,) * 6, limits) is None
    dims = (2,) * 7
    fused = fuse_blocks(plan, _schedule(plan, dims, limits), dims)
    assert [step.target_indices for step in fused] == [(0,), (1,), (2, 3)]


BARRIERS = {
    "channel": steps.ApplyChannelStep(
        kraus_ops=(np.eye(2, dtype=complex),), target_indices=(0,)
    ),
    "loss": steps.LossStep(target_indices=(0,), p=0.1),
    "measurement": steps.MeasurementStep(measured_indices=(0,), classical_indices=(0,)),
    "reset": steps.ResetStep(reset_indices=(0,)),
    "put": steps.PutStep(target_indices=(0,)),
    "custom": steps.CustomOperationStep(
        operation=ops.H, implementation=None, target_indices=(0,)
    ),
    "conditioned matrix": _gate((0,), condition=((0, 1),)),
}


@pytest.mark.parametrize("barrier", BARRIERS.values(), ids=BARRIERS.keys())
def test_barrier_closes_block_and_keeps_identity(barrier):
    # The boundary acts on subsystem 0 and must also fence subsystem 1.
    plan = (_gate((1,)), barrier, _gate((1,)))

    blocks = _schedule(plan, (2, 2), FORCED)
    fused = fuse_blocks(plan, blocks, (2, 2))

    assert len(blocks) == 3
    assert len(fused) == 3 and all(out is step for out, step in zip(fused, plan))


def test_density_channels_share_a_pass_across_disjoint_gates():
    # Equal outputs alone would not catch a disabled optimization.
    noise = steps.ApplyChannelStep((np.diag([1, 0.8]),), (0,))
    other = _gate((2,))
    reset = steps.ResetStep((0,))
    plan = (noise, _gate((1, 0)), other, noise, reset, noise)
    grouped, disjoint, barrier, tail = fusion.density_channel_blocks(plan, (2,) * 8)
    assert _same_steps(grouped, (noise, plan[1], noise))
    assert _same_steps((*disjoint, *barrier, *tail), (other, reset, noise))


def test_noisy_density_sweep_preserves_target_order_and_reset():
    theta = fq.Parameter("theta")
    program = fq.Program(8)
    program.add(ops.RY(theta), 0)
    program.add(ops.H, 4)
    program.add(ops.CX, (0, 7))
    program.add(ops.RZ(0.4), 7)
    program.add(ops.CX, (7, 0))
    program.add(ops.Reset, 7)
    program.add(ops.CX, (4, 7))
    program.add(ops.RY(theta), 7)
    noise = NoiseModel()
    noise.add(fq.noise.AmplitudeDamping(p=0.17), operation=ops.RY)
    noise.add(Depolarizing(p=0.04), operation=ops.CX)
    backend = Simulator("DM", runtime="numba", noise=noise)
    weights = np.arange(1, 2**8 + 1)

    def sweep(fused):
        return backend.run_sweep(
            program,
            {theta: [0.3, -1.2]},
            shots=0,
            initial_state=np.diag(weights / weights.sum()),
            execution_config={"fusion": fused},
            result_config=STATE_ONLY,
        ).result()

    for actual, expected in zip(sweep(True), sweep(False), strict=True):
        np.testing.assert_allclose(
            actual.get_density_matrix(),
            expected.get_density_matrix(),
            atol=1e-12,
            rtol=0,
        )


def test_fuse_gate_channels_merges_an_adjacent_same_target_pair():
    m = np.array([[0, 1], [1, 0]], dtype=complex)  # X
    k0 = np.sqrt(0.9) * np.eye(2, dtype=complex)
    k1 = np.sqrt(0.1) * np.diag([1, -1])
    gate = ApplyMatrixStep(matrix=m, target_indices=(0,))
    channel = steps.ApplyChannelStep(kraus_ops=(k0, k1), target_indices=(0,))

    plan = (_gate((1,)), gate, channel, _gate((1,)))
    blocks = schedule(plan, (2, 2), FORCED, fuse_channels=True)
    before, fused, after = fuse_blocks(plan, blocks, (2, 2))

    assert before is plan[0] and after is plan[-1]
    assert isinstance(fused, steps.ApplyChannelStep)
    assert fused.target_indices == (0,)
    np.testing.assert_allclose(fused.kraus_ops, (k0 @ m, k1 @ m))


def test_fuse_gate_channels_leaves_unfusable_pairs_untouched():
    kraus = (np.eye(2, dtype=complex),)
    gate = _gate((0,))
    other_target = steps.ApplyChannelStep(kraus_ops=kraus, target_indices=(1,))
    conditioned = steps.ApplyChannelStep(
        kraus_ops=kraus, target_indices=(0,), condition=((0, 1),)
    )
    reversed_targets = steps.ApplyChannelStep(
        kraus_ops=(np.eye(4),), target_indices=(1, 0)
    )
    plan = [gate, other_target, gate, conditioned, _gate((0, 1)), reversed_targets]

    blocks = schedule(plan, (2, 2), FORCED, fuse_channels=True)
    assert _same_steps(fuse_blocks(plan, blocks, (2, 2)), plan)


@pytest.mark.parametrize(
    "dim, width, gate, targets, fused",
    [
        (2, 6, ops.CPhase, (0, 1), False),
        (2, 7, ops.CPhase, (0, 1), True),
        (2, 2, ops.RZ, (0,), True),
        (3, 3, ops.SubspaceRY, (0,), False),
        (3, 4, ops.SubspaceRX, (0,), True),
        (3, 4, ops.SubspaceRY, (0,), True),
        (3, 4, ops.SubspaceRZ, (0,), False),
        (3, 5, ops.SubspaceRZ, (0,), True),
        (4, 3, ops.SubspaceRZ, (0,), False),
        (4, 3, ops.SubspaceRY, (0,), False),
        (4, 4, ops.SubspaceRZ, (0,), True),
    ],
)
def test_noisy_sweep_fusion_uses_local_and_physical_dimensions(
    dim, width, gate, targets, fused
):
    theta = fq.Parameter("theta")
    program = fq.Program([fq.QuantumRegister(width, dim=dim)])
    program.add(gate(theta) if dim == 2 else gate(theta, (0, 1)), targets)
    noise = NoiseModel()
    noise.add(Depolarizing(p=0.015), operation=gate)
    backend = Simulator("DM", runtime="numba", noise=noise)
    plan, _ = backend._prepare_program(
        program, parameter_values={theta: np.array([0.2, 0.7])}
    )
    limits = backend._engine.capabilities.kernels.gate_fusion
    # Repetitions must not push a small register across the threshold.
    blocks = schedule(plan, (dim,) * width, limits, fuse_channels=True, repetitions=64)
    assert len(blocks) == (1 if fused else 2)


def _sweep_plan():
    """A lowered two-qubit plan whose RZ, RX, and RZ steps await binding."""
    theta = fq.Parameter("theta")
    program = fq.Program(2)
    for operation, targets in (
        (ops.RZ(theta), 0),
        (ops.CZ, (0, 1)),
        (ops.RX(theta), 0),
        (ops.RZ(theta), 0),
        (ops.H, 0),
    ):
        program.add(operation, targets)
    plan, _facts = Simulator("SV")._prepare_program(
        program, parameter_values={theta: np.array([0.0, 0.3])}
    )
    return plan


def test_fuse_blocks_rejects_unbound_parametric_plan():
    plan = _sweep_plan()

    with pytest.raises(RuntimeError, match="bound"):
        fuse_blocks(plan, schedule(plan, (2, 2), FORCED), (2, 2))


@pytest.mark.parametrize("limits", [FORCED, FORCED_AWARE], ids=["unaware", "aware"])
def test_parametric_gate_structure_is_independent_of_angle(limits):
    # The declared structure applies to every angle, even when RX(0) is I.
    lowered = _sweep_plan()
    bound = list(_bind_parameter_batch(lowered, (2, 2)))
    first = lowered[0]
    # The diagonal parametric RZ merges with CZ only if its key is used.
    assert type(first) is ApplyParametricMatrixStep
    assert (
        first.implementation._kernel_key(first.operation, targets=first.targets)
        is Key.RZ
    )

    want = _schedule(lowered, (2, 2), limits)

    assert len(want) < len(lowered) and len(bound) == 2
    assert all(schedule(entry, (2, 2), limits) == want for entry in bound)


def test_independent_layers_share_blocks_within_the_width_limit():
    layers = tuple(_gate((q,), Key.X) for q in range(7))
    layers += tuple(_gate((q,), Key.Y) for q in range(7))
    dims = (2,) * 7

    blocks = _schedule(layers, dims, FORCED_AWARE)
    targets = [
        tuple(sorted({t for i in block for t in layers[i].target_indices}))
        for block in blocks
    ]

    assert targets == [(0, 1, 2), (3, 4, 5), (6,)]
    assert len(_schedule(layers, dims, replace(FORCED_AWARE, max_dim=2))) == 7


def test_only_disjoint_gates_can_cross_an_entangling_gate(monkeypatch):
    # X(0) can join the first block across CX(1, 2). The final CX(0, 1)
    # depends on both blocks and must execute after CX(1, 2).
    limits = replace(FORCED, max_dim=4)
    _force_limits(monkeypatch, "SV", "numpy", limits)
    program = fq.Program(3)
    program.add(ops.H, 0)
    program.add(ops.CX, (0, 1))
    program.add(ops.CX, (1, 2))
    program.add(ops.X, 0)
    program.add(ops.CX, (0, 1))
    expected = _final_state(program, "SV", "numpy", fused=False)
    actual = _final_state(program, "SV", "numpy", fused=True)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def _fused(*gates):
    """Lower a two-qubit program and fuse it into its single step."""
    program = fq.Program(2)
    for operation, targets in gates:
        program.add(operation, targets)
    plan, _facts = Simulator("SV")._lower_program(program)
    fused = fuse_blocks(plan, schedule(plan, (2, 2), FORCED_AWARE), (2, 2))
    assert len(fused) == 1
    return fused[0]


def test_fused_step_keeps_sparse_structure_in_numba_caches():
    # A fused step has no kernel key, so the Numba caches scan its matrix and
    # keep the diagonal or permutation kernel instead of falling back to dense.
    pytest.importorskip("numba")
    from fatqat.simulator._engine.numerics.numba_kernels._matrix_cache import (
        _MatrixStructureCache,
        _SuperoperatorCache,
    )

    diagonal = _fused((ops.RZ(0.3), 0), (ops.CZ, (0, 1)))
    permutation = _fused((ops.X, 0), (ops.CZ, (0, 1)))

    assert _MatrixStructureCache().resolve(diagonal)[0] == _DIAGONAL
    assert _MatrixStructureCache().resolve(permutation)[0] == _PERMUTATION
    assert _SuperoperatorCache().resolve(diagonal)[1] == _DIAGONAL
    assert _SuperoperatorCache().resolve(permutation)[1] == _PERMUTATION


def test_neutral_gate_matrices_and_numpy_engine_import_without_numba():
    # NumPy engines and plan passes read structure codes and kernel specs from
    # the neutral module. A Numba import there breaks installs without the
    # extra, so the check runs in a fresh process with Numba blocked.
    code = """
import importlib
import sys
sys.modules['numba'] = None
for name in (
    'fatqat.simulator._engine.numerics._gate_matrices',
    'fatqat.simulator._engine.optimization.fusion',
    'fatqat.simulator._engine.engines.numpy_engine',
    'fatqat.simulator._engine.engines.base',
    'fatqat',
):
    importlib.import_module(name)
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr


# ---- engine runs ------------------------------------------------------------
# Default limits skip small systems, so each test declares forced limits on
# the engine class that `Simulator` builds, and observes the gate pass through
# the `fusion` module attributes that the engine entry calls.

SEED = 20261103
STATE_ONLY = {"counts": False, "final_state": True}
STATE_GETTERS = {"SV": "get_statevector", "DM": "get_density_matrix"}
FUSION_ENGINES = [("SV", "numpy"), ("DM", "numpy"), ("SV", "numba"), ("DM", "numba")]


def _add_brick_layers(program, n, layers, rng):
    for layer in range(layers):
        for qubit in range(n):
            program.add(ops.RX(float(rng.uniform(0, 2 * np.pi))), qubit)
        for qubit in range(n):
            program.add(ops.RZ(float(rng.uniform(0, 2 * np.pi))), qubit)
        for qubit in range(layer % 2, n - 1, 2):
            program.add(ops.CZ, (qubit, qubit + 1))
    return program


def _brick(n, layers, clbits=0):
    """RX and RZ on every qubit, then CZ on alternating pairs, per layer."""
    program = fq.Program(n, clbits)
    return _add_brick_layers(program, n, layers, np.random.default_rng(SEED))


def _qft(n):
    program = fq.Program(n)
    for j in range(n):
        program.add(ops.H, j)
        for k in range(j + 1, n):
            program.add(ops.CPhase(np.pi / 2 ** (k - j)), (k, j))
    for j in range(n // 2):
        program.add(ops.Swap, (j, n - 1 - j))
    return program


def _mixed(n, layers=3):
    """Asymmetric gates whose lowered targets descend.

    Lowering maps program qubit q to index n-1-q, so ``CX(q, q+1)`` lowers to
    descending target indices; a fused matrix must keep that order.
    """
    rng = np.random.default_rng(SEED)
    program = fq.Program(n)
    for _ in range(layers):
        for qubit in range(n):
            program.add(ops.RX(float(rng.uniform(0, 2 * np.pi))), qubit)
            program.add(ops.RZ(float(rng.uniform(0, 2 * np.pi))), qubit)
        for qubit in range(n - 1):
            program.add(ops.CX, (qubit, qubit + 1))
        for qubit in reversed(range(n)):
            program.add(ops.RY(float(rng.uniform(0, 2 * np.pi))), qubit)
    return program


def _qudits():
    """Exercise both basis orders of a qubit–qutrit product in one circuit."""
    rng = np.random.default_rng(SEED)
    left, right = fq.QuantumRegister(1), fq.QuantumRegister(1)
    qutrits = fq.QuantumRegister(2, dim=3)
    program = fq.Program([left, qutrits, right])
    for qutrit, qubit in zip(qutrits, (left[0], right[0]), strict=True):
        program.add(ops.SubspaceRX(float(rng.uniform(0, np.pi)), (0, 1)), qutrit)
        program.add(ops.SubspaceRY(float(rng.uniform(0, np.pi)), (1, 2)), qutrit)
        program.add(ops.RX(float(rng.uniform(0, np.pi))), qubit)
        program.add(ops.RY(float(rng.uniform(0, np.pi))), qubit)
    program.add(ops.Sum, (qutrits[0], qutrits[1]))
    return program


CIRCUITS = {
    "brick": lambda: _brick(5, 3),
    "qft": lambda: _qft(5),
    "mixed": lambda: _mixed(5),
    "qudits": _qudits,
}


def _engine_class(method, runtime):
    return type(Simulator(method=method, runtime=runtime)._engine)


def _force_limits(monkeypatch, method, runtime, limits=FORCED):
    """Declare ``limits`` and fusion support on the engine class."""
    engine_cls = _engine_class(method, runtime)
    capabilities = engine_cls._capabilities
    kernels = replace(capabilities.kernels, gate_fusion=limits, supports_fusion=True)
    monkeypatch.setattr(
        engine_cls, "_capabilities", replace(capabilities, kernels=kernels)
    )
    return engine_cls


def _record(monkeypatch, engine_cls):
    """Count gate passes and record the plans that ``engine_cls`` receives."""
    record = SimpleNamespace(
        calls=0, executed=[], prepared=[], workflows=[], dims=None, process_plans=[]
    )
    original_schedule = fusion.schedule
    original_execute = engine_cls.execute
    original_prepare = engine_cls.prepare_payload
    original_processes = base._run_shots_in_processes

    def counting_schedule(*args, **kwargs):
        record.calls += 1
        return original_schedule(*args, **kwargs)

    def recording_execute(engine, plan, **kwargs):
        record.executed.append(plan)
        return original_execute(engine, plan, **kwargs)

    def recording_prepare(engine, plan, **kwargs):
        record.prepared.append(plan)
        record.workflows.append(kwargs["policy"].workflow)
        record.dims = kwargs["system_dims"]
        return original_prepare(engine, plan, **kwargs)

    def recording_processes(factory, context, plan, policy, initial_state):
        record.process_plans.append(plan)
        return original_processes(factory, context, plan, policy, initial_state)

    monkeypatch.setattr(fusion, "schedule", counting_schedule)
    monkeypatch.setattr(engine_cls, "execute", recording_execute)
    monkeypatch.setattr(engine_cls, "prepare_payload", recording_prepare)
    monkeypatch.setattr(base, "_run_shots_in_processes", recording_processes)
    return record


def _final_state(program, method, runtime, *, fused):
    result = (
        Simulator(method=method, runtime=runtime)
        .run(
            program,
            shots=0,
            result_config=STATE_ONLY,
            execution_config={"fusion": fused},
        )
        .result()
    )
    return getattr(result, STATE_GETTERS[method])()


def _matrix_count(plan):
    return sum(isinstance(step, ApplyMatrixStep) for step in plan)


def _widest(plan, dims):
    return max(prod(dims[target] for target in step.target_indices) for step in plan)


def _same_steps(output, plan):
    return len(output) == len(plan) and all(a is b for a, b in zip(output, plan))


def _refuse(*_args, **_kwargs):
    raise AssertionError("the gate pass ran with fusion disabled")


@pytest.mark.parametrize(("method", "runtime"), FUSION_ENGINES)
def test_disabled_fusion_never_runs_the_gate_pass(monkeypatch, method, runtime):
    _force_limits(monkeypatch, method, runtime)
    monkeypatch.setattr(fusion, "schedule", _refuse)
    monkeypatch.setattr(fusion, "fuse_blocks", _refuse)

    state = _final_state(_brick(5, 3), method, runtime, fused=False)

    assert np.all(np.isfinite(state))


@pytest.mark.parametrize("circuit", sorted(CIRCUITS))
@pytest.mark.parametrize(("method", "runtime"), FUSION_ENGINES)
def test_fused_run_matches_unfused_run(monkeypatch, method, runtime, circuit):
    limits = FORCED_AWARE if runtime == "numba" else FORCED
    record = _record(monkeypatch, _force_limits(monkeypatch, method, runtime, limits))
    program = CIRCUITS[circuit]()

    reference = _final_state(program, method, runtime, fused=False)
    unfused = record.prepared.pop()
    state = _final_state(program, method, runtime, fused=True)
    fused = record.prepared.pop()

    # The policy is chosen before the gate pass; fusion must not move the run
    # off the Python workflow that receives the fused plan.
    assert record.workflows == ["python", "python"]
    assert _matrix_count(fused) < _matrix_count(unfused)
    # Width is bounded in physical dimensions; single gates may exceed it.
    assert _widest(fused, record.dims) <= max(
        limits.max_dim, _widest(unfused, record.dims)
    )
    assert np.allclose(state, reference, atol=1e-10)


def _mid_circuit_program():
    """A mid-circuit measurement makes every shot evolve on its own."""
    program = _brick(4, 2, clbits=5)
    program.measure(0, 4)
    _add_brick_layers(program, 4, 2, np.random.default_rng(3))
    program.measure(tuple(range(4)), tuple(range(4)))
    return program


@pytest.mark.parametrize("runtime", ["numpy", "numba"])
def test_process_shots_run_the_plan_fused_once_in_the_parent(monkeypatch, runtime):
    record = _record(monkeypatch, _force_limits(monkeypatch, "SV", runtime))

    def counts(fused):
        config = {"seed": 7, "shot_parallelism": "processes", "fusion": fused}
        return (
            Simulator("SV", runtime=runtime)
            .run(_mid_circuit_program(), shots=64, execution_config=config)
            .result()
            .get_counts()
        )

    reference = counts(False)
    unfused = record.process_plans.pop()
    fused_counts = counts(True)
    fused = record.process_plans.pop()

    assert record.calls == 1
    assert len(fused) < len(unfused)
    assert len(reference) > 1
    assert fused_counts == reference


@pytest.mark.parametrize("case", ["exact", "readout", "trajectory"])
def test_estimator_fuses_the_program_once_and_preserves_the_result(monkeypatch, case):
    record = _record(monkeypatch, _force_limits(monkeypatch, "SV", "numpy"))
    noise = NoiseModel()
    if case == "readout":
        # Force the full measurement tail, including the Y basis rotation.
        noise.add(ReadoutConfusion(np.array([[0.9, 0.2], [0.1, 0.8]])))
    elif case == "trajectory":
        noise.add(Depolarizing(p=0.01), operation=ops.RX)

    estimator = fq.Estimator(Simulator("SV", runtime="numpy", noise=noise))
    program = _brick(4, 2)
    observable = fq.Observable([("YIII", 1.0)])

    def estimate(fused):
        config = {"seed": 5, "fusion": fused, "shot_parallelism": "serial"}
        result = estimator.run(
            program,
            observable,
            shots=0 if case == "exact" else 64,
            execution_config=config,
        ).result()
        return result.get_expectation(), result.get_standard_error()

    reference = estimate(False)
    assert estimate(True) == pytest.approx(reference)
    # A measurement tail continued from the base state needs no second pass.
    assert record.calls == 1


def _occupancy_program():
    program = fq.Program(2, 1)
    program.add(ops.RX(np.pi), 0)
    program.add(ops.RX(np.pi), 1)
    program.measure(0, 0)
    return program


@pytest.mark.parametrize("simulator_cls", [AtomArraySimulator, Simulator])
def test_fusion_is_rejected_when_the_run_tracks_occupancy(simulator_cls):
    # A merged gate is skipped whole when one of its sites is empty, so fusion
    # would also drop the gate on the occupied site.
    simulator = simulator_cls(method="statevector", runtime="numpy")
    # Engine index 1 holds program qubit 0.
    initial = EvolutionState(classical=ClassicalState(occupied={1}))

    with pytest.raises(BackendValidationError, match="fusion=True.*occupancy"):
        simulator.run(
            _occupancy_program(),
            shots=4,
            initial_state=initial,
            execution_config={"fusion": True},
        )
    unfused = simulator.run(_occupancy_program(), shots=4, initial_state=initial)

    assert unfused.result().get_counts() == {"1": 4}


def test_atom_array_simulator_rejects_fusion_without_initial_occupancy():
    # The atom-array simulator tracks occupancy even when no site is filled.
    with pytest.raises(BackendValidationError, match="fusion=True.*occupancy"):
        AtomArraySimulator(runtime="numpy").run(
            _occupancy_program(), shots=4, execution_config={"fusion": True}
        )


@pytest.mark.parametrize("method", ["unitary", "superop"])
def test_operator_engines_keep_their_plan_with_fusion_enabled(monkeypatch, method):
    # Operator engines fuse their own payloads; a gate pass on top would
    # change the operator fusion they already perform.
    record = _record(monkeypatch, _engine_class(method, "numba"))

    Simulator(method=method, runtime="numba").run(
        _brick(5, 3),
        shots=0,
        result_config=STATE_ONLY,
        execution_config={"fusion": True},
    ).result()

    assert record.calls == 0
    (executed,) = record.executed
    (prepared,) = record.prepared
    assert _same_steps(prepared, executed)


@pytest.mark.parametrize("runtime", ["numpy", "numba"])
def test_sweep_binds_each_row_after_regrouping_fixed_gates(monkeypatch, runtime):
    limits = replace(FORCED, max_dim=2)
    record = _record(monkeypatch, _force_limits(monkeypatch, "SV", runtime, limits))
    theta = fq.Parameter("theta")
    program = fq.Program(2)
    program.add(ops.X, 0)
    program.add(ops.H, 1)
    program.add(ops.Z, 0)
    program.add(ops.H, 1)
    program.add(ops.RY(theta), 1)
    program.add(ops.S, 0)
    program.add(ops.X, 1)
    rows = (
        Simulator("SV", runtime=runtime)
        .run_sweep(program, {theta: [0.0, np.pi]}, execution_config={"fusion": True})
        .result()
    )

    # Keep both fixed products reusable and join RY with X across S.
    if runtime == "numpy":
        first, second = record.prepared
        assert len(first) == 3 and first[0] is second[0] and first[1] is second[1]
    np.testing.assert_allclose(rows[0].get_statevector(), [0, 0, 0, -1j], atol=1e-12)
    np.testing.assert_allclose(rows[1].get_statevector(), [0, 0, -1j, 0], atol=1e-12)


def test_compiled_sweep_combines_fixed_product_and_varying_phase(monkeypatch):
    # SX squared is a permutation. Its phase must still change in every row.
    _force_limits(monkeypatch, "SV", "numba", FORCED_AWARE)
    theta = fq.Parameter("theta")
    program = fq.Program(1)
    program.add(ops.SX, 0)
    program.add(ops.SX, 0)
    program.add(ops.Phase(theta), 0)
    backend = Simulator("SV", runtime="numba")
    angles = np.array([0.0, 0.7, -1.2])
    plan, _ = backend._prepare_program(program, parameter_values={theta: angles})
    assert schedule(plan, (2,), FORCED_AWARE, formula_max_dim=2) == ((0, 1, 2),)

    rows = backend.run_sweep(
        program, {theta: angles}, execution_config={"fusion": True}
    ).result()
    for row, angle in zip(rows, angles, strict=True):
        np.testing.assert_allclose(
            row.get_statevector(), [0, np.exp(1j * angle)], atol=1e-12
        )


def test_compiled_shot_sweep_updates_merged_and_conditioned_gates(monkeypatch):
    # A fixed prefix shifts the varying gates. Two angles then contribute
    # to one product, while the gate after measurement stays independent.
    limits = replace(FORCED, min_size=4 * 32, max_dim=2)
    _force_limits(monkeypatch, "SV", "numba", limits)
    theta = fq.Parameter("theta")
    phi = fq.Parameter("phi")
    program = fq.Program(2, 2)
    program.add(ops.H, 0)
    program.add(ops.H, 0)
    program.measure(0, 0)
    program.add(ops.RX(theta), 1)
    program.add(ops.X, 0)
    program.add(ops.RX(phi), 1)
    program.measure(1, 1)
    program.add(ops.RY(theta), 0, condition=(1, 1))
    program.measure(0, 0)
    values = {theta: [0.0, 0.0, np.pi], phi: [0.0, np.pi, 0.0]}
    rows = (
        Simulator("SV", runtime="numba")
        .run_sweep(
            program,
            values,
            shots=32,
            execution_config={"fusion": True, "seed": SEED, "max_workers": 2},
        )
        .result()
    )
    assert [row.get_counts() for row in rows] == [{"10": 32}, {"11": 32}, {"01": 32}]


# ---- default limits and the fusion switch -----------------------------------
# Single-evolution thresholds also apply to the total work of repeated
# evolutions sharing a product. Sampling a final state does not repeat it.


def test_numba_statevector_delays_widening_dense_gates_only():
    limits = Simulator("SV", runtime="numba")._engine.capabilities.kernels.gate_fusion
    plan = (_gate((0,), Key.RY), _gate((1,), Key.RY), _gate((0,), Key.RZ))
    assert schedule(plan, (2,) * 15, limits) is None
    assert _schedule(plan, (2,) * 16, limits) == ((0, 2), (1,))
    assert _schedule(plan, (2,) * 20, limits) == ((0, 2), (1,))
    assert _schedule(plan, (2,) * 21, limits) == ((0, 1), (2,))
    phases = (_gate((0,), Key.RZ), _gate((1,), Key.RZ))
    assert _schedule(phases, (2,) * 16, limits) == ((0, 1),)


@pytest.mark.parametrize(("method", "qubits"), [("SV", 16), ("DM", 8)])
def test_numpy_default_minimum_size_decides_fusion(monkeypatch, method, qubits):
    record = _record(monkeypatch, _engine_class(method, "numpy"))

    _final_state(_brick(qubits, 1), method, "numpy", fused=True)
    _final_state(_brick(qubits - 1, 1), method, "numpy", fused=True)
    at_size, below = record.prepared
    at_size_input, below_input = record.executed

    assert _matrix_count(at_size) < _matrix_count(at_size_input)
    # Without the size threshold the smaller plan would merge.
    assert len(schedule(below_input, (2,) * (qubits - 1), FORCED)) < len(below_input)
    assert _same_steps(below, below_input)


@pytest.mark.parametrize("method", ["SV", "DM"])
def test_numpy_state_engines_accept_enabling_fusion(method):
    result = (
        Simulator(method=method, runtime="numpy")
        .run(
            _brick(3, 1),
            shots=0,
            result_config=STATE_ONLY,
            execution_config={"fusion": True},
        )
        .result()
    )

    assert result.metadata["execution_config"]["fusion"] is True


@pytest.mark.parametrize("method", ["unitary", "superop"])
def test_numpy_operator_engines_reject_enabling_fusion(method):
    # These engines have neither operator fusion nor gate fusion limits, so
    # accepting the switch would promise a speedup that never happens.
    with pytest.raises(BackendValidationError, match="not supported.*matrix engine"):
        Simulator(method=method, runtime="numpy").run(
            _brick(3, 1), execution_config={"fusion": True}
        )


def test_numpy_fixed_photon_engine_declares_no_fusion():
    kernels = NumpyFixedPhotonEngine._capabilities.kernels

    assert kernels.gate_fusion is None
    assert kernels.supports_fusion is False
