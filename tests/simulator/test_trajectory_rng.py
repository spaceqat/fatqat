"""Seed compatibility for compiled statevector trajectories."""

import numpy as np
import pytest

import fatqat as fq
import fatqat.operations as ops
from fatqat.simulator import Simulator
from fatqat.simulator._engine.workflows.numba_workflow._rng import _trajectory_uniforms


@pytest.mark.parametrize("seed", [0, 2**128 - 1, 2**128])
def test_trajectory_draws_match_spawned_generators(seed):
    # Counts can hide changes in low bits. Check both sides of the seed-width limit.
    shots, draws = 17, 513
    expected = np.concatenate(
        [
            np.random.default_rng(child).random(draws)
            for child in np.random.SeedSequence(seed).spawn(shots)
        ]
    )
    np.testing.assert_array_equal(_trajectory_uniforms(seed, shots, draws), expected)


def test_seeded_measurement_of_a_wide_sparse_state():
    program = fq.Program(18, 3)
    program.measure((0, 8, 17), (0, 1, 2))
    program.add(ops.Reset, 0)
    # Neighboring inputs, a long zero interval and a final isolated amplitude.
    state = np.zeros(1 << 18, dtype=complex)
    state[[0, 511, 512, (1 << 17) + 7]] = 0.5

    def counts(runtime, **config):
        return (
            Simulator("SV", runtime=runtime)
            .run(
                program,
                initial_state=state,
                shots=16,
                execution_config={"seed": 11, "max_workers": 1, **config},
            )
            .result()
            .get_counts()
        )

    expected = counts("numpy")
    assert counts("numba") == counts("numba", shot_parallelism="serial") == expected


def test_seeded_damping_after_conditional_reset():
    program = fq.Program(3, 5)
    # Move off the all-zero basis before creating a superposition.
    program.add(ops.X, 2)
    program.add(ops.CX, (2, 1))
    program.add(ops.H, 0)
    program.measure(0, 0)
    program.measure(0, 1)  # A known outcome still consumes its draw.
    program.add(ops.Reset, 0, condition=(0, 1))
    for target, angle in enumerate((0.5, 1.1, 2.0)):
        program.add(ops.RY(angle), target)
    program.measure((0, 1, 2), (2, 3, 4))
    noise = fq.NoiseModel()
    noise.add(fq.noise.AmplitudeDamping(p=0.5), operation=ops.RY)

    def counts(runtime, workers, **options):
        backend = Simulator("SV", runtime=runtime, noise=noise)
        config = {"seed": 2**64 + 17, "max_workers": workers, **options}
        return (
            backend.run(program, shots=257, execution_config=config)
            .result()
            .get_counts()
        )

    # Only shots taking the reset consume its draw. Different angles expose a
    # damping branch applied at the wrong stride.
    expected = counts("numpy", 1)
    assert counts("numba", 1) == counts("numba", 2) == expected
    assert counts("numba", 1, shot_parallelism="serial") == expected
