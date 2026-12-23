"""Seeded draws and conditional replay in compiled statevector trajectories."""

from collections import Counter

import numpy as np
import pytest

import fatqat as fq
import fatqat.operations as ops
from fatqat.simulator import Simulator
from fatqat.simulator._engine.workflows.numba_workflow._rng import _trajectory_uniforms


@pytest.mark.parametrize(
    "seed, shots, draws",
    [(0, 17, 1), (7, 257, 13), (2**128 - 1, 5, 513), (2**128, 11, 7)],
)
def test_trajectory_draws_match_spawned_generators(seed, shots, draws):
    expected = np.concatenate(
        [
            np.random.default_rng(child).random(draws)
            for child in np.random.SeedSequence(seed).spawn(shots)
        ]
    )
    np.testing.assert_array_equal(_trajectory_uniforms(seed, shots, draws), expected)


def test_conditioned_reset_advances_only_the_executing_shots():
    program = fq.Program(1, 2)
    program.add(ops.H, 0)
    program.measure(0, 0)
    program.add(ops.Reset, 0, condition=(0, 1))
    program.add(ops.H, 0)
    program.measure(0, 1)

    seed, shots = 2**64 + 17, 137
    expected = Counter()
    for child in np.random.SeedSequence(seed).spawn(shots):
        rng = np.random.default_rng(child)
        first = int(rng.random() >= 0.5)
        if first:
            rng.random()  # Even a deterministic reset samples its branch.
        second = int(rng.random() >= 0.5)
        expected[f"{first}{second}"] += 1

    backend = Simulator("SV", runtime="numba")
    for workers in (1, 2):
        result = backend.run(
            program,
            shots=shots,
            execution_config={"seed": seed, "max_workers": workers},
        ).result()
        assert result.get_counts() == expected
