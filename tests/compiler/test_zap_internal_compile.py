import json
import math
import random
from itertools import combinations
from pathlib import Path

import pytest

from fatqat.compiler.algorithms import (
    compile_interactions as exported_compile_interactions,
)
from fatqat.compiler.algorithms.zap import (
    ZapInteraction,
    compile_interactions,
    load_architecture,
)
from fatqat.compiler.algorithms.zap.router import Router, _choose_parking_columns

GOLDEN_PATH = Path(__file__).with_name("fixtures") / "zap_golden_trace.json"
INTERACTIONS = (
    ZapInteraction("g0", (0,)),
    ZapInteraction("g1", (0, 1)),
    ZapInteraction("g2", (2,)),
    ZapInteraction("g3", (1, 2)),
)


def _small_architecture():
    return {
        "operation_duration": {"1qGate": 1, "2qGate": 1, "atom_transfer": 1},
        "routing": {"parking_dist": 1},
        "storage_zones": [
            {
                "slms": [
                    {
                        "location": [0, 0],
                        "site_seperation": [6, 6],
                        "r": 1,
                        "c": 3,
                    }
                ]
            }
        ],
        "entanglement_zones": [
            {
                "slms": [
                    {
                        "location": [0, 12],
                        "site_seperation": [3, 6],
                        "r": 1,
                        "c": 2,
                    }
                ]
            }
        ],
    }


def test_internal_compile_matches_frozen_companion_trace():
    architecture = load_architecture("default")
    actual = compile_interactions(INTERACTIONS, architecture, atom_count=3)
    expected = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    assert actual.atom_count == expected["atom_count"]
    assert json.loads(json.dumps(actual.instructions)) == expected["instructions"]
    two_qubit_gates = [
        gate
        for instruction in actual.instructions
        if instruction.get("type") == "2qGate"
        for gate in instruction["gates"]
    ]
    assert two_qubit_gates
    assert all(type(gate) is tuple for gate in two_qubit_gates)
    assert exported_compile_interactions is compile_interactions


def test_internal_compile_has_no_file_or_console_side_effects(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)

    trace = compile_interactions(
        (ZapInteraction("na.0", (0, 1)),),
        _small_architecture(),
        atom_count=2,
    )

    assert trace.atom_count == 2
    assert not (tmp_path / "results").exists()
    assert capsys.readouterr() == ("", "")


def test_internal_compile_initializes_idle_atoms():
    trace = compile_interactions(
        (ZapInteraction("na.0", (0, 1)),),
        _small_architecture(),
        atom_count=3,
    )

    assert [location["id"] for location in trace.instructions[0]["locs"]] == [0, 1, 2]


def test_internal_compile_rejects_more_atoms_than_storage_traps():
    with pytest.raises(ValueError, match="3 atoms.*2 storage traps"):
        compile_interactions(
            (ZapInteraction("na.0", (0, 1)),),
            {
                **_small_architecture(),
                "storage_zones": [
                    {
                        "slms": [
                            {
                                "location": [0, 0],
                                "site_seperation": [6, 6],
                                "r": 1,
                                "c": 2,
                            }
                        ]
                    }
                ],
            },
            atom_count=3,
        )


def test_internal_compile_normalizes_integral_float_initial_mapping():
    trace = compile_interactions(
        (ZapInteraction("na.0", (0, 1)),),
        _small_architecture(),
        atom_count=2,
        initial_mapping=((0.0, 0.0), (6.0, 0.0)),
    )

    coordinates = [
        coordinate
        for location in trace.instructions[0]["locs"]
        for coordinate in (location["x"], location["y"])
    ]
    assert coordinates == [0, 0, 6, 0]
    assert all(type(coordinate) is int for coordinate in coordinates)


@pytest.mark.parametrize(
    "invalid_coordinate",
    (True, 0.5, float("nan"), float("inf")),
    ids=("bool", "fractional", "nan", "infinity"),
)
def test_internal_compile_rejects_non_integer_initial_mapping_coordinates(
    invalid_coordinate,
):
    with pytest.raises(
        ValueError, match="initial_mapping coordinates must be finite integers"
    ):
        compile_interactions(
            (ZapInteraction("na.0", (0, 1)),),
            _small_architecture(),
            atom_count=2,
            initial_mapping=((invalid_coordinate, 0), (6, 0)),
        )


@pytest.mark.parametrize("atom_count", (0, True))
def test_internal_compile_rejects_non_positive_exact_integer_atom_count(atom_count):
    with pytest.raises(ValueError, match="atom_count"):
        compile_interactions((), _small_architecture(), atom_count=atom_count)


def test_internal_compile_rejects_an_atom_outside_the_declared_count():
    with pytest.raises(ValueError, match="outside atom_count"):
        compile_interactions(
            (ZapInteraction("na.0", (0, 2)),),
            _small_architecture(),
            atom_count=2,
        )


def test_internal_compile_rejects_unsupported_scheduling_strategy():
    with pytest.raises(ValueError, match="only asap_joint"):
        compile_interactions(
            (),
            _small_architecture(),
            atom_count=1,
            scheduling_strategy="asap_separate",
        )


def test_internal_compile_rejects_duplicate_operation_ids():
    with pytest.raises(ValueError, match="operation_id values must be unique"):
        compile_interactions(
            (ZapInteraction("na.0", (0,)), ZapInteraction("na.0", (1,))),
            _small_architecture(),
            atom_count=2,
        )


def test_internal_compile_is_deterministic_across_two_calls():
    architecture = load_architecture("default")

    first = compile_interactions(INTERACTIONS, architecture, atom_count=3)
    second = compile_interactions(INTERACTIONS, architecture, atom_count=3)

    assert first == second


@pytest.mark.parametrize("atom_count", (20, 50))
def test_internal_compile_handles_large_disjoint_cz_layers(atom_count):
    interactions = tuple(
        ZapInteraction(f"cz.{first // 2}", (first, first + 1))
        for first in range(0, atom_count, 2)
    )

    trace = compile_interactions(
        interactions,
        load_architecture("default"),
        atom_count=atom_count,
    )

    operation_ids = [
        operation_id
        for instruction in trace.instructions
        for operation_id in instruction.get("operation_ids", ())
    ]
    assert trace.atom_count == atom_count
    assert operation_ids == [interaction.operation_id for interaction in interactions]


@pytest.mark.parametrize(
    "parking_dist",
    (0, -1, False, float("nan"), float("inf"), 0.5, 1e-30),
    ids=("zero", "negative", "bool", "nan", "infinity", "fractional", "tiny"),
)
def test_internal_compile_rejects_invalid_parking_dist(parking_dist):
    architecture = _small_architecture()
    architecture["routing"] = {"parking_dist": parking_dist}

    with pytest.raises(ValueError, match="parking_dist"):
        compile_interactions(
            (ZapInteraction("na.0", (0, 1)),),
            architecture,
            atom_count=2,
        )


def test_choose_parking_columns_expands_tight_columns_without_collisions():
    for xs, blocked in (
        ([0, 1, 2], {1}),
        ([0, 1, 2], {0, 1, 2}),
        ([0, 2, 3, 5], {2, 3}),
    ):
        for dist in (1, 2):
            mapping = _choose_parking_columns(xs, blocked, dist)
            assert mapping is not None
            shifted = [mapping.get(x, x) for x in xs]
            assert shifted == sorted(set(shifted))
            assert all(x not in blocked for x in shifted)
            assert all(shifted_x != x for x, shifted_x in mapping.items())
            assert all(type(x) is int for x in shifted)


def _assert_aod_compatible(inst):
    vectors = [
        (loc["x_begin"], loc["x_end"], loc["y_begin"], loc["y_end"])
        for loc in inst["locs"]
    ]
    for vec_a, vec_b in combinations(vectors, 2):
        assert Router.compatible_2D(None, vec_a, vec_b)


def _assert_clean_parking_trace(trace):
    positions = {}
    active = set()
    for inst in trace.instructions:
        kind = inst["type"]
        if kind == "Init":
            positions = {loc["id"]: (loc["x"], loc["y"]) for loc in inst["locs"]}
            assert len(set(positions.values())) == len(positions)
            continue
        if kind == "Activate":
            for atom in inst["qs"]:
                assert atom not in active
                active.add(atom)
            active_xs = [positions[atom][0] for atom in active]
            active_ys = [positions[atom][1] for atom in active]
            for atom, (sx, sy) in positions.items():
                if atom in active:
                    continue
                on_active_x = any(abs(sx - ax) <= 1e-9 for ax in active_xs)
                on_active_y = any(abs(sy - ay) <= 1e-9 for ay in active_ys)
                assert not (on_active_x and on_active_y)
            continue
        if kind == "Deactivate":
            for atom in inst["qs"]:
                active.discard(atom)
            continue
        if kind not in ("Park", "BigMove"):
            continue
        _assert_aod_compatible(inst)
        stationary = [
            point for atom, point in positions.items() if atom not in inst["qs"]
        ]
        if kind == "Park":
            assert all(loc["movement"] > 0 for loc in inst["locs"])
        for loc in inst["locs"]:
            assert loc["id"] in active
            start = (loc["x_begin"], loc["y_begin"])
            end = (loc["x_end"], loc["y_end"])
            assert positions[loc["id"]] == start
            distance = math.dist(start, end)
            assert not any(
                math.isclose(
                    math.dist(start, point) + math.dist(point, end),
                    distance,
                    abs_tol=1e-9,
                    rel_tol=0,
                )
                for point in stationary
            )
            positions[loc["id"]] = end
        assert len(set(positions.values())) == len(positions)
    assert not active


def _compile_single_cz(initial_mapping, gate_sites, *, parking_dist=1):
    def single_site(site):
        return {"location": list(site), "site_seperation": [1, 1], "r": 1, "c": 1}

    architecture = {
        "routing": {"parking_dist": parking_dist},
        "storage_zones": [{"slms": [single_site(site) for site in initial_mapping]}],
        "entanglement_zones": [{"slms": [single_site(site) for site in gate_sites]}],
    }
    return compile_interactions(
        (ZapInteraction("cz", (0, 1)),),
        architecture,
        atom_count=len(initial_mapping),
        initial_mapping=initial_mapping,
    )


@pytest.mark.parametrize(
    ("initial_mapping", "gate_sites"),
    (
        (((0, 0), (4, 1), (0, 1), (1, 2), (2, 0)), ((1, 8), (4, 9))),
        (((0, 0), (4, 1), (0, 1), (1, 0), (-1, 1)), ((3, 30), (6, 33))),
        (((0, 0), (3, 7), (0, 3), (-1, 0), (1, 0)), ((0, 6), (3, 7))),
        (((0, 0), (4, 1), (1, 3)), ((4.1, 12.3), (8.1, 12.3))),
    ),
    ids=(
        "occupied-detour-end",
        "occupied-horizontal-segment",
        "blocked-nearby-detours",
        "floating-point-collinear-obstacle",
    ),
)
def test_internal_compile_routes_around_stationary_atoms(initial_mapping, gate_sites):
    trace = _compile_single_cz(initial_mapping, gate_sites)

    _assert_clean_parking_trace(trace)
    (gate,) = (inst for inst in trace.instructions if inst["type"] == "2qGate")
    assert [(loc["x"], loc["y"]) for loc in gate["locs"]] == list(gate_sites)


def test_internal_compile_avoids_unintended_activation_with_float_coords():
    # Two storage rows share x = 0.3 vs 0.1 + 0.2 within collision tolerance.
    arch = load_architecture("default")
    arch["storage_zones"][0]["slms"] = [
        {
            "location": [x, y],
            "site_seperation": [6, 6],
            "r": 1,
            "c": 2,
        }
        for x, y in [(0.3, 0), (0.1 + 0.2, 6)]
    ]
    trace = compile_interactions(
        (ZapInteraction("a", (3, 2)), ZapInteraction("b", (1, 0))),
        arch,
        atom_count=4,
    )
    _assert_clean_parking_trace(trace)

    # Directly exercise parking when a stationary atom sits on a floating-point
    # column (3 * 2.1 vs 6.3) or row (0.1 + 0.2 vs 0.3) AOD intersection.
    column_arch = load_architecture("default")
    column_arch["storage_zones"][0]["slms"] = [
        {"location": [0.3, 0], "site_seperation": [6, 6], "r": 1, "c": 1},
        {"location": [3 * 2.1, 0], "site_seperation": [6, 6], "r": 1, "c": 2},
        {"location": [0.3, 6], "site_seperation": [6, 6], "r": 1, "c": 3},
    ]
    column_arch["entanglement_zones"][0]["slms"] = [
        {"location": [0, 52], "site_seperation": [4, 6], "r": 2, "c": 2},
    ]
    column_trace = compile_interactions(
        (ZapInteraction("a", (2, 3)), ZapInteraction("b", (0, 1))),
        column_arch,
        atom_count=6,
    )
    _assert_clean_parking_trace(column_trace)
    assert any(inst["type"] == "Park" for inst in column_trace.instructions)

    row_arch = load_architecture("default")
    row_arch["storage_zones"][0]["slms"] = [
        {"location": [0, 0.3], "site_seperation": [6, 6], "r": 2, "c": 1},
        {"location": [6, 0.1 + 0.2], "site_seperation": [6, 6], "r": 2, "c": 1},
        {"location": [12, 0.1 + 0.2], "site_seperation": [6, 6], "r": 2, "c": 1},
    ]
    row_arch["entanglement_zones"][0]["slms"] = [
        {"location": [0, 52], "site_seperation": [4, 6], "r": 2, "c": 2},
    ]
    row_trace = compile_interactions(
        (ZapInteraction("a", (4, 5)), ZapInteraction("b", (0, 1))),
        row_arch,
        atom_count=6,
    )
    _assert_clean_parking_trace(row_trace)
    assert any(inst["type"] == "Park" for inst in row_trace.instructions)


def test_internal_compile_normalizes_integral_float_parking_dist():
    initial_mapping = ((6, 0), (10, 1), (6, 1))
    gate_sites = ((5, 30), (8, 33))

    trace = _compile_single_cz(initial_mapping, gate_sites, parking_dist=1.0)

    assert trace == _compile_single_cz(initial_mapping, gate_sites, parking_dist=1)
    parked_columns = [
        loc["x_end"]
        for inst in trace.instructions
        if inst["type"] == "Park"
        for loc in inst["locs"]
    ]
    assert parked_columns and all(type(x) is int for x in parked_columns)


@pytest.mark.parametrize(
    ("arch_name", "atom_count", "seed"),
    (
        ("default", 20, None),
        ("default", 40, 0),
        ("scale_to_100", 80, 4),
    ),
)
def test_internal_compile_avoids_parking_collisions_and_aod_column_splits(
    arch_name, atom_count, seed
):
    architecture = load_architecture(arch_name)
    if seed is None:
        interactions = tuple(
            ZapInteraction(f"cz.{first // 2}", (first, first + 1))
            for first in range(0, atom_count, 2)
        )
    else:
        rng = random.Random(seed)
        interactions = tuple(
            ZapInteraction(f"g{idx}", tuple(rng.sample(range(atom_count), 2)))
            for idx in range(atom_count * 2)
        )

    trace = compile_interactions(interactions, architecture, atom_count=atom_count)
    _assert_clean_parking_trace(trace)
