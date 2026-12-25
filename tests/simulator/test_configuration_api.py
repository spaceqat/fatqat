"""Public configuration boundaries for simulator backends."""

from dataclasses import dataclass

import numpy as np
import pytest

import fatqat as fq
import fatqat.operations as ops
from fatqat.simulator import SCQubitSimulator, Simulator
from fatqat.simulator._execution_contract import (
    _SimulationConfig,
    _SimulatorResultConfig,
)
from fatqat.errors import BackendValidationError
from fatqat.result import Result


@dataclass(frozen=True)
class _ExtendedResultConfig(_SimulatorResultConfig):
    hardware_trace: bool | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.hardware_trace is not None and type(self.hardware_trace) is not bool:
            raise BackendValidationError(
                f"hardware_trace must be bool or None, got {self.hardware_trace!r}"
            )


@dataclass(frozen=True)
class _ExtendedSimulationConfig(_SimulationConfig):
    maximum_walkers: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.maximum_walkers is not None and (
            type(self.maximum_walkers) is not int or self.maximum_walkers < 1
        ):
            raise BackendValidationError(
                "maximum_walkers must be a positive int or None"
            )


class _ExtendedResultBackend(Simulator):
    _result_config_cls = _ExtendedResultConfig
    _execution_config_cls = _ExtendedSimulationConfig

    def _prepare_run(self, execution, *, shots, result_config):
        config, context = super()._prepare_run(
            execution, shots=shots, result_config=result_config
        )
        if config.hardware_trace and execution.simulation.maximum_walkers is None:
            raise BackendValidationError("hardware_trace requires maximum_walkers")
        return config, context

    def _additional_result_data(self, *, config, simulation, raw):
        if config.hardware_trace:
            return {"hardware_trace": {"maximum_walkers": simulation.maximum_walkers}}
        return {}


class _FailingAssemblyBackend(Simulator):
    def _additional_result_data(self, *, config, simulation, raw):
        raise RuntimeError("result assembly failed")


def _measured_superposition() -> fq.Program:
    program = fq.Program(1, 1)
    program.add(ops.SX, 0)
    program.measure(0, 0)
    return program


def test_simulation_and_result_configuration_are_separate():
    result = (
        Simulator(method="statevector", runtime="numpy")
        .run(
            _measured_superposition(),
            shots=1,
            execution_config={
                "seed": 4,
                "shot_parallelism": "serial",
                "kernel_parallelism": "serial",
            },
            result_config={"counts": True, "final_state": True},
        )
        .result()
    )

    assert result.get_counts()
    assert np.allclose(np.sum(np.abs(result.get_statevector()) ** 2), 1)
    assert result.metadata["result_config"] == {
        "counts": True,
        "final_state": True,
        "final_classical_state": False,
    }
    assert result.metadata["execution_config"] == {
        "seed": 4,
        "shot_parallelism": "serial",
        "kernel_parallelism": "serial",
        "max_workers": None,
        "fusion": False,
        "error_handling": "raise",
    }


def test_final_state_uses_the_selected_method_and_hardware_backends_expose_it():
    result = (
        SCQubitSimulator(method="density_matrix")
        .run(
            _measured_superposition(),
            shots=1,
            result_config={"counts": True, "final_state": True},
        )
        .result()
    )

    assert result.get_density_matrix().shape == (2, 2)


def test_backend_result_schema_controls_accepted_configuration_keys():
    program = _measured_superposition()

    with pytest.raises(BackendValidationError, match="does not support result_config"):
        Simulator().run(program, result_config={"hardware_trace": True})

    # The extended backend receives both declared fields and exposes its
    # requested artifact through the common Result interface.
    backend = _ExtendedResultBackend()
    result = backend.run(
        program,
        execution_config={"maximum_walkers": 32},
        result_config={"hardware_trace": True},
    ).result()
    assert result.get_data("hardware_trace") == {"maximum_walkers": 32}
    assert result.metadata["execution_config"]["maximum_walkers"] == 32
    assert result.metadata["result_config"]["hardware_trace"] is True

    with pytest.raises(BackendValidationError, match="requires maximum_walkers"):
        backend.run(program, result_config={"hardware_trace": True})

    with pytest.raises(BackendValidationError, match="hardware_trace must be bool"):
        backend.run(program, result_config={"hardware_trace": "yes"})


def test_request_validation_precedes_backend_specific_config_validation():
    with pytest.raises(BackendValidationError, match="counts require shots > 0"):
        _ExtendedResultBackend().run(
            _measured_superposition(),
            shots=0,
            result_config={"hardware_trace": True},
        )


@pytest.mark.parametrize("mode", ["raise", "capture"])
def test_result_assembly_error_handling(mode):
    backend = _FailingAssemblyBackend()
    if mode == "capture":
        job = backend.run(fq.Program(1), execution_config={"error_handling": mode})
        with pytest.raises(RuntimeError, match="result assembly failed"):
            job.result()
    else:
        with pytest.raises(RuntimeError, match="result assembly failed"):
            backend.run(fq.Program(1), execution_config={"error_handling": mode})


@pytest.mark.parametrize(
    "name",
    ["counts", "final_state", "statevector", "density_matrix", "fixed_photon_state"],
)
def test_result_rejects_reserved_backend_artifact_names(name):
    with pytest.raises(BackendValidationError, match="reserved field"):
        Result(data={name: object()})


@pytest.mark.parametrize(
    ("argument", "config", "match"),
    [
        ("execution_config", {"threads": 4}, "does not support execution_config"),
        (
            "execution_config",
            {"maximum_walkers": 4},
            "does not support execution_config",
        ),
        ("execution_config", {"max_workers": 0}, "max_workers must be"),
        ("result_config", {"statevector": True}, "does not support result_config"),
        ("result_config", {"unknown": True, 3: True}, "does not support result_config"),
        ("result_config", {"final_state": "yes"}, "final_state must be bool"),
    ],
)
def test_invalid_configuration_fails_directly(argument, config, match):
    kwargs = {argument: config}

    with pytest.raises(BackendValidationError, match=match):
        Simulator().run(_measured_superposition(), **kwargs)


def test_simulator_result_shot_validation_preserves_exact_messages():
    program = _measured_superposition()

    with pytest.raises(BackendValidationError) as exc:
        Simulator("SV").run(program, shots=1.5)
    assert str(exc.value) == (
        "shots must be an int when requested results depend on it, got 1.5"
    )

    with pytest.raises(BackendValidationError) as exc:
        Simulator("SV").run(program, shots=0)
    assert str(exc.value) == "counts require shots > 0, got shots=0"

    with pytest.raises(BackendValidationError) as exc:
        Simulator("SV").run(program, shots=2, result_config={"final_state": True})
    assert str(exc.value) == (
        "statevector with measurement, reset, or channel noise is only supported "
        "for shots == 1"
    )


# --- public method accessor --------------------------------------------------


@pytest.mark.parametrize(
    "argument, expected",
    [
        ("SV", "statevector"),
        ("statevector", "statevector"),
        ("DM", "density_matrix"),
        ("density_matrix", "density_matrix"),
        ("unitary", "unitary"),
        ("superop", "superop"),
    ],
)
def test_method_reports_the_canonical_name(argument, expected):
    # The alias is normalized away, so a caller matching on this value never
    # has to know which spelling the backend was built with.
    assert fq.simulator.Simulator(method=argument).method == expected


def test_method_matches_the_metadata_of_a_run():
    # One string for both the precondition check and the result: a caller that
    # branches on backend.method can read the same value back off the result.
    program = fq.Program(1)
    program.add(ops.H, 0)

    for argument in ("SV", "DM"):
        backend = fq.simulator.Simulator(method=argument)
        result = backend.run(
            program, shots=0, result_config={"counts": False, "final_state": True}
        ).result()

        assert backend.method == result.metadata["method"]
        assert backend.method in result.available_data


def test_method_is_read_only():
    backend = fq.simulator.Simulator(method="SV")

    with pytest.raises(AttributeError):
        backend.method = "density_matrix"


def test_method_does_not_require_a_run():
    # The whole point: it is a precondition, answerable before any evolution.
    assert fq.simulator.Simulator(method="unitary").method == "unitary"


_THETA = fq.Parameter("theta")
_OBSERVABLE = fq.Observable([("Z", 1.0)])


def _bound_program():
    program = fq.Program(1)
    program.add(ops.RX(0.1), 0)
    return program


def _template_program():
    program = fq.Program(1)
    program.add(ops.RX(_THETA), 0)
    return program


_CONFIG_ENTRY_POINTS = {
    "run": lambda **config: Simulator("SV").run(_bound_program(), **config),
    "run_sweep": lambda **config: Simulator("SV").run_sweep(
        _template_program(), {_THETA: [0.1]}, **config
    ),
    "estimator_run": lambda **config: fq.Estimator(Simulator("SV")).run(
        _bound_program(), _OBSERVABLE, **config
    ),
    "estimator_run_sweep": lambda **config: fq.Estimator(Simulator("SV")).run_sweep(
        _template_program(), _OBSERVABLE, {_THETA: [0.1]}, **config
    ),
}


@pytest.mark.parametrize(
    "entry_point", _CONFIG_ENTRY_POINTS.values(), ids=_CONFIG_ENTRY_POINTS
)
def test_deprecated_simulation_config_forwards_with_a_warning(entry_point):
    with (
        pytest.warns(DeprecationWarning, match="use execution_config"),
        pytest.raises(
            BackendValidationError, match="does not support execution_config"
        ),
    ):
        entry_point(simulation_config={"unknown": 1})


@pytest.mark.parametrize(
    "entry_point", _CONFIG_ENTRY_POINTS.values(), ids=_CONFIG_ENTRY_POINTS
)
def test_execution_config_and_its_deprecated_alias_are_exclusive(entry_point):
    with pytest.raises(TypeError, match="not both"):
        entry_point(execution_config={}, simulation_config={})


@pytest.mark.filterwarnings("error:simulation_config:DeprecationWarning")
@pytest.mark.parametrize(
    "entry_point", _CONFIG_ENTRY_POINTS.values(), ids=_CONFIG_ENTRY_POINTS
)
def test_execution_config_does_not_warn(entry_point):
    assert entry_point(execution_config={"seed": 3}).status == "DONE"


def test_sweep_metadata_keeps_rows_and_deprecated_settings_independent():
    first, second = (
        Simulator("SV")
        .run_sweep(
            _template_program(), {_THETA: [0.1, 0.2]}, execution_config={"seed": 3}
        )
        .result()
    )
    metadata = first.metadata
    assert metadata["simulation_config"] == metadata["execution_config"]
    metadata["execution_config"]["seed"] = 4
    metadata["result_config"]["final_state"] = False
    metadata["state_axes"][0].clear()

    assert metadata["simulation_config"]["seed"] == 3
    assert second.metadata["execution_config"]["seed"] == 3
    assert second.metadata["result_config"]["final_state"]
    assert second.metadata["state_axes"][0]
