"""The shared pulse backend prepares every run fact exactly once."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from qutip import Qobj

import fatqat as fq
import fatqat.operations as ops
from fatqat._pulse_values import PulseControl
from fatqat.emulator._core.backend import _PulseBackend
from fatqat.emulator._core.engine import PulseEngine
from fatqat.emulator._core.lindblad import (
    ResolvedLindbladTerm,
    _lindblad_noise_rejection_reasons,
)
from fatqat.emulator._core.outcome import (
    _PulseExecutionSummary,
    _PulseShotOutcome,
)
from fatqat.emulator._core.planning import _PreparedPulseProgram
from fatqat.emulator._core.pulse import (
    PhaseShift,
    PulseDefinition,
    PulseImplementationMap,
)
from fatqat.emulator._core.target import (
    _ControlAddress,
    _ControlBinding,
    _FrameAddress,
    _GateBinding,
    _TargetClaim,
)
from fatqat.errors import BackendExecutionError, BackendValidationError
from fatqat.job import Job
from fatqat.noise import (
    AmplitudeDamping,
    NoiseModel,
    PauliChannel,
)
from fatqat.noise.lindblad import (
    LindbladImplementationMap,
    amplitude_damping_lindblad_rule,
)
from fatqat.resource_layout import ResourceLayout
from fatqat.emulator import SampledWaveform


class _CountingNoiseModel(NoiseModel):
    def __init__(self):
        super().__init__()
        self.selector_validations = 0
        self.operation_selections = 0
        self.background_selections = 0

    def _validate_for(self, program, legal_device_operands):
        self.selector_validations += 1
        return super()._validate_for(program, legal_device_operands)

    def _noise_for_occurrence(self, operation, targets, resource_layout):
        self.operation_selections += 1
        return super()._noise_for_occurrence(operation, targets, resource_layout)

    def _background_noise_for(self, target, device_label):
        self.background_selections += 1
        return super()._background_noise_for(target, device_label)

    def _copy(self):
        copied = type(self)()
        copied._noise_registrations = self._noise_registrations.copy()
        copied._readout_registrations = self._readout_registrations.copy()
        return copied


class _NoMatchNoiseModel(_CountingNoiseModel):
    def _background_noise_for(self, target, device_label):
        del target, device_label
        self.background_selections += 1
        return ()


class _FakeModel:
    @staticmethod
    def drive(label):
        return _ControlAddress("fake", "drive", (label,))

    @staticmethod
    def frame(label):
        return _FrameAddress("fake", (label,))


class _CountingTarget:
    local_dimension = 2

    def __init__(self, device_labels=("q0", "q1", "q2")):
        self.model = _FakeModel()
        self.device_labels = tuple(device_labels)
        self.hilbert_dimension = 2 ** len(self.device_labels)
        owner = object()
        self._claims = tuple(
            _TargetClaim(owner, "site", ordinal)
            for ordinal in range(len(self.device_labels))
        )
        self.bind_program_calls = 0
        self.bind_control_calls = 0
        self.bind_frame_calls = 0
        self.bind_gate_operands_calls = 0
        self.bound_controls = []
        self.validate_control_calls = 0

    def bind_program(self, program):
        self.bind_program_calls += 1
        refs = tuple(
            register[index]
            for register in program.quantum_registers
            for index in range(register.size)
        )
        if len(refs) > len(self.device_labels):
            raise BackendValidationError("program exceeds fake target")
        return ResourceLayout(
            {ref: self.device_labels[ordinal] for ordinal, ref in enumerate(refs)}
        )

    def bind_control(self, reference):
        self.bind_control_calls += 1
        if not isinstance(reference, _ControlAddress) or reference.family != "fake":
            raise BackendValidationError("foreign fake control")
        try:
            ordinal = self.device_labels.index(reference.operands[0])
        except (ValueError, IndexError):
            raise BackendValidationError("unknown fake target") from None
        binding = _ControlBinding(
            reference.kind,
            (self.device_labels[ordinal],),
            (self._claims[ordinal],),
        )
        self.bound_controls.append(binding)
        return binding

    def bind_frame(self, reference):
        self.bind_frame_calls += 1
        if not isinstance(reference, _FrameAddress) or reference.family != "fake":
            raise BackendValidationError("foreign fake frame")
        ordinal = self.device_labels.index(reference.operands[0])
        return _GateBinding(
            (self._claims[ordinal],),
            (self.device_labels[ordinal],),
        )

    def validate_pulse_controls(self, controls, bindings, block_duration):
        del block_duration
        self.validate_control_calls += 1
        assert len(controls) == len(bindings)

    def reported_digit_map(self, device_label):
        self.device_labels.index(device_label)
        return (0, 1)

    def bind_gate_operands(self, device_operands):
        self.bind_gate_operands_calls += 1
        ordinals = tuple(self.device_labels.index(value) for value in device_operands)
        return _GateBinding(
            tuple(self._claims[ordinal] for ordinal in ordinals),
            tuple(device_operands),
        )


class _TemplateRunner:
    def __init__(self, target, execution_mode, retain_final_state):
        self._target = target
        self._execution_mode = execution_mode
        self._retain_final_state = retain_final_state

    def initial_state(self):
        if self._execution_mode == "density_matrix":
            value = np.zeros(
                (self._target.hilbert_dimension,) * 2,
                dtype=complex,
            )
            value[0, 0] = 1.0
            return Qobj(value)
        value = np.zeros(self._target.hilbert_dimension, dtype=complex)
        value[0] = 1.0
        return Qobj(value)

    @staticmethod
    def copy_state(state):
        return state.copy()

    @staticmethod
    def evolve(run, context, enabled):
        del run, context, enabled

    def propagator(self, run, *, apply_final_frame=True):
        del run, apply_final_frame
        return self.identity_operator()

    def identity_operator(self):
        return Qobj(np.eye(self._target.hilbert_dimension))

    @staticmethod
    def execute_boundary(step, context):
        if hasattr(step, "classical_indices"):
            for index in step.classical_indices:
                context.classical_memory[index] = 0

    def finish_shot(self, context):
        if self._execution_mode == "density_matrix":
            kind = "density_matrix"
        elif self._execution_mode == "trajectory":
            kind = "statevector"
        else:
            kind = "statevector"
        return _PulseShotOutcome(
            context.state.copy() if self._retain_final_state else None,
            kind,
            tuple(context.classical_memory),
        )

    def runtime_details(self):
        return {"mode": self._execution_mode}


class _TemplateBackend(_PulseBackend):
    def __init__(
        self,
        target,
        *,
        method="density_matrix",
        noise=None,
        gate_map=None,
        lindblad_map=None,
    ):
        self._local_dimension = target.local_dimension
        self.source_validations = 0
        self.runner_calls = 0
        self.last_runner = None
        self.runner_prepared = None
        self.runner_simulation = None
        super().__init__(
            target.model,
            method=method,
            noise=noise,
            gate_implementation_map=(
                PulseImplementationMap() if gate_map is None else gate_map
            ),
            lindblad_implementation_map=(
                LindbladImplementationMap() if lindblad_map is None else lindblad_map
            ),
        )
        self.validate_noise_model(self._noise_model)
        self._set_target(target)

    def _validate_source_program(self, program):
        self.source_validations += 1
        assert isinstance(program, fq.Program)

    def _noise_model_rejection_reasons(self, noise_model):
        return _lindblad_noise_rejection_reasons(
            noise_model,
            self._lindblad_implementation_map,
            local_dimension=self._local_dimension,
            backend_name=type(self).__name__,
            supports_readout_confusion=False,
        )

    def _create_runner(
        self,
        prepared,
        *,
        simulation,
        execution_mode,
        retain_final_state,
    ):
        self.runner_calls += 1
        self.runner_prepared = prepared
        self.runner_simulation = simulation
        self.last_runner = _TemplateRunner(
            self._target,
            execution_mode,
            retain_final_state,
        )
        return self.last_runner


def _lindblad_map():
    implementation_map = LindbladImplementationMap()
    implementation_map.add(
        AmplitudeDamping,
        amplitude_damping_lindblad_rule,
    )
    return implementation_map


def _gate_map(target, *, with_frame=False):
    implementation_map = PulseImplementationMap()

    def realize(_operation, *, device_operands):
        channel = target.model.drive(device_operands[0])
        return PulseDefinition(
            0.5,
            (
                PulseControl(
                    channel,
                    SampledWaveform((0.0, 0.5), (0.2, 0.2)),
                ),
            ),
            post_actions=(
                (PhaseShift(target.model.frame(device_operands[0]), 0.25),)
                if with_frame
                else ()
            ),
        )

    implementation_map.add(ops.X, realize)
    implementation_map.add(ops.Y, realize)
    return implementation_map


def test_preparation_builds_one_complete_immutable_value_exactly_once():
    target = _CountingTarget()
    noise = _CountingNoiseModel()
    noise.add(
        AmplitudeDamping(rate=0.2),
        operation=ops.X,
    )
    for label in target.device_labels:
        noise.add(AmplitudeDamping(rate=0.1), targets=label)
    backend = _TemplateBackend(
        target,
        noise=noise,
        gate_map=_gate_map(target),
        lindblad_map=_lindblad_map(),
    )
    program = fq.Program(2)
    program.add(ops.X, 0)

    prepared = backend._prepare_program(program)

    assert isinstance(prepared, _PreparedPulseProgram)
    assert prepared.plan[0].control_bindings[0].engine_indices == (0,)
    assert prepared.engine_allocation.device_operands == ("q0", "q1", "q2")
    refs = tuple(
        register[index]
        for register in program.quantum_registers
        for index in range(register.size)
    )
    assert prepared.resource_layout.device_labels_for(refs) == ("q0", "q1")
    assert len(prepared.plan[0].noise) == 1
    assert len(prepared.background_noise) == 3
    assert prepared.facts.has_nonzero_evolution
    assert prepared.facts.has_potentially_active_lindblad
    assert target.bind_program_calls == 1
    assert target.bind_control_calls == 1
    assert target.bind_gate_operands_calls == 1
    assert target.validate_control_calls == 1
    captured_noise = backend._noise_model
    assert noise.selector_validations == 0
    assert noise.operation_selections == 0
    assert noise.background_selections == 0
    assert captured_noise.selector_validations == 1
    assert captured_noise.operation_selections == 1
    assert captured_noise.background_selections == 3
    assert backend.source_validations == 1
    with pytest.raises(FrozenInstanceError):
        prepared.plan = ()


def test_direct_control_stores_the_one_binding_and_translates_target_ordinal():
    target = _CountingTarget()
    backend = _TemplateBackend(target)
    control = PulseControl(
        target.model.drive("q1"),
        SampledWaveform((0.0, 0.5), (0.0, 0.2)),
    )
    operation = ops.PulseOperation(0.5, (control,))
    program = fq.Program(2)
    program.add(operation)

    prepared = backend._prepare_program(program)
    block = prepared.plan[0]
    assert target.bind_control_calls == 1
    assert target.bound_controls[0].device_operands == ("q1",)
    assert block.control_bindings[0].kind == "drive"
    assert block.control_bindings[0].engine_indices == (1,)
    assert block.target_indices == (1,)


def test_direct_control_can_target_an_unreferenced_modeled_subsystem():
    target = _CountingTarget()
    backend = _TemplateBackend(target)
    operation = ops.PulseOperation(
        0.5,
        (
            PulseControl(
                target.model.drive("q2"),
                SampledWaveform((0.0, 0.5), (0.0, 0.2)),
            ),
        ),
    )
    program = fq.Program(2)
    program.add(operation)
    prepared = backend._prepare_program(program)

    assert prepared.plan[0].control_bindings[0].engine_indices == (2,)


def test_background_targets_bind_declared_and_unreferenced_physical_targets():
    target = _CountingTarget()
    noise = _CountingNoiseModel()
    for label in target.device_labels:
        noise.add(AmplitudeDamping(rate=0.1), targets=label)
    backend = _TemplateBackend(
        target,
        noise=noise,
        gate_map=_gate_map(target),
        lindblad_map=_lindblad_map(),
    )
    prepared = backend._prepare_program(fq.Program(1))
    assert tuple(term.engine_indices for term in prepared.background_noise) == (
        (0,),
        (1,),
        (2,),
    )
    assert not prepared.facts.has_potentially_active_lindblad

    elapsed_program = fq.Program(1)
    elapsed_program.add(ops.X, 0)
    elapsed = backend._prepare_program(elapsed_program)
    assert elapsed.facts.has_potentially_active_lindblad


def test_resolved_terms_use_local_not_full_hilbert_dimension():
    target = _CountingTarget()
    noise = _CountingNoiseModel()
    noise.add(AmplitudeDamping(rate=0.1), targets="q0")
    backend = _TemplateBackend(
        target,
        noise=noise,
        lindblad_map=_lindblad_map(),
    )
    prepared = backend._prepare_program(fq.Program(1))
    assert all(
        term.local_operator.shape == (target.local_dimension,) * 2
        for term in prepared.background_noise
    )


def test_operation_scoped_probability_rejects_without_implicit_conversion():
    target = _CountingTarget()
    noise = _CountingNoiseModel()
    noise.add(
        AmplitudeDamping(p=0.2),
        operation=ops.X,
    )
    with pytest.raises(BackendValidationError, match="finite probability mode"):
        _TemplateBackend(
            target,
            noise=noise,
            gate_map=_gate_map(target),
            lindblad_map=_lindblad_map(),
        )


def test_operation_scoped_rate_keeps_target_binding_and_fact_scope_separate():
    target = _CountingTarget()
    noise = _CountingNoiseModel()
    noise.add(AmplitudeDamping(rate=0.2), operation=ops.X)
    backend = _TemplateBackend(
        target,
        noise=noise,
        gate_map=_gate_map(target),
        lindblad_map=_lindblad_map(),
    )
    program = fq.Program(1)
    program.add(ops.X, 0)

    prepared = backend._prepare_program(program)

    term = prepared.plan[0].noise[0]
    assert term.engine_indices == (0,)
    assert abs(term.local_operator[0, 1]) ** 2 == pytest.approx(0.2)
    assert prepared.facts.has_potentially_active_lindblad


@pytest.mark.parametrize(
    ("rate", "condition"),
    ((0.2, (0, 1)), (0.0, None)),
)
def test_conditioned_and_zero_rate_noise_count_as_potentially_active(
    rate,
    condition,
):
    target = _CountingTarget(("q0",))
    noise = NoiseModel()
    noise.add(AmplitudeDamping(rate=rate), operation=ops.X)
    backend = _TemplateBackend(
        target,
        noise=noise,
        gate_map=_gate_map(target),
        lindblad_map=_lindblad_map(),
    )
    program = fq.Program(1, 1 if condition is not None else 0)
    program.add(ops.X, 0, condition=condition)

    facts = backend._prepare_program(program).facts

    assert facts.has_conditions is (condition is not None)
    assert facts.has_potentially_active_lindblad


def test_supported_noise_for_an_absent_operation_is_a_valid_no_op():
    target = _CountingTarget()
    noise = _CountingNoiseModel()
    noise.add(AmplitudeDamping(rate=0.2), operation=ops.X)
    backend = _TemplateBackend(
        target,
        method="unitary",
        noise=noise,
        gate_map=_gate_map(target),
        lindblad_map=_lindblad_map(),
    )
    program = fq.Program(1)
    program.add(ops.Y, 0)

    prepared = backend._prepare_program(program)

    assert prepared.plan[0].noise == ()
    assert not prepared.facts.has_potentially_active_lindblad
    assert backend.run(program).result().get_unitary().shape == (8, 8)


def test_zero_duration_scoped_noise_does_not_borrow_unrelated_elapsed_time():
    target = _CountingTarget(("q0",))
    noise = NoiseModel()
    noise.add(AmplitudeDamping(rate=0.2), operation=ops.X)
    gate_map = _gate_map(target)
    gate_map.remove(ops.X)
    gate_map.add(
        ops.X,
        lambda _operation, *, device_operands: PulseDefinition(0.0, ()),
    )
    backend = _TemplateBackend(
        target,
        method="unitary",
        noise=noise,
        gate_map=gate_map,
        lindblad_map=_lindblad_map(),
    )
    program = fq.Program(1)
    program.add(ops.X, 0)
    program.add(ops.Y, 0)

    facts = backend._prepare_program(program).facts

    assert facts.has_nonzero_evolution
    assert not facts.has_potentially_active_lindblad
    assert backend.run(program).result().get_unitary().shape == (2, 2)


def test_unresolved_background_registration_is_inactive():
    target = _CountingTarget()
    noise = _NoMatchNoiseModel()
    noise.add(AmplitudeDamping(rate=0.2), targets="q0")
    backend = _TemplateBackend(
        target,
        noise=noise,
        lindblad_map=_lindblad_map(),
    )

    prepared = backend._prepare_program(fq.Program(1))

    assert prepared.background_noise == ()
    assert not prepared.facts.has_potentially_active_lindblad


def test_missing_or_empty_lindblad_implementation_rejects_explicitly():
    target = _CountingTarget()
    noise = _CountingNoiseModel()
    noise.add(AmplitudeDamping(rate=0.1), targets="q0")
    with pytest.raises(BackendValidationError, match="no registered"):
        _TemplateBackend(target, noise=noise)

    empty_map = LindbladImplementationMap()
    empty_map.add(AmplitudeDamping, lambda channel, **kwargs: ())
    backend = _TemplateBackend(
        target,
        noise=noise,
        lindblad_map=empty_map,
    )
    with pytest.raises(BackendValidationError, match="no Lindblad operators"):
        backend._prepare_program(fq.Program(1))


def test_pauli_channel_policy_is_explicit_even_with_a_registered_rule():
    noise = NoiseModel()
    noise.add(PauliChannel({"X": 0.1}), operation=ops.X)
    implementation_map = LindbladImplementationMap()
    implementation_map.add(
        PauliChannel,
        lambda channel, *, physical_dimension: (np.eye(physical_dimension),),
    )

    backend = _TemplateBackend(
        _CountingTarget(),
        lindblad_map=implementation_map,
    )
    with pytest.raises(BackendValidationError) as caught:
        backend.validate_noise_model(noise)

    message = str(caught.value)
    assert "pulse-family policy" in message
    assert "registered Lindblad implementation" in message


def test_invalid_local_operator_shape_rejects_at_shared_resolution_boundary():
    target = _CountingTarget()
    noise = _CountingNoiseModel()
    noise.add(AmplitudeDamping(rate=0.1), targets="q0")
    invalid_map = LindbladImplementationMap()
    invalid_map.add(
        AmplitudeDamping,
        lambda channel, **kwargs: (np.eye(3),),
    )
    backend = _TemplateBackend(
        target,
        noise=noise,
        lindblad_map=invalid_map,
    )
    with pytest.raises(BackendValidationError, match=r"expected \(2, 2\)"):
        backend._prepare_program(fq.Program(1))


@pytest.mark.parametrize("read_only_view", [False, True])
def test_resolved_lindblad_term_owns_its_operator(read_only_view):
    source = np.array([[0.0, 1.0], [0.0, 0.0]])
    supplied = source.view()
    if read_only_view:
        supplied.flags.writeable = False

    term = ResolvedLindbladTerm(supplied, (0,))
    source[0, 1] = 7.0

    assert term.local_operator[0, 1] == 1.0
    assert not term.local_operator.flags.writeable


def test_invalid_shots_raise_directly_after_preparation_without_a_runner():
    backend = _TemplateBackend(_CountingTarget())
    program = fq.Program(1, 1)
    program.measure(0, 0)
    with pytest.raises(BackendValidationError, match="shots"):
        backend.run(program, shots=0)
    assert backend.runner_calls == 0


def test_constructor_copies_gate_map_and_source_noise():
    target = _CountingTarget()
    noise = _CountingNoiseModel()
    gate_map = _gate_map(target)
    backend = _TemplateBackend(
        target,
        noise=noise,
        gate_map=gate_map,
        lindblad_map=_lindblad_map(),
    )

    gate_map.remove(ops.X)
    assert backend._gate_implementation_map.supports(ops.X)

    noise.add(PauliChannel({"X": 0.2}), targets="q0")
    dimension = target.local_dimension ** len(target.device_labels)
    assert backend.run(fq.Program(1)).result().get_density_matrix().shape == (
        dimension,
        dimension,
    )


def test_explicit_empty_gate_map_and_public_constructor_types_are_checked():
    target = _CountingTarget()
    backend = _TemplateBackend(
        target,
        gate_map=PulseImplementationMap(),
    )
    assert not backend._gate_implementation_map.supported_operations()

    with pytest.raises(BackendValidationError, match="noise must"):
        _PulseBackend.__init__(
            backend,
            target.model,
            method="statevector",
            noise=object(),
            gate_implementation_map=PulseImplementationMap(),
            lindblad_implementation_map=LindbladImplementationMap(),
        )
    with pytest.raises(BackendValidationError, match="gate_implementation_map"):
        _PulseBackend.__init__(
            backend,
            target.model,
            method="statevector",
            noise=None,
            gate_implementation_map=object(),
            lindblad_implementation_map=LindbladImplementationMap(),
        )


def test_public_noise_validation_checks_type_and_accepts_an_empty_model():
    backend = _TemplateBackend(_CountingTarget())
    with pytest.raises(BackendValidationError, match="noise_model"):
        backend.validate_noise_model(object())

    assert backend.validate_noise_model(NoiseModel()) is None


def test_execution_summary_preserves_common_public_metadata():
    backend = _TemplateBackend(_CountingTarget())

    result = backend.run(
        fq.Program(1),
        shots=7,
        execution_config={"seed": 11, "schedule_mode": "ALAP"},
        result_config={"counts": False, "final_state": True},
    ).result()

    assert result.metadata["execution_config"] == {
        "seed": 11,
        "schedule_mode": "ALAP",
    }
    assert backend.runner_simulation.seed == 11
    assert backend.runner_simulation.schedule_mode == "ALAP"
    assert result.metadata["method"] == "density_matrix"
    assert result.metadata["result_config"] == {
        "counts": False,
        "final_state": True,
    }


def test_execution_summary_is_a_minimal_immutable_owned_handoff():
    outcome = _PulseShotOutcome(
        np.array([1.0, 0.0]),
        "statevector",
        (),
    )
    source_outcomes = [outcome]
    source_runtime_details = {"mode": "fake"}
    summary = _PulseExecutionSummary(
        source_outcomes,
        "statevector",
        source_runtime_details,
    )

    source_outcomes.clear()
    source_runtime_details["mode"] = "changed"

    assert summary.outcomes == (outcome,)
    assert summary.runtime_details == {"mode": "fake"}
    with pytest.raises(TypeError):
        summary.runtime_details["mode"] = "changed"
    with pytest.raises(FrozenInstanceError):
        summary.final_state_kind = "density_matrix"


def test_unexpected_execution_failure_returns_a_failed_eager_job(monkeypatch):
    backend = _TemplateBackend(_CountingTarget())

    def fail(*_args, **_kwargs):
        raise RuntimeError("solver failed")

    monkeypatch.setattr(PulseEngine, "run", fail)
    job = backend.run(fq.Program(1))

    assert isinstance(job, Job)
    with pytest.raises(BackendExecutionError) as exc:
        job.result()
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert str(exc.value.__cause__) == "solver failed"


def _frame_gate_map(target):
    implementation_map = PulseImplementationMap()

    def frame(_operation, *, device_operands):
        return PulseDefinition(
            0.0,
            (),
            post_actions=(PhaseShift(target.model.frame(device_operands[0]), 0.25),),
        )

    implementation_map.add(ops.RZ, frame)
    return implementation_map


def test_unitary_empty_and_frame_only_paths_return_identity():
    target = _CountingTarget(("q0",))
    noise = NoiseModel()
    noise.add(AmplitudeDamping(rate=0.2), targets="q0")
    backend = _TemplateBackend(
        target,
        method="unitary",
        noise=noise,
        gate_map=_frame_gate_map(target),
        lindblad_map=_lindblad_map(),
    )

    assert np.allclose(
        backend.run(fq.Program(1)).result().get_unitary().full(), np.eye(2)
    )

    program = fq.Program(1)
    program.add(ops.RZ(0.2), 0)
    assert np.allclose(backend.run(program).result().get_unitary().full(), np.eye(2))


def test_unbound_gate_is_rejected_before_shared_pulse_preparation():
    target = _CountingTarget(("q0",))
    backend = _TemplateBackend(target)
    unitary_backend = _TemplateBackend(target, method="unitary")
    theta = fq.Parameter("theta")
    program = fq.Program(1)
    program.add(ops.RX(theta), 0)

    for execute in (backend.run, unitary_backend.run):
        with pytest.raises(
            BackendValidationError,
            match="program has unbound parameters: theta",
        ):
            execute(program)

    assert target.bind_program_calls == 0
    assert backend.source_validations == 0


def _measurement_program():
    program = fq.Program(1, 1)
    program.measure(0, 0)
    return program


def _reset_program():
    program = fq.Program(1)
    program.add(ops.Reset, 0)
    return program


def _conditioned_program():
    program = fq.Program(1, 1)
    program.add(ops.X, 0, condition=(0, 1))
    return program


@pytest.mark.parametrize(
    ("build_program", "message"),
    (
        (_measurement_program, "measurement"),
        (_reset_program, "reset"),
        (_conditioned_program, "conditioned"),
    ),
)
def test_unitary_rejects_noncoherent_facts_before_runner(
    build_program,
    message,
):
    target = _CountingTarget(("q0",))
    backend = _TemplateBackend(target, method="unitary", gate_map=_gate_map(target))
    with pytest.raises(BackendValidationError, match=message):
        backend.run(build_program())
    assert backend.runner_calls == 0


def test_unitary_rejects_elapsed_resolved_noise_before_runner():
    target = _CountingTarget(("q0",))
    noise = NoiseModel()
    noise.add(AmplitudeDamping(rate=0.2), operation=ops.X)
    backend = _TemplateBackend(
        target,
        method="unitary",
        noise=noise,
        gate_map=_gate_map(target),
        lindblad_map=_lindblad_map(),
    )
    program = fq.Program(1)
    program.add(ops.X, 0)

    with pytest.raises(BackendValidationError, match="dissipative Lindblad"):
        backend.run(program)
    assert backend.runner_calls == 0


@pytest.mark.parametrize(
    ("method", "expected_mode"),
    (
        ("statevector", "trajectory"),
        ("density_matrix", "density_matrix"),
    ),
)
def test_reset_routes_statevector_to_trajectory_mode(method, expected_mode):
    target = _CountingTarget(("q0",))
    backend = _TemplateBackend(target, method=method, gate_map=_gate_map(target))
    result = backend.run(
        _reset_program(), shots=1, result_config={"final_state": True}
    ).result()
    assert result.metadata["runtime_details"]["mode"] == expected_mode
