import numpy as np
import pytest

from robopolicy.execution import (
    ChunkSession,
    ContactRefiner,
    EffectCadence,
    Milestone,
    ObservationWindow,
)


def observation(step=0, goal="Move the object, then close the door.", state=0.0):
    return ObservationWindow(
        step,
        goal,
        np.full((2, 3), state, dtype=np.float32),
        {"wrist": np.zeros((2, 5, 4, 3), dtype=np.uint8)},
    )


def test_effect_cadence_replans_early_only_after_a_complete_missed_forecast():
    cadence = EffectCadence(recovery_steps=8)
    assert cadence.choose(30) == 8 and cadence.choose(1) == 1
    cadence.observe(1, [.10, 0, 0], [0, 0, 0])
    assert cadence.choose(30) == 8
    cadence.observe(8, [.10, 0, 0], [.07, 0, 0])
    assert cadence.choose(30) == 8
    cadence.observe(8, [.10, 0, 0], [0, 0, 0])
    for _ in range(4):
        assert cadence.choose(30) == 2
        cadence.observe(2, None, None)
    assert cadence.choose(30) == 8 and cadence.trigger_count == 1 and cadence.short_chunks == 4


def test_contact_refinement_delays_closure_toward_a_recent_learned_target():
    refine = ContactRefiner(np.eye(3) * .01)
    nominal = np.array([-.1, 0., 0.], dtype=np.float32)
    motion, close = refine.adjust(0, np.zeros(3), nominal, False)
    assert not close and motion is nominal
    refine.observe_forecast(2, np.zeros(3), np.array([0., 0., .08]), .9)
    motion, close = refine.adjust(4, np.zeros(3), nominal, True)
    assert not close and motion[2] > 0 and refine.edited == 1
    motion, close = refine.adjust(8, np.array([0., 0., .07]), nominal, True)
    assert close and motion is nominal


def test_frozen_passthrough_and_horizon_tail():
    chunk = np.arange(24, dtype=np.float32).reshape(6, 4)
    seen = []

    def predict(obs, prompt):
        seen.append((obs, prompt))
        return chunk

    policy = ChunkSession(predict, action_dim=4, execute_steps=4)
    first = observation()
    decision = policy.decide(first, remaining_steps=20)
    np.testing.assert_array_equal(decision.actions, chunk[:4])
    assert seen == [(first, first.instruction)]
    assert decision.transition is None and decision.confidence is None
    decision.actions[0, 0] = -100
    assert chunk[0, 0] == 0.0
    tail = policy.decide(observation(4), remaining_steps=1)
    np.testing.assert_array_equal(tail.actions, chunk[:1])


def test_evidence_requires_count_and_time_and_resets_on_occlusion():
    method = Milestone(
        "placed",
        "Close the door.",
        lambda obs: float(obs.state[-1, 0]) if obs.state[-1, 0] >= 0 else None,
        threshold=0.6,
        confirmations=2,
        dwell_steps=12,
    )

    def model(obs, prompt):
        return np.zeros((2, 1), dtype=np.float32)

    session = ChunkSession(model, action_dim=1, execute_steps=2, milestones=(method,))
    for step, confidence in [(0, 0.9), (8, 0.9), (16, -1.0), (24, 0.9), (32, 0.4), (40, 0.9)]:
        before = session.decide(observation(step, state=confidence), remaining_steps=100)
        assert before.transition is None and before.effective_instruction.startswith("Move")
        if confidence < 0.6:
            assert before.streak == 0
    transitioned = session.decide(observation(56, state=0.9), remaining_steps=100)
    assert transitioned.transition == "placed"
    assert transitioned.effective_instruction == "Close the door."
    later = session.decide(observation(64, state=0.0), remaining_steps=100)
    assert later.effective_instruction == transitioned.effective_instruction
    assert later.transition is None
    second_episode = ChunkSession(model, action_dim=1, execute_steps=2, milestones=(method,))
    assert second_episode.decide(observation(), remaining_steps=1).transition is None


def test_one_ordered_transition_per_query():
    stages = (
        Milestone("grasped", "Place object.", lambda obs: 1.0, confirmations=1),
        Milestone("placed", "Close door.", lambda obs: 1.0, confirmations=1),
    )
    session = ChunkSession(
        lambda obs, prompt: np.zeros((1, 1), dtype=np.float32),
        action_dim=1,
        execute_steps=1,
        milestones=stages,
    )
    assert session.decide(observation(), remaining_steps=2).transition == "grasped"
    assert session.decide(observation(1), remaining_steps=1).transition == "placed"


def test_can_select_a_specialized_executor_with_the_same_action_contract():
    def predictor(obs, prompt):
        return np.zeros((2, 1), dtype=np.float32)

    def return_pan(obs, prompt):
        assert prompt == "Return the pan."
        return np.ones((2, 1), dtype=np.float32)

    stages = (
        Milestone(
            "deposited",
            "Return the pan.",
            lambda obs: float(obs.state[-1, 0]),
            confirmations=1,
            next_predictor=return_pan,
        ),
        Milestone("pan-returned", "Wait.", lambda obs: float(obs.state[-1, 1]), confirmations=1),
    )
    session = ChunkSession(predictor, action_dim=1, execute_steps=2, milestones=stages)
    assert session.decide(observation(), remaining_steps=9).executor == "base"
    switched = session.decide(observation(2, state=0.8), remaining_steps=7)
    assert switched.executor == "deposited"
    np.testing.assert_array_equal(switched.actions, [[1.0], [1.0]])
    assert session.decide(observation(4), remaining_steps=5).executor == "deposited"
    assert session.decide(observation(6, state=0.8), remaining_steps=3).executor == "base"


def test_input_fingerprint_and_readonly_views():
    a = observation()
    assert a.fingerprint() == observation().fingerprint()
    assert a.fingerprint() != observation(state=0.1).fingerprint()
    assert a.fingerprint() != observation(goal="Stop.").fingerprint()
    image = a.images["wrist"].copy()
    image[0, 0, 0] = 1
    b = ObservationWindow(0, a.instruction, a.state, {"wrist": image})
    assert b.fingerprint() != a.fingerprint()
    c = ObservationWindow(0, a.instruction, a.state, {"wrist": image, "side": image})
    d = ObservationWindow(0, a.instruction, a.state, {"side": image, "wrist": image})
    assert c.fingerprint() == d.fingerprint()
    with pytest.raises(ValueError, match="read-only"):
        a.state[0, 0] = 1
    with pytest.raises(ValueError, match="read-only"):
        a.images["wrist"][0, 0, 0, 0] = 1
    with pytest.raises(TypeError):
        a.images["other"] = image


def test_reject_module_inputs_and_bad_state_machine_steps():
    with pytest.raises(ValueError, match="Camera histories"):
        ObservationWindow(0, "go", np.zeros((2, 1)), {"side": np.zeros((3, 5, 4, 3), np.uint8)})
    with pytest.raises(ValueError, match="nonfinite"):
        observation(state=np.inf)
    session = ChunkSession(
        lambda obs, prompt: np.zeros((2, 1), np.float32),
        action_dim=1,
        execute_steps=2,
    )
    session.decide(observation(), remaining_steps=4)
    with pytest.raises(ValueError, match="advance"):
        session.decide(observation(), remaining_steps=4)
    with pytest.raises(ValueError, match="requested instruction"):
        session.decide(observation(2, goal="Wait."), remaining_steps=2)


@pytest.mark.parametrize("bad", [np.zeros((1, 2)), np.zeros((1, 1)), np.full((2, 1), np.nan)])
def test_invalid_chunks_never_reach_executor(bad):
    session = ChunkSession(lambda obs, prompt: bad, action_dim=1, execute_steps=2)
    with pytest.raises(ValueError, match="invalid action chunk"):
        session.decide(observation(), remaining_steps=2)
