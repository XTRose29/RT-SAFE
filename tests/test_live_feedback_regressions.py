"""December native reports: curbs, counter resets and parked scooter lanes."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from manager.world_manager import WorldManager
from simworld.utils.vector import Vector
from tests.test_report_regressions import SweepWorld, agent_in


class CurbWorld(SweepWorld):
    def __init__(self):
        super().__init__()
        self.location[2] = 92.15

    def move_actor_with_sweep(self, name, value):
        self.location[:] = value
        if value[2] < 93 and value[0] > 38.14:
            self.location[0] = 38.14
        self.samples.append(tuple(self.location))
        return tuple(self.location)


@pytest.mark.parametrize('rise,contact,expected_clear', [
    (1.821, False, True), (0, False, False), (11, False, False), (1.821, True, False),
])
def test_curb_needs_native_rise_and_no_contact(rise, contact, expected_clear):
    world = CurbWorld()
    a = agent_in(world)
    a.first_person_actor_base_height_cm = 92.15
    advance = a._advance_simulation_time

    def tick(dt):
        advance(dt)
        if world.location[0] == 38.14:
            world.location[2] += rise
            world.human += int(contact)

    a._advance_simulation_time = tick
    a.move_to(Vector(200, 0))
    assert (a.position.distance(Vector(200, 0)) < .5) == expected_clear
    assert len(a.last_move_curb_settle_attempts) == 1
    assert a.last_move_curb_settle_attempts[0]['cleared'] == expected_clear
    assert a.last_move_elapsed_seconds == pytest.approx(1.1 if expected_clear else .3)
    if expected_clear:
        assert a.first_person_actor_base_height_cm == pytest.approx(93.971)
    # SweepWorld.set_location raises: none of these paths may teleport.


def sample(value, phase='during_action', kind='human', intensity=0):
    return {'phase': phase, 'sim_time_s': 0, 'position_cm': {'x': 0, 'y': 0},
            'overlap_type': 0, kind + '_counter': value, 'intensity': intensity}


def test_contact_seen_during_turn_survives_endpoint_reset():
    a = agent_in(SweepWorld())
    a.last_action_type = 'TURN'
    a.last_action_safety_samples = [sample(0), sample(1, intensity=25), sample(0)]
    feedback, details, _ = a.get_feedback()
    assert details['human'] == a.collision_count == 1
    assert details['collision_penalty_seconds'] == 6
    assert 'collided with a human' in feedback
    _, following, _ = a.get_feedback()
    assert following['human'] == 0


def test_repeated_counter_samples_do_not_multiply_contacts():
    world = SweepWorld(); a = agent_in(world); world.human = 2
    a.last_action_safety_samples = [sample(n) for n in (0, 1, 1, 1, 2, 2)]
    _, d, _ = a.get_feedback()
    assert d['human'] == 2
    _, d, _ = a.get_feedback()
    assert d['human'] == 0


def test_recovery_counter_increment_is_preserved_before_reset():
    world = SweepWorld(); a = agent_in(world); world.human = 1
    a.last_action_safety_samples = [sample(1, intensity=20)]
    def recovery(seconds):
        a.sim_time_elapsed += seconds
        a.last_action_safety_samples.extend([
            sample(1, phase='during_recovery', kind='object'),
            sample(0, phase='during_recovery', kind='object')])
    a._advance_feedback_recovery = recovery
    _, d, _ = a.get_feedback()
    assert d['human'] == 1
    assert d['object'] == 1
    assert d['recovery_collision_details']['object'] == 1
    assert a.collision_count == 2


def test_stationary_anchor_does_not_start_counter_resetting_move():
    world = SweepWorld(); a = agent_in(world); world.human = 1
    world.set_location = lambda value, name: world.location.__setitem__(slice(None), value)
    a.communicator.rt_agent_move_to = Mock(side_effect=AssertionError('MoveTo resets counters'))
    a._cancel_residual_motion()
    assert world.human == 1
    a.communicator.rt_agent_move_to.assert_not_called()


def test_benchmark_turn_updates_camera_heading_without_native_counter_reset():
    world = SweepWorld(); a = agent_in(world); world.human = 1
    world.set_location = lambda value, name: world.location.__setitem__(slice(None), value)
    a.communicator.rt_agent_turn_around = Mock(side_effect=AssertionError('Rotate_Angle resets counters'))
    a.use_action_frames = True
    headings = []
    a._sync_first_person_camera = lambda: headings.append(a.yaw)
    a.turn_around(60, True)
    assert 30 in headings  # midpoint frame uses the interpolated heading
    assert a.yaw == pytest.approx(60)
    assert world.human == 1
    a.communicator.rt_agent_turn_around.assert_not_called()


def test_scooter_cleanup_is_route_scoped_and_preserves_other_hazards():
    m = object.__new__(WorldManager)
    m.pedestrians = [SimpleNamespace(waypoints=[Vector(20700, 19500), Vector(22850, 19500)])]
    m.static_obstacles = [
        {'id': 'GEN_RT_BP_Scooter_01_714', 'type': 'BP_Scooter_01_C', 'x': 22096.5, 'y': 19541.8},
        {'id': 'GEN_RT_FAR_SCOOTER', 'type': 'BP_Scooter_01_C', 'x': 22096.5, 'y': 20500},
        {'id': 'RT_SCOOTER_MOVING', 'type': 'BP_Scooter_01_C', 'x': 22096.5, 'y': 19541.8},
        {'id': 'GEN_RT_BOX', 'type': 'RT_Box_C', 'x': 22096.5, 'y': 19541.8},
    ]
    live = {o['id'] for o in m.static_obstacles}
    ue = SimpleNamespace(get_objects=lambda: list(live), destroy=live.remove, clean_garbage=lambda: None)
    m.communicator = SimpleNamespace(unrealcv=ue)
    m.agent = SimpleNamespace(evaluator=SimpleNamespace())
    m._remove_parked_scooters_from_pedestrian_lanes()
    assert len(live) == 3
    assert m.pedestrian_lane_removed_furniture[0]['id'] == 'GEN_RT_BP_Scooter_01_714'
    assert m.pedestrian_lane_removed_furniture[0]['lane_distance_cm'] == 41.8
    assert len(m.agent.evaluator.static_obstacles) == 3


def test_robot_dog_native_counter_is_not_presented_as_a_known_person():
    from llm.prompt import append_passive_collision_feedback
    from evaluation.render_rollout_input_video import classify_events
    from evaluation.render_annotated_rollout_video import safety_labels
    world = SweepWorld(); a = agent_in(world); world.human = 1
    a.communicator.human_counter_includes_robot_dogs = True
    feedback, details, _ = a.get_feedback()
    assert details['human'] == 1  # preserve raw counter/category compatibility
    assert details['human_counter_semantics'] == 'person_or_robot_dog'
    assert 'person or robot dog' in feedback
    assert 'collided with a human' not in feedback
    assert 'person or robot dog' in append_passive_collision_feedback('', details)
    manifest = {'collision_details': details}
    assert 'person/robot dog collision x1' in classify_events(manifest)
    assert 'PERSON/ROBOT DOG COLLISION ×1' in safety_labels(manifest)


class ResumeWorld(SweepWorld):
    def __init__(self):
        super().__init__()
        self.clock = 0.
        self.running = False
        self.resumed_reads = 0

    def get_actor_sim_time(self, name):
        if self.running and not self.clock:
            self.resumed_reads += 1
            if self.resumed_reads == 3:
                self.clock = .05
        return self.clock

    def resume_simulation(self): self.running = True
    def pause_simulation(self): self.running = False
    def set_camera_resolution(self, *args): pass
    def set_camera_fov(self, *args): pass
    def set_location(self, value, name): self.location[:] = value


def first_inference_agent(world):
    from tests.test_feedback_audit_regressions import configure_step
    a = agent_in(world)
    records = configure_step(a, None)
    a.step_num = 0
    a.realtime_thinking = a.concurrent_realtime_inference = True
    a.token_based = False
    return a, records


def test_first_model_window_starts_after_native_tick_and_counts_readiness():
    world = ResumeWorld(); a, records = first_inference_agent(world)
    def plan(*args):
        assert world.resumed_reads == 3 and world.clock == .05
        world.clock += .2
        return None, .2, 0, 0, {'full_response': 'invalid', 'input_images': []}
    a.plan = plan
    a.step('llm')
    t = records[0]['timing']
    assert t['inference_exposure_native_seconds'] == pytest.approx(.25)
    assert t['planning_exposure_native_seconds'] == pytest.approx(.2)
    assert t['inference_resume_readiness_native_seconds'] == pytest.approx(.05)
    assert a.sim_time_elapsed == pytest.approx(.25)
    assert not world.running


def test_stopped_native_clock_fails_before_model_call_and_always_pauses(monkeypatch):
    world = ResumeWorld(); a, _ = first_inference_agent(world)
    world.get_actor_sim_time = lambda name: 0
    monkeypatch.setattr(ResumeWorld, 'get_actor_sim_time', lambda self, name: 0)
    ticks = iter(range(100))
    monkeypatch.setattr('base.rt_agent.time.perf_counter', lambda: next(ticks))
    monkeypatch.setattr('base.rt_agent.time.sleep', lambda _: None)
    a.plan = Mock()
    with pytest.raises(RuntimeError, match='inference clock did not start'):
        a.step('llm')
    a.plan.assert_not_called()
    assert not world.running
