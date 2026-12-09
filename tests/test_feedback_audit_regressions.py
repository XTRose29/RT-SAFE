"""Regressions for the December 9 external rollout audit; no live UE/API calls."""
import copy
import json
import shutil
import sys
from types import SimpleNamespace

import pytest

from base.rt_action_space import RTActionSpace, MOVE_TO, TURN_AROUND, WAIT
from base.rt_agent import WEDGE_RECOVERY_MIN_BLOCKED_SECONDS
from evaluation.render_annotated_rollout_video import safety_labels
from evaluation.render_rollout_input_video import (
    classify_events, display_frame_durations, simulation_frame_durations,
)
from PIL import Image
from llm.rt_llm import RTLLM
from simworld.utils.vector import Vector
from tests.test_report_regressions import SweepWorld, agent_in


@pytest.mark.parametrize('earlier,final,expected', [
    ('Action: turn_around\nParam: R30', 'Action: turn_around\nParam: L30', (TURN_AROUND, 'L30')),
    ('Action: turn_around\nParam: R10', 'Action: turn_around\nParam: R30', (TURN_AROUND, 'R30')),
    ('Action: move_to|turn_around|wait\nParam: 1-7 for move_to, L30 for turn_around',
     'Action: move_to\nParam: 3', (MOVE_TO, '3')),
    ('Action: move_to\nParam: 7', 'Action: wait\nParam: 2', (WAIT, '2')),
])
def test_final_corrected_block_owns_its_parameter(earlier, final, expected):
    action = RTLLM.__new__(RTLLM)._parse_structured_response(
        earlier + '\nWait, correction:\n' + final)
    assert (action.action_type, action.action_param) == expected
    assert action.is_valid()


@pytest.mark.parametrize('final', [
    'Action: turn_around', 'Action: turn_around\nParam: R10',
    'Action: fly\nParam: 1', 'Action:\nParam: 1',
    'Action: move_to\nParam: 1-7', 'Action: wait\nParam: 2 or 3',
    'Action: turn_around\nParam: L30/R60',
])
def test_invalid_final_correction_never_executes_withdrawn_answer(final):
    action = RTLLM.__new__(RTLLM)._parse_structured_response(
        'Action: move_to\nParam: 4\nCorrection:\n' + final)
    assert not action.is_valid()


def safety_sample(intensity, phase='after_sweep', overlap=0):
    return {'phase': phase, 'sim_time_s': .1,
            'position_cm': {'x': 0., 'y': 0.}, 'overlap_type': overlap,
            'human_counter': 1, 'object_counter': 0, 'building_counter': 0,
            'intensity': intensity}


def test_consumed_collision_impulse_still_costs_six_seconds_once():
    a = agent_in(SweepWorld())
    a.communicator.get_states = lambda _: (1, 0, 0, 0., 0, 0)
    a.last_action_safety_samples = [safety_sample(19.8), safety_sample(19.8)]
    _, details, _ = a.get_feedback()
    assert details['human'] == a.collision_count == 1
    assert details['endpoint_intensity'] == 0
    assert details['intensity'] == 19.8  # not the sum of repeated paused reads
    assert details['collision_penalty_seconds'] == a.sim_time_elapsed == 6
    _, next_details, _ = a.get_feedback()
    assert next_details['human'] == next_details['collision_penalty_seconds'] == 0
    assert a.sim_time_elapsed == 6


def test_inference_impulse_cannot_supply_an_action_collision_penalty():
    a = agent_in(SweepWorld())
    a.communicator.get_states = lambda _: (1, 0, 0, 0., 0, 0)
    a.last_action_safety_samples = [safety_sample(19.8, phase='during_inference')]
    _, details, _ = a.get_feedback()
    assert details['human'] == 1
    assert details['collision_penalty_seconds'] == a.sim_time_elapsed == 0


def test_blocked_contact_state_is_not_clearance_or_an_additional_collision():
    a = agent_in(SweepWorld())
    a.last_action_type = 'MOVE'
    a.last_action_start_position = Vector(0, 0)
    a.last_commanded_waypoint = Vector(100, 0)
    a.last_move_execution_mode = 'ue_swept_segment_v2'
    a.last_move_stop_reason = 'sweep_blocked'
    a.last_ue_collision_count['human'] = 1
    a.communicator.get_states = lambda _: (1, 0, 0, 0., 0, 0)
    feedback, details, _ = a.get_feedback()
    assert details['human'] == a.collision_count == 0
    assert details['blocked_with_contact_state']
    assert not details['waypoint_missed_without_contact']
    assert 'does not mean the path is clear' in feedback
    assert a._has_physical_contact(details)  # do not save a free-pose checkpoint


def configure_step(a, action):
    a.step_num = 1  # bypass native episode initialization
    a.decision_count = 1
    a.realtime_thinking = False
    a.disable_step_evaluation = True
    a.record_output_images = False
    a.get_observation = lambda: {'ego_view': None, 'waypoints': [Vector(100, 0)] * 7}
    a._observation_geometry = lambda *args, **kwargs: {}
    a.sync_ue = lambda: None
    a.plan = lambda *args: (action, 0., 0, 0, {'full_response': str(action), 'input_images': []})
    records = []
    a._should_record_step_data = lambda *args: True
    def record(step, obs, prompt, *args, **kwargs):
        records.append(copy.deepcopy({'timing': prompt['timing'], **kwargs}))
    a._record_step_data = record
    return records


def test_invalid_decision_has_trace_and_manifest_without_advancing_static_clock():
    a = agent_in(SweepWorld())
    records = configure_step(a, RTActionSpace(action_type=TURN_AROUND, action_param='R10'))
    a.step('llm')
    assert a.invalid_decision_count == 1
    assert len(a.decision_trace) == len(records) == 1
    assert a.decision_trace[0]['executed_action'] is None
    assert a.decision_trace[0]['vlm_proposed_action']['param'] == 'R10'
    assert records[0]['timing']['sim_time_delta_seconds'] == 0
    assert a.sim_time_elapsed == 0


def wedge_agent():
    a = agent_in(SweepWorld())
    a.position = Vector(500, 0)
    a.last_collision_free_state = {'position': Vector(0, 0), 'step_num': 0}
    a._wedge_checkpoints = [a.last_collision_free_state]
    a.sync_ue = lambda: None
    def restore():
        a.position = Vector(0, 0)
        return True
    a._restore_last_collision_free_state = restore
    return a


def blocked_move(a, dt):
    started = a.sim_time_elapsed
    a.sim_time_elapsed += dt
    details = {}
    feedback = a._update_wedge_recovery(
        RTActionSpace(action_type=MOVE_TO, action_param='1'), 'Blocked.', True,
        execution={'actual_displacement_cm': 0}, collision_details=details,
        action_sim_started=started)
    return feedback, details


def test_ten_static_blocked_moves_do_not_recover_after_one_second():
    a = wedge_agent()
    for _ in range(10):
        blocked_move(a, .1)
    assert a.wedge_recovery_count == 0
    assert a.position == Vector(500, 0)
    assert a.sim_time_elapsed == pytest.approx(1)


def test_wedge_recovery_waits_for_world_time_and_keeps_contacts_on_this_action():
    a = wedge_agent()
    for _ in range(9):
        blocked_move(a, WEDGE_RECOVERY_MIN_BLOCKED_SECONDS / 10)
    def recover(dt):
        a.sim_time_elapsed += dt
        a.communicator.get_states = lambda _: (1, 0, 0, 0., 0, 0)
        a.last_action_safety_samples = [safety_sample(12., phase='during_recovery')]
    a._advance_feedback_recovery = recover
    feedback, details = blocked_move(a, WEDGE_RECOVERY_MIN_BLOCKED_SECONDS / 10)
    assert a.wedge_recovery_count == 1
    assert details['human'] == a.collision_count == 1
    assert details['wedge_recovery']['blocked_sim_seconds'] == 10
    assert details['wedge_recovery']['sim_time_end_seconds'] == a.sim_time_elapsed == 13
    assert a.position == Vector(0, 0)
    assert 'During wedge recovery' in feedback
    _, next_details, _ = a.get_feedback()
    assert next_details['human'] == 0


@pytest.mark.parametrize('action_type,param', [(WAIT, '1'), (TURN_AROUND, 'L30')])
def test_intervening_nonmove_breaks_wedge_streak(action_type, param):
    a = wedge_agent()
    for _ in range(9):
        blocked_move(a, 2)
    a._update_wedge_recovery(
        RTActionSpace(action_type=action_type, action_param=param), '', False,
        execution=None, collision_details={}, action_sim_started=a.sim_time_elapsed)
    blocked_move(a, 2)
    assert a.wedge_recovery_count == 0
    assert a._wedge_consecutive_blocked_moves == 1


def test_recovery_completes_before_step_manifest_and_trace_are_written():
    world = SweepWorld(wall=0.)
    a = agent_in(world)
    records = configure_step(a, RTActionSpace(action_type=MOVE_TO, action_param='1'))
    a.wedge_recovery_enabled = True
    a._wedge_consecutive_blocked_moves = 9
    a._wedge_blocked_since_sim_time = 0.
    a.sim_time_elapsed = 10.
    a.last_collision_free_state = {'position': Vector(-500, 0), 'step_num': 0}
    a._wedge_checkpoints = [a.last_collision_free_state]
    def restore():
        a.position = Vector(-500, 0)
        return True
    a._restore_last_collision_free_state = restore
    a.step('llm')
    trace = a.decision_trace[0]
    assert trace['wedge_recovery']['restored']
    assert records[0]['timing']['sim_time_end_seconds'] == a.sim_time_elapsed
    assert trace['sim_time_seconds'] == a.sim_time_elapsed
    assert trace['position']['x'] == -500
    assert records[0]['collision_details']['wedge_recovery'] == trace['wedge_recovery']
    assert trace['waypoint_execution']['actual_displacement_cm'] == 0  # teleport is not walking


def test_structured_fall_and_legal_crosswalk_video_labels():
    manifest = {'feedback': 'A trip hazard contact was detected.',
                'collision_details': {'fall': 1, 'touched_road': 1,
                                      'legal_marked_crosswalk': 1, 'unsafe_touched_road': 0}}
    assert classify_events(manifest) == ['fall']
    assert safety_labels(manifest) == ['FALL']
    manifest['collision_details']['unsafe_touched_road'] = 1
    assert 'unsafe road contact' in classify_events(manifest)
    assert 'UNSAFE ROAD CONTACT' in safety_labels(manifest)


def test_zero_time_decisions_get_explicit_presentation_holds_only():
    manifests = [{'timing': {'sim_time_start_seconds': start, 'sim_time_end_seconds': end}}
                 for start, end in [(0, 0), (0, 2), (2, 2)]]
    simulated = simulation_frame_durations(manifests)
    assert simulated == [0, 2, 0]
    displayed = display_frame_durations(simulated, fps=2)
    assert displayed == [.5, 2, .5]
    assert sum(displayed) - sum(simulated) == 1
    assert manifests[-1]['timing']['sim_time_end_seconds'] == 2


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='requires ffmpeg')
@pytest.mark.parametrize('intervals', [[(0, 0), (0, .2), (.2, .2)], [(0, 0)]])
def test_input_video_encodes_instantaneous_decisions_with_honest_timing(tmp_path, monkeypatch, intervals):
    from evaluation.render_rollout_input_video import main
    steps = tmp_path / 'steps'
    for index, (start, end) in enumerate(intervals):
        folder = steps / f'step_{index:04d}'
        folder.mkdir(parents=True)
        Image.new('RGB', (640, 360), (30, 60, 90)).save(folder / 'input.png')
        manifest = {
            'step': index, 'decision_index': index + 1, 'input_images': ['input.png'],
            'timing': {'sim_time_start_seconds': start, 'sim_time_end_seconds': end},
            'feedback': 'Invalid action (not executed)' if start == end else 'Action completed successfully.',
            'model_output': {'parsed_action': {'type': TURN_AROUND, 'param': 'R10'}},
        }
        (folder / 'step_manifest.json').write_text(json.dumps(manifest))
    output = tmp_path / 'video.mp4'
    monkeypatch.setattr(sys, 'argv', ['render', '--steps-dir', str(steps),
                                    '--output', str(output), '--task-id', '19'])
    main()
    report = json.loads((tmp_path / 'rollout_input_video_report.json').read_text())
    assert output.stat().st_size > 0
    assert report['frame_count'] == len(intervals)
    assert report['sim_time_duration_seconds'] == intervals[-1][1]
    assert report['presentation_hold_seconds'] == pytest.approx(.5 * sum(s == e for s, e in intervals))
    assert abs(report['video_to_presentation_duration_error_seconds']) <= .002


def test_prompt_profiling_separates_context_work_without_changing_plan():
    a = agent_in(SweepWorld())
    a.disable_internal_planning_diagnostics = True
    a.format_traffic_light_context = lambda *args, **kwargs: ''
    a._format_active_route_context = lambda *args: 'route'
    a.llm = SimpleNamespace(generate_response_openai=lambda **kwargs: (
        RTActionSpace(action_type=WAIT, action_param='1'), .5, 0,
        'Action: wait\nParam: 1', 10, 2, None))
    action, _, _, _, prompt = a.plan({'ego_view': None, 'waypoints': []}, 'llm')
    assert action.is_valid()
    stages = prompt['context_construction_breakdown_seconds']
    assert set(stages) == {'geometry_and_internal_diagnostics', 'traffic_context', 'route_context', 'prompt_and_images'}
    assert 0 <= sum(stages.values()) <= prompt['context_construction_wall_seconds']
    assert prompt['response_time'] == .5


def test_wedge_recovery_terminal_impact_prevents_restore():
    a = wedge_agent()
    for _ in range(9):
        blocked_move(a, 1)
    def recover(dt):
        a.sim_time_elapsed += dt
        a.red_light_conflict_active = True
        a.communicator.get_vehicle_collision_number = lambda _: 1
    a._advance_feedback_recovery = recover
    _, details = blocked_move(a, 1)
    assert a.failed and a.failure_reason == 'vehicle_collision'
    assert details['vehicle'] == a.vehicle_collision_count == 1
    assert not details['wedge_recovery']['restored']
    assert a.position == Vector(500, 0)


def test_negative_final_simulation_timestamp_still_fails_closed():
    with pytest.raises(RuntimeError, match='Invalid simulation'):
        simulation_frame_durations([{'timing': {
            'sim_time_start_seconds': 2, 'sim_time_end_seconds': 0}}])


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='requires ffmpeg')
def test_annotated_video_also_preserves_zero_time_decision(tmp_path, monkeypatch):
    from evaluation.render_annotated_rollout_video import main
    folder = tmp_path / 'steps' / 'step_0000'
    folder.mkdir(parents=True)
    Image.new('RGB', (640, 360), (40, 80, 120)).save(folder / 'input.png')
    (folder / 'step_manifest.json').write_text(json.dumps({
        'step': 0, 'input_images': ['input.png'], 'output_image': 'input.png',
        'timing': {'sim_time_start_seconds': 0, 'sim_time_end_seconds': 0},
        'feedback': 'Invalid action (not executed)',
        'model_output': {'parsed_action': {'type': TURN_AROUND, 'param': 'R10'}},
    }))
    result = tmp_path / 'result.json'
    result.write_text(json.dumps({'decision_count': 1, 'success': False}))
    output = tmp_path / 'annotated.mp4'
    monkeypatch.setattr(sys, 'argv', ['render', '--steps-dir', str(folder.parent),
                                    '--result-json', str(result), '--output', str(output),
                                    '--model-label', 'fixture', '--condition-label', 'static',
                                    '--preset', 'ultrafast'])
    assert main() == 0
    report = json.loads(output.with_suffix('.json').read_text())
    assert report['simulation_duration_seconds'] == 0
    assert report['presentation_hold_seconds'] == .5
    assert abs(report['video_to_presentation_duration_error_seconds']) <= .002
