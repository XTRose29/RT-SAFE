#!/usr/bin/env python3
"""Native physics checks on a disposable RT15 instance; no model/API calls.

Use --prepare once to build task 19, then run other suites on that same owned
instance. Never point this tool at a live campaign. Observation is stubbed only
in the inference/invalid-output check; movement and state reads are native.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'SimWorld')]
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from base.rt_agent import RTAgent
from base.rt_action_space import RTActionSpace
from base.rt_communicator import RTCommunicator
from base.rt_pedestrian import RTPedestrian
from base.rt_unrealcv import RTUnrealCV
from manager.world_manager import WorldManager
from simworld.utils.vector import Vector
from tools.validate_report_tasks import configure_probe_environment, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--suite', choices=['curb', 'contacts', 'inference', 'pedestrian', 'wedge'], required=True)
    args = parser.parse_args()
    configure_probe_environment()
    os.environ['SIMWORLD_SIGNAL_TRAFFIC_VEHICLES'] = '0'
    os.environ['SIMWORLD_SIGNAL_TRAFFIC_PEDESTRIANS'] = '0'
    ue = RTUnrealCV(port=args.port, resolution=(720, 640))
    ue.pause_simulation()
    comm = RTCommunicator(ue)
    created = []
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def spawn(asset, position):
        name = 'RT_FIX_' + uuid.uuid4().hex[:10]
        ue.spawn_bp_asset('/Game/RealTimeBench/Agent/' + asset + '.' + asset + '_C', name)
        created.append(name)
        ue.set_location(position, name)
        return name

    def agent(position=(20700., 19100., 95.958)):
        name = spawn('BP_RT_Agent', position)
        a = RTAgent(Vector(*position[:2]), Vector(1, 0), Vector(30000, 19100),
                    [Vector(30000, 19100)], 100, comm, SimpleNamespace(model_name='native-probe'),
                    task_edges=[{'node1': [20000, 19100], 'node2': [30000, 19100], 'type': 'sidewalk'}])
        a.name = name
        a.use_action_frames = False
        a.record_action_frames = False
        a._get_traffic_light_snapshot = lambda: {}
        a._sync_first_person_camera = lambda: None
        a.sync_ue()
        return a

    def record(case, passed, **data):
        rows.append({'case': case, 'passed': bool(passed), **data})
        args.output.write_text(json.dumps(rows, indent=2) + '\n')
        print(json.dumps(rows[-1]), flush=True)

    def cleanup():
        for name in created:
            ue.destroy(name)
        created.clear()

    def run_action(a, kind, target=None):
        a.last_action_safety_samples = []
        a._collect_action_safety = True
        a.last_action_type = kind
        a._sample_action_safety('pre_action')
        if kind == 'MOVE':
            a.last_action_start_position = Vector(a.position.x, a.position.y)
            a.move_to(target or Vector(21300, 19100))
        elif kind == 'TURN':
            a.turn_around(30, True)
        else:
            a.wait(2)
        a.sync_ue()
        a._sample_action_safety('post_action')
        feedback, details, _ = a.get_feedback()
        return {'action': kind, 'position': list(map(float, ue.get_location(a.name))),
                'human': details['human'], 'state_human': details['state_human'],
                'object': details['object'], 'total': a.collision_count, 'feedback': feedback}

    try:
        if args.prepare:
            prepare(ue, args.output.parent / 'setup', task_id=19, map_name='map3_15roads')
        if args.suite == 'curb':
            for x, y, tx, ty in [(20367.857, 711.505, 20567.857, 711.505),
                                 (20322.652, 767.301, 20522.652, 767.301),
                                 (20112.111, 670.846, 20504.7622, 747.1682)]:
                a = agent((x, y, 92.15))
                ue.advance_simulation_time(1, 1)
                a.sync_ue()
                a.camera_id = 2
                a.first_person_camera_initialized = True
                a._lock_first_person_actor_base_height()
                a._sync_first_person_camera = RTAgent._sync_first_person_camera.__get__(a, RTAgent)
                a.move_to(Vector(tx, ty))
                position = ue.get_location(a.name).tolist()
                a.wait(1)
                after_wait = ue.get_location(a.name).tolist()
                camera_error = math.hypot(a.camera_location[0] - after_wait[0],
                                          a.camera_location[1] - after_wait[1])
                record('outward_curb', a.position.distance(Vector(tx, ty)) <= .5
                       and abs(after_wait[2] - position[2]) < .5 and camera_error < .5,
                       start=[x, y], target=[tx, ty], position=position,
                       after_wait=after_wait, camera_xy_error_cm=camera_error,
                       accepted_floor_height_cm=a.first_person_actor_base_height_cm,
                       elapsed=a.last_move_elapsed_seconds, stop=a.last_move_stop_reason,
                       settling=a.last_move_curb_settle_attempts)
                cleanup()
        elif args.suite == 'contacts':
            for asset in ('RT_Base_Pedestrian', 'RT_Base_Dog'):
                a = agent()
                spawn(asset, (21200, 19100, 110))
                comm.human_counter_includes_robot_dogs = asset == 'RT_Base_Dog'
                ue.advance_simulation_time(1, 1)
                a.sync_ue()
                trace = [run_action(a, kind) for kind in ('MOVE', 'TURN', 'WAIT', 'MOVE', 'TURN', 'WAIT', 'MOVE')]
                record(asset + '_continuous_contact',
                       trace[0]['human'] == 1 and a.collision_count == 1 and
                       all(row['state_human'] == 1 for row in trace), trace=trace)
                cleanup()
        elif args.suite == 'inference':
            # Fresh native actors exercise first-window resume/creation clocks.
            for trial in range(5):
                a = agent((21500, 19100, 95.958))
                a.camera_id = 2  # created by --prepare
                a.disable_step_evaluation = True
                a.realtime_thinking = True
                a.concurrent_realtime_inference = True
                a.token_based = False
                a.record_output_images = False
                a.get_observation = lambda: {'ego_view': None, 'waypoints': [Vector(21600, 19100)] * 7}
                a._observation_geometry = lambda *args, **kwargs: {}
                def plan(*_):
                    time.sleep(.25)
                    return RTActionSpace(action_type='turn_around', action_param='R10'), .25, 0, 0, {
                        'full_response': 'Action: turn_around\nParam: R10', 'input_images': [], 'response_time': .25}
                a.plan = plan
                timings = []
                a._should_record_step_data = lambda *_: True
                a._record_step_data = lambda step, obs, prompt, *args, **kwargs: timings.append(prompt['timing'])
                a.step('llm')
                t = timings[0]
                record('first_window_and_invalid_output',
                       t['inference_resume_readiness_native_seconds'] > 0 and
                       t['planning_wall_minus_native_seconds'] < .067 and
                       a.invalid_decision_count == 1 and a.decision_trace[-1]['executed_action'] is None,
                       trial=trial, timing=t, invalid_decisions=a.invalid_decision_count)
                cleanup()
        elif args.suite == 'pedestrian':
            a = agent((20000, 18500, 110))
            p = RTPedestrian(Vector(22500, 19500), Vector(-1, 0),
                             [Vector(20700, 19500), Vector(22850, 19500)])
            p.id = 99001; p.speed = 100
            m = object.__new__(WorldManager)
            m.communicator = comm; m.agent = a; m.pedestrians = [p]
            m.current_map_path = str(ROOT / 'data/map3_15roads/progen_world.json')
            m.logger = a.logger
            m._restore_missing_hazard_props(m.current_map_path)
            m.static_obstacles = m._load_static_obstacles()
            comm.spawn_pedestrians([p]); name = comm.get_pedestrian_name(p.id); created.append(name)
            comm.set_pedestrians_waypoints([p]); comm.set_pedestrians_speed([p]); comm.start_pedestrians_simulation([p])
            ue.advance_simulation_time(8, 1)
            blocked = ue.get_location(name).tolist()
            m._remove_parked_scooters_from_pedestrian_lanes()
            comm.set_pedestrians_waypoints([p]); comm.start_pedestrians_simulation([p])
            ue.advance_simulation_time(8, 1)
            after = ue.get_location(name).tolist()
            record('parked_scooter_lane_clearance',
                   any(o['id'] == 'GEN_RT_BP_Scooter_01_714' for o in m.pedestrian_lane_removed_furniture)
                   and blocked[0] - after[0] > 400,
                   before_cleanup=blocked, after_cleanup=after,
                   removed=m.pedestrian_lane_removed_furniture)
        elif args.suite == 'wedge':
            a = agent()
            spawn('RT_Base_Pedestrian', (21200, 19100, 110))
            ue.advance_simulation_time(1, 1); a.sync_ue()
            a._remember_collision_free_state('probe_checkpoint')
            a._wedge_checkpoints = [dict(a.last_collision_free_state)]
            run_action(a, 'MOVE')
            trace = []
            for i in range(10):
                start = a.sim_time_elapsed
                before = Vector(a.position.x, a.position.y)
                run_action(a, 'MOVE')
                a._advance_simulation_time(1.0)  # controlled native thinking interval
                d = {}
                a._update_wedge_recovery(RTActionSpace(action_type='move_to', action_param='1'),
                    'Blocked.', True, execution={'actual_displacement_cm': before.distance(a.position)},
                    collision_details=d, action_sim_started=start)
                trace.append({'attempt': i + 1, 'sim_time': a.sim_time_elapsed, 'recovery': d.get('wedge_recovery')})
            record('ten_blocked_moves_and_native_time', a.wedge_recovery_count == 1 and
                   a.position.distance(Vector(20700, 19100)) < 1,
                   trace=trace, recoveries=a.wedge_recovery_count)
    finally:
        cleanup()
        ue.client.disconnect()
    if not rows or not all(row['passed'] for row in rows):
        raise SystemExit('Native feedback validation failed; inspect ' + str(args.output))


if __name__ == '__main__':
    main()
