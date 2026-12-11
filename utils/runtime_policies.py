"""Lightweight shared runtime/manifest policies; no engine or model imports."""

CURB_SETTLE_SECONDS = 0.1
CURB_SETTLE_MIN_RISE_CM = 0.5
CURB_SETTLE_MAX_RISE_CM = 10.0

MOVEMENT_TIMING_POLICY = {
    "version": "swept_segment_native_curb_settle_v4",
    "nominal_speed_cm_s": 200.0,
    "move_duration": "distance / speed plus bounded native curb settling, truncated on contact or persistent block",
    "curb_settle_max_attempts": 1,
    "curb_settle_requested_seconds": CURB_SETTLE_SECONDS,
    "curb_settle_height_rise_range_cm": [CURB_SETTLE_MIN_RISE_CM, CURB_SETTLE_MAX_RISE_CM],
    "stop_on_contact": True,
    "building_collision_rollback": False,
    "native_capsule_sweep": True,
    "movement_sample_interval_s": 0.1,
    "corridor_changes_controller": False,
    "endpoint_teleport": False,
    "post_move_tail_seconds": 0.0,
    "turn_execution": "counter_preserving_in_place_yaw_v1",
}

SCRIPTED_PEDESTRIAN_MOTION_POLICY = {
    "version": "pedestrian_lane_furniture_clearance_v15",
    "parked_scooter_lane_clearance_cm": 250.0,
    "physical_collision_enabled": True,
    "right_hand_lane_offset_cm": 200.0,
    "lane_offset_jitter_cm": 0.0,
    "observed_capsule_blocking_distance_cm": 269.0,
    "minimum_beveled_corner_center_clearance_cm": 282.84,
    "non_loop_return_lane": "opposite_right_hand_lane",
    "minimum_spawn_separation_cm": 325.0,
    "minimum_static_obstacle_separation_cm": 250.0,
    "force_overlapping_spawn_fallback": False,
    "motion_sample_interval_s": 2.0,
    "motion_threshold_cm": 25.0,
    "controller_restart_after_s": 6.0,
    "endpoint_recycle_distance_cm": 125.0,
    "waypoint_reload_strategy": "nearest_forward_segment",
    "in_place_controller_recovery_after_stalled_restarts": 2,
    "destructive_same_name_actor_recreation": False,
    "in_place_recovery_agent_clearance_cm": 325.0,
    "in_place_recovery_actor_clearance_cm": 325.0,
    "local_detour_enabled": True,
    "local_detour_after_stalled_restarts": 1,
    "local_detour_trigger_distance_cm": 450.0,
    "local_detour_static_clearance_cm": 350.0,
    "local_detour_secondary_static_clearance_cm": 100.0,
    "local_detour_forward_clearance_cm": 350.0,
    "local_detour_actor_clearance_cm": 175.0,
    "local_detour_agent_clearance_cm": 325.0,
    "local_detour_sidewalk_or_crosswalk_only": True,
    "local_detour_max_waypoints": 3,
    "controller_heartbeat_scope": "scripted_pedestrian",
    "default_benchmark_speed_cm_s": 100.0,
    "teleport_recovery": False,
}
