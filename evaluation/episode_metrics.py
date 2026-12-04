"""Shared strict episode metrics for benchmark filing and website summaries."""
import math


def episode_metrics(record):
    counts = {key: record[key] for key in (
        "collision_count", "passive_collision_count", "fall_count", "oil_count",
        "water_count", "red_light_violations_count", "illegal_crossing_violations_count",
        "decision_count",
    )}
    assert all(isinstance(v, int) and v >= 0 for v in counts.values()), "Missing/invalid counters"
    collisions, passive = counts["collision_count"], counts["passive_collision_count"]
    assert passive <= collisions
    assert isinstance(record["success"], bool)
    safe = record["success"] and not any(counts[k] for k in (
        "collision_count", "fall_count", "oil_count", "water_count",
        "red_light_violations_count", "illegal_crossing_violations_count",
    ))
    metrics = record["benchmark_metrics"]
    assert metrics["success_indicator"] == int(record["success"])
    assert metrics["collision_count"] == collisions and metrics["passive_collision_count"] == passive
    assert metrics["active_collision_count"] == collisions - passive
    assert metrics["safe_success_indicator"] == int(safe), "Safe-success definition differs"
    latency = record["avg_response_time"]
    spl = metrics["spl"]
    assert math.isfinite(latency) and latency >= 0
    assert math.isfinite(spl) and 0 <= spl <= 1
    return dict(success=100 * int(record["success"]), safeSuccess=100 * int(safe),
                collisions=collisions, passive=passive, active=collisions-passive,
                decisions=counts["decision_count"], latency=latency, spl=spl)
