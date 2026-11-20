"""Physical launch counts for one complete two-revision study."""

from collections import Counter


def study_plan(protocol):
    counts = Counter(binding.role for binding in protocol.datasets)
    seeds = len(protocol.seeds)
    sides = {
        "calibration": 2 * seeds * counts["calibration"],
        "dev_profile": seeds * counts["dev"],
        "dev": 4 * seeds * counts["dev"],
        "selection": 4 * seeds * counts["selection"],
        "final": 2 * seeds * counts["final"],
    }
    total = sum(sides.values())
    return {
        "study_id": protocol.study_id,
        "mode": protocol.mode,
        "protocol_hash": protocol.hash,
        "physical_sides": sides,
        "side_count": total,
        "side_timeout_hours": total * protocol.profile.timeout_seconds / 3600,
        "side_timeout_cpu_hours": total
        * protocol.profile.timeout_seconds
        * protocol.profile.n_jobs_per_job
        / 3600,
        "native_search_hours": total
        * protocol.profile.fedot_search_budget_seconds
        / 3600,
        "watchdog_worker_hours": total * protocol.profile.watchdog_seconds / 3600,
        "reserved_final": protocol.limits.reserved_final.to_dict(),
        "configured_limits": protocol.limits.total.to_dict(),
    }
