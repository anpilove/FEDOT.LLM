"""Read-only analysis of the archived v19 comparison matrix."""

from collections import Counter, defaultdict
import hashlib
import json
import math


def summarize_archive(path):
    raw = path.read_bytes()
    report = json.loads(raw)
    if report.get("audit_kind") != "composite_terminal_campaign_after_scoped_recovery":
        raise ValueError("expected a v19 terminal composite audit")
    rows = report["pairs"]
    if not rows or len(rows) != report["counts"]["expected_pairs"]:
        raise ValueError("incomplete v19 comparison matrix")

    seen = set()
    stock = defaultdict(dict)
    patches = set()
    families = defaultdict(Counter)
    wins = Counter()
    regressions = defaultdict(Counter)
    symmetric_losses = Counter()
    dataset_statuses = defaultdict(set)
    within_win_margin = 0
    official = Counter()
    sensitivity = Counter()
    for row in rows:
        task = row["task_id"]
        pair = (row["proposal"], task)
        if pair in seen:
            raise ValueError(f"duplicate proposal/dataset pair: {pair}")
        seen.add(pair)
        baseline, patch = row["stock"], row["patch"]
        if not (baseline["valid"] is True and patch["valid"] is True):
            raise ValueError(f"incomplete measurement for {pair}")
        stock_id = baseline["physical_worker_invocation_id"]
        patch_id = patch["physical_worker_invocation_id"]
        if not stock_id or not patch_id:
            raise ValueError(f"missing physical worker for {pair}")
        baseline_score = float(baseline["score"])
        delta = float(row["delta"])
        margin = float(row["metric_contract"]["min_delta"])
        if not all(map(math.isfinite, (baseline_score, delta, margin))) or margin <= 0:
            raise ValueError(f"invalid metric for {pair}")
        if stock_id in stock[task] and stock[task][stock_id] != baseline_score:
            raise ValueError(f"inconsistent score for stock worker {stock_id}")
        stock[task][stock_id] = baseline_score
        patches.add(patch_id)
        status = row["status"]
        if status not in {"improved", "regressed", "not_improved"}:
            raise ValueError(f"unsupported v19 terminal status: {status}")
        dataset_statuses[task].add(status)
        if status == "regressed":
            regressions[row["proposal"]][row["problem"]] += 1
            within_win_margin += abs(delta) < margin
        official[status] += 1
        families[row["problem"]][status] += 1
        if status == "improved":
            wins[task] += 1
        if delta >= margin:
            sensitivity["improved"] += 1
        elif delta <= -margin:
            sensitivity["regressed"] += 1
            symmetric_losses[row["proposal"]] += 1
        else:
            sensitivity["within_margin"] += 1

    proposals = {proposal for proposal, _ in seen}
    if len(seen) != len(proposals) * len(stock):
        raise ValueError("incomplete proposal/dataset comparison matrix")

    return {
        "artifact_sha256": hashlib.sha256(raw).hexdigest(),
        "pairs": len(seen),
        "datasets": len(stock),
        "proposals": len(proposals),
        "historical_outcomes": dict(official),
        "historical_by_family": {
            family: dict(counts) for family, counts in families.items()
        },
        "regressions_inside_win_margin": within_win_margin,
        "regressions_by_proposal_family": {
            p: dict(regressions[p]) for p in sorted(proposals)
        },
        "symmetric_losses_by_proposal": {
            p: symmetric_losses[p] for p in sorted(proposals)
        },
        "only_not_improved_datasets": sorted(
            task
            for task, statuses in dataset_statuses.items()
            if statuses == {"not_improved"}
        ),
        "wins_by_dataset": dict(wins.most_common()),
        "physical_stock_invocations": len(
            {key for sources in stock.values() for key in sources}
        ),
        "physical_patch_invocations": len(patches),
        "stock_scores_on_repeated_datasets": {
            task: list(sources.values())
            for task, sources in stock.items()
            if len(sources) > 1
        },
        "symmetric_sensitivity": dict(sensitivity),
    }
