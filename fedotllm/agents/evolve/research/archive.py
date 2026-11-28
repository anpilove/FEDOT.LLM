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


def inspect_archive(path, *, source=None):
    """Read old run artifacts or extract a proposal and exact patch with origin."""
    if source is None:
        from ..controller.diagnose import diagnose_run

        return {"archive": True, "diagnosis": diagnose_run(path)}

    import re
    from pathlib import Path

    from ..execution.checkout import source_fingerprint
    from ..execution.patch import apply_patch, parse_unified_hunks
    from ..types import PatchCandidate

    directory = path.absolute()
    if any(part.is_symlink() for part in (directory, *directory.parents)):
        raise ValueError("archive queue must be a nonredirected directory")
    source = source.resolve()
    source_hash = source_fingerprint(source)
    proposals = {}
    for record_path in sorted(directory.glob("*.json")):
        if record_path.name.startswith("._"):
            continue
        if record_path.is_symlink() or not record_path.is_file():
            raise ValueError(f"invalid archived proposal path: {record_path}")
        raw = record_path.read_bytes()
        record = json.loads(raw)
        if not isinstance(record, dict):
            raise ValueError(f"invalid archived proposal: {record_path}")
        proposal_id = str(record.get("candidate_id") or record_path.stem)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", proposal_id):
            raise ValueError(f"invalid archived proposal id: {record_path}")
        if proposal_id in proposals:
            raise ValueError(f"duplicate archived proposal id: {proposal_id}")
        if record.get("source_sha256") not in {None, "", source_hash}:
            raise ValueError(f"archived proposal source mismatch: {record_path}")
        patch_name = str(record.get("patch") or record_path.with_suffix(".patch").name)
        patch_path = directory / patch_name
        if (
            patch_name != Path(patch_name).name
            or patch_path.is_symlink()
            or not patch_path.is_file()
        ):
            raise ValueError(f"invalid archived proposal patch: {patch_path}")
        data = patch_path.read_bytes()
        patch_hash = hashlib.sha256(data).hexdigest()
        if record.get("patch_sha256") not in {None, "", patch_hash}:
            raise ValueError(f"archived proposal patch hash mismatch: {patch_path}")
        patch = data.decode("utf-8")
        try:
            edits = parse_unified_hunks(patch, source=source)
        except ValueError as exc:
            raise ValueError(
                f"invalid archived proposal patch {patch_path}: {exc}"
            ) from exc
        file_path = str(record.get("file_path") or edits[0].file_path)
        if file_path not in {edit.file_path for edit in edits}:
            raise ValueError(
                f"archived proposal file differs from its patch: {record_path}"
            )
        hypothesis = record.get("hypothesis") or {}
        if not isinstance(hypothesis, dict):
            raise ValueError(f"invalid archived proposal hypothesis: {record_path}")
        candidate = PatchCandidate(proposal_id, file_path, edits=edits)
        diagnostics = []
        if not apply_patch(source, candidate, diagnostics=diagnostics, dry_run=True):
            raise ValueError(
                f"archived patch does not apply: {patch_path}: {diagnostics}"
            )
        proposals[proposal_id] = {
            "proposal_id": proposal_id,
            "file_path": file_path,
            "hypothesis": hypothesis,
            "patch": patch,
            "origin": {
                "proposal_path": str(record_path),
                "proposal_sha256": hashlib.sha256(raw).hexdigest(),
                "patch_path": str(patch_path),
                "patch_sha256": patch_hash,
                "recorded_source_sha256": record.get("source_sha256"),
                "validated_against_source_sha256": source_hash,
            },
        }
    if not proposals:
        raise ValueError("archive queue contains no proposals")
    return {"archive": True, "proposals": list(proposals.values())}
