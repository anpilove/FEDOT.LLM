"""Autonomous Continuous-Improvement Campaign Controller for EvolveAgent.

Automates the full multi-round loop without human intervention:
  1. Optional AutoMLRadar refresh (fresh arXiv/OpenAlex papers & releases)
  2. EvolveAgent round on top of ``current_champion_root`` (Stage 0 + Wiring Gate + L0 Audit)
  3. Orthogonal Auto-Stacker: composes non-overlapping clean L0-PASS patches cleanly
  4. Paired same-hardware DEV evaluation (local or remote SSH cluster queue)
  5. Strict promotion gate -> freeze new champion + update anonymized DEV feedback
  6. Checkpoint ``campaign_state.json`` & repeat until budget / round / plateau limit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Callable


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def py_tree_sha256(fedot_root: Path) -> str:
    """Deterministic SHA-256 fingerprint of all ``fedot/**/*.py`` source files."""
    root = Path(fedot_root).resolve()
    fedot_dir = root / "fedot"
    h = hashlib.sha256()
    if not fedot_dir.is_dir():
        return hashlib.sha256(str(root).encode("utf-8")).hexdigest()
    for p in sorted(
        (x for x in fedot_dir.rglob("*.py") if x.is_file() and "__pycache__" not in x.parts),
        key=lambda x: x.relative_to(root).as_posix(),
    ):
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8") + b"\x00" + p.read_bytes() + b"\x00")
    return h.hexdigest()


def load_forbidden_dataset_names(registry_path: Path) -> set[str]:
    """Load all non-DEV dataset names from ``dataset_registry.json`` that must never leak to EvolveAgent."""
    forbidden: set[str] = {"tabarena", "beyondarena", "sealed_mvp_1h"}
    if not registry_path.is_file():
        return forbidden
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    tiers = data.get("tiers") or {}
    for tier_name, tier_obj in tiers.items():
        if tier_name.startswith("dev"):
            continue
        for ds in (tier_obj.get("datasets") or []):
            name = str(ds.get("dataset_name") or "").strip()
            if len(name) >= 4:
                forbidden.add(name.lower())
    return forbidden


def assert_no_leakage(text: str, forbidden_names: set[str]) -> list[str]:
    """Return any forbidden benchmark/sealed identifiers found in ``text``."""
    lowered = (text or "").lower()
    hits: list[str] = []
    for name in sorted(forbidden_names):
        if len(name) < 4:
            continue
        if re.search(rf"(?<![a-z0-9_]){re.escape(name)}(?![a-z0-9_])", lowered):
            hits.append(name)
    return hits


def select_orthogonal_candidates(
    archive_path: Path,
    nodes_dir: Path,
    *,
    max_layers: int = 3,
    require_auditor_pass: bool = True,
) -> list[dict[str, Any]]:
    """Select clean, non-overlapping candidates from a completed EvolveAgent round.

    Candidates are ranked by ``fast_eval.mean_relative_gain_pct`` (ties broken by
    discovery order) and greedily filtered so no two selected patches touch the
    same file path.
    """
    if not archive_path.is_file():
        return []
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    raw_nodes = archive.get("nodes") or []
    eligible: list[tuple[float, int, dict[str, Any]]] = []
    for idx, node in enumerate(raw_nodes):
        nid = str(node.get("node_id") or "")
        if not nid.startswith("node-"):
            continue
        if node.get("status") != "evaluated_fast":
            continue
        if not node.get("stage0_pass", False):
            continue
        if require_auditor_pass and str(node.get("auditor_verdict") or "").upper() != "PASS":
            continue
        patch_path = nodes_dir / nid / "patch.diff"
        if not patch_path.is_file() or not patch_path.read_text(encoding="utf-8", errors="ignore").strip():
            continue
        paths = [str(p).strip() for p in (node.get("changed_paths") or []) if str(p).strip()]
        if not paths:
            continue
        fe = node.get("fast_eval") or {}
        gain = fe.get("mean_relative_gain_pct")
        score = float(gain) if isinstance(gain, (int, float)) else 0.0
        # Slight penalty for fast-eval regressions so neutral/positive patches lead
        if score < -1.0:
            continue
        eligible.append(
            (
                score,
                -idx,
                {
                    "node_id": nid,
                    "title": str(node.get("title") or ""),
                    "niche": str(node.get("niche") or ""),
                    "changed_paths": paths,
                    "patch_path": str(patch_path),
                    "fast_gain_pct": score,
                },
            )
        )

    eligible.sort(key=lambda item: (item[0], item[1]), reverse=True)
    chosen: list[dict[str, Any]] = []
    used_files: set[str] = set()
    for _, _, cand in eligible:
        if len(chosen) >= max_layers:
            break
        c_paths = set(cand["changed_paths"])
        if c_paths & used_files:
            continue
        chosen.append(cand)
        used_files.update(c_paths)
    return chosen


def compose_orthogonal_stack(
    base_fedot_root: Path,
    candidates: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Apply clean orthogonal patches onto a copy of ``base_fedot_root`` into ``out_dir``."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(
        base_fedot_root,
        out_dir,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
    )
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for cand in candidates:
        patch_file = Path(cand["patch_path"])
        # Normalize CRLF -> LF on target files to avoid GNU patch hunk mismatches
        for rel in cand.get("changed_paths") or []:
            fpath = out_dir / rel
            if fpath.is_file():
                raw = fpath.read_bytes()
                if b"\r\n" in raw:
                    fpath.write_bytes(raw.replace(b"\r\n", b"\n"))
        dry = subprocess.run(
            ["patch", "-d", str(out_dir), "-p1", "--dry-run", "--batch", "--forward"],
            input=patch_file.read_bytes(),
            capture_output=True,
        )
        if dry.returncode != 0:
            skipped.append({**cand, "reason": dry.stderr.decode("utf-8", errors="ignore")[:300]})
            continue
        res = subprocess.run(
            ["patch", "-d", str(out_dir), "-p1", "--batch", "--forward"],
            input=patch_file.read_bytes(),
            capture_output=True,
        )
        if res.returncode != 0:
            skipped.append({**cand, "reason": res.stderr.decode("utf-8", errors="ignore")[:300]})
            continue
        applied.append(cand)

    return {
        "out_dir": str(out_dir),
        "applied_layers": applied,
        "skipped_layers": skipped,
        "py_tree_sha256": py_tree_sha256(out_dir),
    }


def _relative_gain_pct(new_val: float, old_val: float, higher_is_better: bool) -> float:
    if old_val == 0:
        return 0.0
    if higher_is_better:
        return (new_val - old_val) / abs(old_val) * 100.0
    return (old_val - new_val) / abs(old_val) * 100.0


def evaluate_paired_promotion(
    baseline_results: dict[str, dict[str, Any]],
    candidate_results: dict[str, dict[str, Any]],
    *,
    min_mean_gain_pct: float = 0.25,
    min_iqm_gain_pct: float = 0.0,
    max_single_regression_pct: float = -5.0,
    tie_eps_pct: float = 0.05,
) -> dict[str, Any]:
    """Strict same-hardware paired promotion decision (0 errors, 0 timeouts, positive mean & IQM)."""
    common_keys = sorted(set(baseline_results.keys()) & set(candidate_results.keys()))
    if not common_keys:
        return {
            "decision": "REJECT",
            "reason": "No overlapping paired tasks between baseline and candidate.",
            "n_pairs": 0,
            "errors": 0,
            "timeouts": 0,
        }

    gains: list[float] = []
    per_task: list[dict[str, Any]] = []
    errors = 0
    timeouts = 0
    wins = ties = losses = 0

    for key in common_keys:
        b = baseline_results[key]
        c = candidate_results[key]
        if c.get("timed_out"):
            timeouts += 1
        if c.get("error") or c.get("metric") is None:
            errors += 1
            per_task.append(
                {
                    "key": key,
                    "task_type": str(b.get("task") or "unknown"),
                    "gain_pct": None,
                    "error": str(c.get("error") or "missing metric")[:200],
                    "timed_out": bool(c.get("timed_out")),
                }
            )
            continue
        if b.get("metric") is None:
            continue
        hib = bool(b.get("higher_is_better", True))
        g = _relative_gain_pct(float(c["metric"]), float(b["metric"]), hib)
        gains.append(g)
        if abs(g) <= tie_eps_pct:
            ties += 1
        elif g > 0:
            wins += 1
        else:
            losses += 1
        per_task.append(
            {
                "key": key,
                "task_type": str(b.get("task") or "unknown"),
                "gain_pct": round(g, 4),
                "wall_seconds": round(float(c.get("wall_seconds") or 0.0), 1),
                "error": None,
                "timed_out": False,
            }
        )

    if errors > 0 or timeouts > 0 or not gains:
        return {
            "decision": "REJECT",
            "reason": f"Candidate failed reliability gate: errors={errors}, timeouts={timeouts}.",
            "n_pairs": len(common_keys),
            "n_valid": len(gains),
            "errors": errors,
            "timeouts": timeouts,
            "per_task": per_task,
        }

    s = sorted(gains)
    n = len(s)
    mean_g = statistics.mean(s)
    med_g = statistics.median(s)
    q1 = n // 4
    q3 = n - q1
    iqm_g = statistics.mean(s[q1:q3]) if q3 > q1 else mean_g
    worst_g = s[0]
    l1o_min = min((sum(s) - x) / (n - 1) for x in s) if n >= 2 else mean_g

    reasons: list[str] = []
    if mean_g < min_mean_gain_pct:
        reasons.append(f"mean_gain={mean_g:+.2f}% < {min_mean_gain_pct:+.2f}%")
    if iqm_g < min_iqm_gain_pct:
        reasons.append(f"iqm_gain={iqm_g:+.2f}% < {min_iqm_gain_pct:+.2f}%")
    if worst_g < max_single_regression_pct:
        reasons.append(f"worst_task={worst_g:+.2f}% < {max_single_regression_pct:+.2f}%")

    decision = "PROMOTE" if not reasons else "REJECT"
    return {
        "decision": decision,
        "reason": "Clean paired improvement across DEV tasks." if decision == "PROMOTE" else "; ".join(reasons),
        "n_pairs": len(common_keys),
        "n_valid": n,
        "errors": 0,
        "timeouts": 0,
        "wtl": f"{wins}/{ties}/{losses}",
        "mean_gain_pct": round(mean_g, 4),
        "median_gain_pct": round(med_g, 4),
        "iqm_gain_pct": round(iqm_g, 4),
        "l1o_min_pct": round(l1o_min, 4),
        "worst_task_gain_pct": round(worst_g, 4),
        "per_task": per_task,
    }


def render_anonymized_round_feedback(
    round_idx: int,
    applied_layers: list[dict[str, Any]],
    verdict: dict[str, Any],
    *,
    forbidden_names: set[str] | None = None,
) -> str:
    """Render strictly anonymized DEV-only feedback block for the next EvolveAgent round."""
    layer_labels = ", ".join(f"{x['node_id']} ({x['title'][:55]})" for x in applied_layers) or "none"
    lines = [
        f"### Autonomous Campaign Round {round_idx} Verdict: **{verdict['decision']}**",
        f"- Reason: {verdict.get('reason')}",
        f"- Layers evaluated: {layer_labels}",
    ]
    if verdict.get("n_valid"):
        lines.append(
            f"- Paired DEV metrics (`n={verdict['n_valid']}`, `err={verdict['errors']}`, "
            f"`to={verdict['timeouts']}`): W/T/L `{verdict.get('wtl')}`, "
            f"Mean `{verdict.get('mean_gain_pct'):+.2f}%`, "
            f"Median `{verdict.get('median_gain_pct'):+.2f}%`, "
            f"IQM `{verdict.get('iqm_gain_pct'):+.2f}%`, "
            f"Worst `{verdict.get('worst_task_gain_pct'):+.2f}%`."
        )
    by_type: dict[str, list[float]] = {}
    for row in verdict.get("per_task") or []:
        if row.get("gain_pct") is not None:
            by_type.setdefault(str(row.get("task_type") or "unknown"), []).append(float(row["gain_pct"]))
    for ttype, vals in sorted(by_type.items()):
        lines.append(
            f"  - `dev_{ttype}` (`n={len(vals)}`): mean `{statistics.mean(vals):+.2f}%`, "
            f"min `{min(vals):+.2f}%`, max `{max(vals):+.2f}%`"
        )
    text = "\n".join(lines) + "\n"
    if forbidden_names:
        leaks = assert_no_leakage(text, forbidden_names)
        if leaks:
            raise ValueError(f"Leakage guard blocked forbidden identifiers in feedback: {leaks}")
    return text


@dataclass
class CampaignConfig:
    campaign_dir: Path
    initial_fedot_root: Path
    repo_root: Path
    max_rounds: int = 5
    max_campaign_cost_usd: float = 15.0
    max_stale_rounds: int = 2
    max_stack_layers: int = 3
    model: str = "deepseek/deepseek-v4.1-flash"
    auditor_model: str = "openai/gpt-4.1-mini"
    drafts: int = 5
    waves: int = 3
    cpus: int = 4
    fast_seconds: int = 35
    full_seconds: int = 45
    min_mean_gain_pct: float = 0.25
    min_iqm_gain_pct: float = 0.0
    max_single_regression_pct: float = -5.0
    radar_interval: int = 2
    seed_context_path: Path | None = None
    seed_harness_state: Path | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


class AutonomousCampaign:
    """Checkpointed multi-round autonomous EvolveAgent campaign driver."""

    def __init__(
        self,
        config: CampaignConfig,
        *,
        round_runner: Callable[[int, Path, Path, Path, Path], dict[str, Any]] | None = None,
        paired_evaluator: Callable[[int, Path, Path], tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]] | None = None,
    ):
        self.cfg = config
        self.cfg.campaign_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.cfg.campaign_dir / "campaign_state.json"
        self.context_path = self.cfg.campaign_dir / "campaign_dev_context.md"
        self.champions_dir = self.cfg.campaign_dir / "champions"
        self.champions_dir.mkdir(parents=True, exist_ok=True)
        self.forbidden_names = load_forbidden_dataset_names(self.cfg.repo_root / "dataset_registry.json")
        self._round_runner = round_runner or self._default_round_runner
        self._paired_evaluator = paired_evaluator
        self.state = self._load_or_init_state()

    def _load_or_init_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        champ0 = self.champions_dir / "champion_r0"
        if not champ0.exists():
            shutil.copytree(
                self.cfg.initial_fedot_root,
                champ0,
                ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
            )
        if not self.context_path.exists():
            seed_txt = ""
            if self.cfg.seed_context_path and self.cfg.seed_context_path.is_file():
                seed_txt = self.cfg.seed_context_path.read_text(encoding="utf-8")
            leaks = assert_no_leakage(seed_txt, self.forbidden_names)
            if leaks:
                raise ValueError(f"Seed context contains forbidden dataset names: {leaks}")
            self.context_path.write_text(
                seed_txt or "## Autonomous EvolveAgent Campaign (DEV-only, zero external leakage)\n",
                encoding="utf-8",
            )
        state = {
            "created_utc": _utc_now(),
            "updated_utc": _utc_now(),
            "status": "initialized",
            "completed_rounds": 0,
            "stale_rounds": 0,
            "total_cost_usd": 0.0,
            "current_champion_root": str(champ0),
            "current_champion_sha256": py_tree_sha256(champ0),
            "champion_history": [
                {
                    "round": 0,
                    "root": str(champ0),
                    "py_tree_sha256": py_tree_sha256(champ0),
                    "layers": [],
                }
            ],
            "rounds": [],
        }
        self._save_state(state)
        return state

    def _save_state(self, state: dict[str, Any] | None = None) -> None:
        st = state if state is not None else self.state
        st["updated_utc"] = _utc_now()
        self.state_path.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")

    def _default_round_runner(
        self,
        round_idx: int,
        round_dir: Path,
        champion_root: Path,
        context_path: Path,
        harness_state_path: Path,
    ) -> dict[str, Any]:
        round_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "fedotllm.evolve_agent",
            "--run",
            str(round_dir),
            "--agent-type",
            "evolve",
            "--mode",
            "general",
            "--suite",
            "openml_v2",
            "--fedot-root",
            str(champion_root),
            "--model",
            self.cfg.model,
            "--auditor-model",
            self.cfg.auditor_model,
            "--drafts",
            str(self.cfg.drafts),
            "--waves",
            str(self.cfg.waves),
            "--fast-only-gate",
            "--top-k-export",
            "6",
            "--cpus",
            str(self.cfg.cpus),
            "--fast-seconds",
            str(self.cfg.fast_seconds),
            "--full-seconds",
            str(self.cfg.full_seconds),
            "--max-cost",
            str(max(0.5, round(self.cfg.max_campaign_cost_usd - float(self.state["total_cost_usd"]), 2))),
            "--skip-route-check",
            "--extra-profile",
            str(context_path),
        ]
        if harness_state_path.is_file():
            cmd.extend(["--harness-state", str(harness_state_path)])
        log_path = round_dir / "agent.log"
        with log_path.open("w", encoding="utf-8") as log_fh:
            proc = subprocess.run(
                cmd,
                cwd=str(self.cfg.repo_root),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
            )
        res_file = round_dir / "result.json"
        cost = 0.0
        for tdir in (round_dir / "trace", round_dir / "trace_auditor"):
            if not tdir.is_dir():
                continue
            for tf in tdir.glob("*.json*"):
                for line in (
                    tf.read_text(encoding="utf-8", errors="ignore").splitlines()
                    if tf.suffix == ".jsonl"
                    else [tf.read_text(encoding="utf-8", errors="ignore")]
                ):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    u = obj.get("usage") or {}
                    cost += float(obj.get("cost_usd") or u.get("cost") or u.get("cost_usd") or 0.0)
        return {
            "returncode": proc.returncode,
            "result_exists": res_file.is_file(),
            "cost_usd": round(cost, 6),
        }

    def run(self) -> dict[str, Any]:
        """Run rounds continuously until ``max_rounds``, budget cap, plateau, or ``STOP`` file."""
        stop_file = self.cfg.campaign_dir / "STOP"
        harness_path = self.cfg.campaign_dir / "harness_state.json"
        if not harness_path.is_file() and self.cfg.seed_harness_state and self.cfg.seed_harness_state.is_file():
            shutil.copy2(self.cfg.seed_harness_state, harness_path)

        while int(self.state["completed_rounds"]) < int(self.cfg.max_rounds):
            if stop_file.is_file():
                self.state["status"] = "stopped_by_user_file"
                self._save_state()
                break
            if float(self.state["total_cost_usd"]) >= float(self.cfg.max_campaign_cost_usd):
                self.state["status"] = "stopped_budget_cap"
                self._save_state()
                break
            if int(self.state["stale_rounds"]) >= int(self.cfg.max_stale_rounds):
                self.state["status"] = "stopped_plateau"
                self._save_state()
                break

            round_idx = int(self.state["completed_rounds"]) + 1
            round_dir = self.cfg.campaign_dir / f"round{round_idx}"
            champ_root = Path(self.state["current_champion_root"])
            self.state["status"] = f"running_round_{round_idx}"
            self._save_state()

            run_info = self._round_runner(round_idx, round_dir, champ_root, self.context_path, harness_path)
            self.state["total_cost_usd"] = round(
                float(self.state["total_cost_usd"]) + float(run_info.get("cost_usd") or 0.0), 6
            )

            # Persist updated harness_state.json if the round produced one
            round_harness = round_dir / "harness_state.json"
            if round_harness.is_file():
                shutil.copy2(round_harness, harness_path)

            selected = select_orthogonal_candidates(
                round_dir / "archive.json",
                round_dir / "nodes",
                max_layers=self.cfg.max_stack_layers,
            )
            round_record: dict[str, Any] = {
                "round": round_idx,
                "started_from_sha256": self.state["current_champion_sha256"],
                "cost_usd": float(run_info.get("cost_usd") or 0.0),
                "selected_candidates": selected,
                "stack": None,
                "verdict": None,
                "promoted": False,
            }

            if not selected:
                round_record["verdict"] = {"decision": "REJECT", "reason": "No eligible L0-PASS candidates in round."}
                self.state["stale_rounds"] = int(self.state["stale_rounds"]) + 1
            else:
                stack_dir = round_dir / "composed_candidate"
                stack_info = compose_orthogonal_stack(champ_root, selected, stack_dir)
                round_record["stack"] = stack_info
                if not stack_info["applied_layers"]:
                    round_record["verdict"] = {"decision": "REJECT", "reason": "No candidate patches applied cleanly."}
                    self.state["stale_rounds"] = int(self.state["stale_rounds"]) + 1
                elif self._paired_evaluator is None:
                    round_record["verdict"] = {
                        "decision": "PENDING_CLUSTER_EVAL",
                        "reason": "Composed stack exported; attach a paired_evaluator or --ssh-host for automatic promotion.",
                    }
                    self.state["stale_rounds"] = int(self.state["stale_rounds"]) + 1
                else:
                    base_res, cand_res = self._paired_evaluator(round_idx, champ_root, stack_dir)
                    # If an earlier round promoted a new champion, compare strictly against that champion's DEV results
                    active_base_file = self.state.get("current_champion_dev_results")
                    if active_base_file and Path(active_base_file).is_file():
                        try:
                            base_res = json.loads(Path(active_base_file).read_text(encoding="utf-8"))
                        except Exception:
                            pass
                    verdict = evaluate_paired_promotion(
                        base_res,
                        cand_res,
                        min_mean_gain_pct=self.cfg.min_mean_gain_pct,
                        min_iqm_gain_pct=self.cfg.min_iqm_gain_pct,
                        max_single_regression_pct=self.cfg.max_single_regression_pct,
                    )
                    round_record["verdict"] = verdict
                    fb = render_anonymized_round_feedback(
                        round_idx,
                        stack_info["applied_layers"],
                        verdict,
                        forbidden_names=self.forbidden_names,
                    )
                    with self.context_path.open("a", encoding="utf-8") as fh:
                        fh.write("\n" + fb)

                    if verdict["decision"] == "PROMOTE":
                        new_champ = self.champions_dir / f"champion_r{round_idx}"
                        if new_champ.exists():
                            shutil.rmtree(new_champ)
                        shutil.copytree(
                            stack_dir,
                            new_champ,
                            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
                        )
                        new_sha = py_tree_sha256(new_champ)
                        dev_snap = self.champions_dir / f"champion_r{round_idx}_dev_results.json"
                        dev_snap.write_text(json.dumps(cand_res, indent=2, ensure_ascii=False), encoding="utf-8")
                        self.state["current_champion_root"] = str(new_champ)
                        self.state["current_champion_sha256"] = new_sha
                        self.state["current_champion_dev_results"] = str(dev_snap)
                        self.state["stale_rounds"] = 0
                        round_record["promoted"] = True
                        self.state["champion_history"].append(
                            {
                                "round": round_idx,
                                "root": str(new_champ),
                                "py_tree_sha256": new_sha,
                                "layers": [x["node_id"] for x in stack_info["applied_layers"]],
                                "verdict_summary": {
                                    "wtl": verdict.get("wtl"),
                                    "mean_gain_pct": verdict.get("mean_gain_pct"),
                                    "iqm_gain_pct": verdict.get("iqm_gain_pct"),
                                },
                            }
                        )
                    else:
                        self.state["stale_rounds"] = int(self.state["stale_rounds"]) + 1

            self.state["rounds"].append(round_record)
            self.state["completed_rounds"] = round_idx
            self._save_state()

        if str(self.state["status"]).startswith("running_"):
            self.state["status"] = "completed_max_rounds"
            self._save_state()
        return self.state
