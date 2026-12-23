"""MAP-Elites archive with The Ladder margin, anti-cycling guard, and Meta-Scratchpad."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b", re.IGNORECASE)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _diff_lines(patch_diff: str) -> tuple[list[str], list[str]]:
    added: list[str] = []
    removed: list[str] = []
    for line in patch_diff.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+"):
            stripped = line[1:].strip()
            if stripped and not stripped.startswith("#"):
                added.append(stripped)
        elif line.startswith("-"):
            stripped = line[1:].strip()
            if stripped and not stripped.startswith("#"):
                removed.append(stripped)
    return added, removed


def _strip_numbers(line: str) -> str:
    return _NUM_RE.sub("<NUM>", line)


def _eval_hpo_valid_totals(ev: dict[str, Any] | None) -> tuple[int, int]:
    """Return (candidate_hpo_valid, stock_hpo_valid) from an eval report."""
    if not isinstance(ev, dict):
        return 0, 0
    cand = ev.get("candidate_hpo_valid_evals")
    stock = ev.get("stock_hpo_valid_evals")
    if cand is not None or stock is not None:
        return int(cand or 0), int(stock or 0)
    tasks = ev.get("tasks")
    if isinstance(tasks, dict):
        c_sum = sum(int(t.get("candidate_hpo_valid_evals") or 0) for t in tasks.values() if isinstance(t, dict))
        s_sum = sum(int(t.get("stock_hpo_valid_evals") or 0) for t in tasks.values() if isinstance(t, dict))
        return c_sum, s_sum
    return 0, 0


def _is_strong_hpo_recovery(ev: dict[str, Any] | None) -> bool:
    """True when candidate materially restores valid HPO evals vs stock."""
    if not isinstance(ev, dict):
        return False
    cand_v, stock_v = _eval_hpo_valid_totals(ev)
    mean_g = ev.get("mean_relative_gain_pct")
    if mean_g is None or float(mean_g) < -0.25:
        return False
    return cand_v >= max(20, int(stock_v * 1.5))


class SolutionArchive:
    """Persistent MAP-Elites tree of candidate FEDOT revisions and distilled research lessons."""

    def __init__(self, run_dir: Path, *, min_improvement_margin: float = 0.5):
        self.run_dir = Path(run_dir).resolve()
        self.nodes_dir = self.run_dir / "nodes"
        self.archive_path = self.run_dir / "archive.json"
        self.scratchpad_path = self.run_dir / "meta_scratchpad.md"
        self.min_improvement_margin = float(min_improvement_margin)
        self.nodes_dir.mkdir(parents=True, exist_ok=True)
        if self.archive_path.is_file():
            state = json.loads(self.archive_path.read_text(encoding="utf-8"))
            self.nodes: list[dict[str, Any]] = state.get("nodes", [])
            self.best_node_id: str | None = state.get("best_node_id")
            self.elites_by_niche: dict[str, str] = state.get("elites_by_niche", {})
        else:
            self.nodes = []
            self.best_node_id = None
            self.elites_by_niche = {}
            self._save()

    def _save(self) -> None:
        payload = {
            "best_node_id": self.best_node_id,
            "elites_by_niche": self.elites_by_niche,
            "min_improvement_margin": self.min_improvement_margin,
            "nodes": self.nodes,
        }
        _atomic_write_text(
            self.archive_path, json.dumps(payload, indent=2, ensure_ascii=False)
        )

    def _node_full_gain(self, node_id: str | None) -> float | None:
        if not node_id:
            return None
        node = self.get_node_summary(node_id)
        if not node or not node.get("full_eval"):
            return None
        return node["full_eval"].get("mean_relative_gain_pct")

    @staticmethod
    def _is_auditor_rejected(
        auditor_verdict: str | None,
        auditor_report: dict[str, Any] | None = None,
    ) -> bool:
        """Fail-closed check: reject BLOCK, AUDIT_ERROR, unknown verdicts, or fallback=True."""
        if auditor_verdict is not None and str(auditor_verdict).strip().upper() != "PASS":
            return True
        if isinstance(auditor_report, dict):
            if bool(auditor_report.get("fallback")):
                return True
            rep_verdict = auditor_report.get("verdict")
            if rep_verdict is not None and str(rep_verdict).strip().upper() != "PASS":
                return True
        return False

    def _passes_generalization_gate(
        self,
        stage0_pass: bool | None,
        full_eval: dict[str, Any] | None,
        *,
        auditor_verdict: str | None = None,
        auditor_report: dict[str, Any] | None = None,
    ) -> bool:
        if self._is_auditor_rejected(auditor_verdict, auditor_report):
            return False
        if stage0_pass is False:
            return False
        if not full_eval or not full_eval.get("all_valid"):
            return False
        gain = full_eval.get("mean_relative_gain_pct")
        rt = full_eval.get("mean_runtime_ratio")
        min_gain = full_eval.get("min_task_gain_pct")
        median_gain = full_eval.get("median_relative_gain_pct")
        iqm_gain = full_eval.get("iqm_relative_gain_pct")
        l1o_min = full_eval.get("l1o_min_mean_gain_pct")
        evolved_gain = full_eval.get("mean_gain_on_evolved_tasks_pct")
        stock_evo_cnt = full_eval.get("stock_evolution_ran_count")
        wins = full_eval.get("wins")
        ties = full_eval.get("ties")
        losses = full_eval.get("losses")
        if gain is None or rt is None:
            return False
        if gain <= 0.0 or rt > 1.25:
            return False
        if min_gain is not None and min_gain < -2.5:
            return False
        # Anti-outlier robustness: reject single-task spikes with negative median/IQM or unstable L1O
        if median_gain is not None and median_gain <= 0.0:
            return False
        if iqm_gain is not None and iqm_gain <= 0.0:
            return False
        if l1o_min is not None and l1o_min <= -0.25:
            return False
        if wins is not None and losses is not None:
            n_scored = int(wins) + int(ties or 0) + int(losses)
            if n_scored >= 4 and (int(wins) + int(losses)) > 0 and int(wins) <= int(losses):
                return False
        if (
            stock_evo_cnt is not None
            and int(stock_evo_cnt) > 0
            and evolved_gain is not None
            and evolved_gain <= 0.0
        ):
            return False
        return True

    def _qualifies_as_best(
        self,
        stage0_pass: bool | None,
        full_eval: dict[str, Any] | None,
        *,
        auditor_verdict: str | None = None,
        auditor_report: dict[str, Any] | None = None,
    ) -> bool:
        """The Ladder rule: promote only when beating current best by >= min_improvement_margin."""
        if not self._passes_generalization_gate(
            stage0_pass,
            full_eval,
            auditor_verdict=auditor_verdict,
            auditor_report=auditor_report,
        ):
            return False
        gain = full_eval["mean_relative_gain_pct"]
        current_best = self._node_full_gain(self.best_node_id)
        if current_best is None:
            return gain > self.min_improvement_margin
        return gain >= current_best + self.min_improvement_margin

    def check_diff_novelty(self, parent_id: str, new_diff: str) -> dict[str, Any]:
        """Detect EvoTrace-style cyclic line re-introductions and pure constant-tweak diffs."""
        added, removed = _diff_lines(new_diff)
        warnings: list[str] = []
        is_cyclic = False
        is_constant_tweak_only = False

        # Constant-tweak-only check: <= 2 lines changed and structurally identical sans numbers
        if added and removed and len(added) <= 2 and len(removed) == len(added):
            norm_add = sorted(_strip_numbers(l) for l in added)
            norm_rem = sorted(_strip_numbers(l) for l in removed)
            if norm_add == norm_rem and sorted(added) != sorted(removed):
                is_constant_tweak_only = True
                warnings.append(
                    "Diff changes only numeric constants with no algorithmic or structural change."
                )

        # Anti-cycling check: compare added lines against lines deleted in recent archive/lineage
        previously_deleted: set[str] = set()
        seen_ids: set[str] = set()
        cursor = parent_id
        while cursor and cursor != "stock" and cursor not in seen_ids:
            seen_ids.add(cursor)
            diff_file = self.nodes_dir / cursor / "patch.diff"
            if diff_file.is_file():
                _, old_rem = _diff_lines(diff_file.read_text(encoding="utf-8"))
                previously_deleted.update(l for l in old_rem if len(l) >= 15)
            summary = self.get_node_summary(cursor)
            cursor = summary["parent_id"] if summary else ""
        # Also include last 5 archive diffs to catch cross-branch oscillation
        for node in self.nodes[-5:]:
            diff_file = self.nodes_dir / node["node_id"] / "patch.diff"
            if diff_file.is_file():
                _, old_rem = _diff_lines(diff_file.read_text(encoding="utf-8"))
                previously_deleted.update(l for l in old_rem if len(l) >= 15)

        long_added = [l for l in added if len(l) >= 15]
        if len(long_added) >= 3 and previously_deleted:
            reintroduced = sum(1 for l in long_added if l in previously_deleted)
            ratio = reintroduced / len(long_added)
            if ratio >= 0.30:
                is_cyclic = True
                warnings.append(
                    f"Anti-cycling warning: {reintroduced}/{len(long_added)} ({ratio:.0%}) added lines "
                    "re-introduce lines previously deleted in ancestor/recent diffs."
                )

        return {
            "ok": not is_cyclic and not is_constant_tweak_only,
            "is_cyclic": is_cyclic,
            "is_constant_tweak_only": is_constant_tweak_only,
            "warnings": warnings,
        }

    def read_scratchpad(self, max_chars: int = 4000) -> str:
        if not self.scratchpad_path.is_file():
            return "Meta-Scratchpad is empty (no completed sprints yet)."
        text = self.scratchpad_path.read_text(encoding="utf-8").strip()
        if len(text) <= max_chars:
            return text
        return "...(earlier entries trimmed)...\n" + text[-max_chars:]

    def append_scratchpad_entry(self, node: dict[str, Any]) -> None:
        fu = node.get("full_eval")
        fe = node.get("fast_eval")
        outcome = node.get("stage_reached") or node.get("status")
        if fu and fu.get("mean_relative_gain_pct") is not None:
            by_t = fu.get("by_task_type") or {}
            by_t_str = ", ".join(f"{k}:{v:+.1f}%" for k, v in sorted(by_t.items()))
            med_s = (
                f", med={fu['median_relative_gain_pct']:+.2f}%"
                if fu.get("median_relative_gain_pct") is not None
                else ""
            )
            outcome_str = (
                f"{outcome} | full={fu['mean_relative_gain_pct']:+.2f}%{med_s} "
                f"({by_t_str}; min={fu.get('min_task_gain_pct')}%; rt={fu.get('mean_runtime_ratio')}x)"
            )
        elif fe and fe.get("mean_relative_gain_pct") is not None:
            outcome_str = f"{outcome} | fast={fe['mean_relative_gain_pct']:+.2f}%"
        else:
            outcome_str = str(outcome)

        hpo_src = fu if (fu and (fu.get("candidate_hpo_total_evals") or 0) > 0) else fe
        if hpo_src and (hpo_src.get("candidate_hpo_total_evals") or 0) > 0:
            outcome_str += (
                f" | hpo_valid={hpo_src.get('candidate_hpo_valid_evals')}/{hpo_src.get('candidate_hpo_total_evals')} "
                f"(stock {hpo_src.get('stock_hpo_valid_evals')}/{hpo_src.get('stock_hpo_total_evals')})"
            )

        papers = ", ".join(node.get("papers_used") or [])
        warnings = "; ".join((node.get("novelty") or {}).get("warnings") or [])
        line = (
            f"- **{node['node_id']}** [{node.get('operator')}/{node.get('niche')}] *{node['title']}* → {outcome_str}"
        )
        if node.get("prediction"):
            line += f"\n  - Forecast: {str(node['prediction'])[:200]}"
        if papers:
            line += f"\n  - Papers: {papers[:200]}"
        if node.get("auditor_verdict"):
            line += f"\n  - L0 Auditor: `{node['auditor_verdict']}`"
        if warnings:
            line += f"\n  - Guard warning: {warnings[:240]}"
        line += f"\n  - Lesson: {str(node.get('reflection', ''))[:260]}"

        existing = self.scratchpad_path.read_text(encoding="utf-8") if self.scratchpad_path.is_file() else "# Meta-Scratchpad (Distilled Research Lessons)\n"
        updated = existing.rstrip() + "\n" + line + "\n"
        _atomic_write_text(self.scratchpad_path, updated)

    def record(
        self,
        *,
        parent_id: str,
        title: str,
        hypothesis: str,
        changed_files: dict[str, str | None],
        patch_diff: str,
        reflection: str,
        prediction: str = "",
        papers_used: list[str] | None = None,
        novelty: dict[str, Any] | None = None,
        niche: str = "other",
        operator: str = "draft",
        debug_depth: int = 0,
        stage0_pass: bool | None = None,
        stage_reached: str | None = None,
        traceback: str | None = None,
        fast_eval: dict[str, Any] | None = None,
        full_eval: dict[str, Any] | None = None,
        auditor_report: dict[str, Any] | None = None,
        lab_verified: bool | None = None,
        patch_scope: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        node_id = f"node-{len(self.nodes) + 1:04d}"
        node_dir = self.nodes_dir / node_id
        node_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(
            node_dir / "changed_files.json",
            json.dumps(changed_files, indent=2, ensure_ascii=False),
        )
        _atomic_write_text(node_dir / "patch.diff", patch_diff)
        if fast_eval is not None:
            _atomic_write_text(
                node_dir / "fast_eval.json",
                json.dumps(fast_eval, indent=2, ensure_ascii=False),
            )
        if full_eval is not None:
            _atomic_write_text(
                node_dir / "full_eval.json",
                json.dumps(full_eval, indent=2, ensure_ascii=False),
            )
        if traceback:
            _atomic_write_text(node_dir / "traceback.txt", traceback)

        auditor_verdict = (
            str(auditor_report.get("verdict")).upper()
            if isinstance(auditor_report, dict) and auditor_report.get("verdict")
            else None
        )
        is_new_best = self._qualifies_as_best(
            stage0_pass,
            full_eval,
            auditor_verdict=auditor_verdict,
            auditor_report=auditor_report,
        )
        if is_new_best:
            self.best_node_id = node_id

        is_niche_elite = False
        if self._passes_generalization_gate(
            stage0_pass,
            full_eval,
            auditor_verdict=auditor_verdict,
            auditor_report=auditor_report,
        ):
            prev_elite_id = self.elites_by_niche.get(niche)
            prev_gain = self._node_full_gain(prev_elite_id)
            if prev_gain is None or full_eval["mean_relative_gain_pct"] > prev_gain:
                self.elites_by_niche[niche] = node_id
                is_niche_elite = True

        if stage_reached == "api_error":
            status = "api_error"
        elif stage_reached in ("stage0_failed", "fast_failed", "full_failed", "auditor_blocked", "auditor_error") or traceback:
            status = "bug"
        elif stage_reached == "fast_pruned":
            status = "fast_pruned"
        elif is_new_best:
            status = "best"
        elif full_eval is not None:
            status = "evaluated_full"
        elif fast_eval is not None:
            status = "evaluated_fast"
        else:
            status = "unverified"

        summary_eval = full_eval or fast_eval
        record = {
            "node_id": node_id,
            "parent_id": parent_id,
            "operator": operator,
            "niche": niche,
            "debug_depth": int(debug_depth),
            "title": title,
            "hypothesis": hypothesis,
            "prediction": prediction,
            "papers_used": list(papers_used or []),
            "novelty": novelty,
            "reflection": reflection,
            "changed_paths": sorted(changed_files.keys()),
            "patch_scope": patch_scope,
            "stage0_pass": stage0_pass,
            "stage_reached": stage_reached,
            "auditor_verdict": auditor_verdict,
            "auditor_report": auditor_report,
            "lab_verified": lab_verified,
            "traceback": traceback[-2000:] if traceback else None,
            "fast_eval": self._compact_eval(fast_eval),
            "full_eval": self._compact_eval(full_eval),
            "is_best": is_new_best,
            "is_niche_elite": is_niche_elite,
            "status": status,
            "summary_gain_pct": (
                summary_eval.get("mean_relative_gain_pct") if summary_eval else None
            ),
        }
        self.nodes.append(record)
        self._save()
        self.append_scratchpad_entry(record)
        return record

    @staticmethod
    def _compact_eval(ev: dict[str, Any] | None) -> dict[str, Any] | None:
        if not ev:
            return None
        return {
            "eval_id": ev.get("eval_id"),
            "suite": ev.get("suite"),
            "mode": ev.get("mode"),
            "all_valid": ev.get("all_valid"),
            "mean_relative_gain_pct": ev.get("mean_relative_gain_pct"),
            "median_relative_gain_pct": ev.get("median_relative_gain_pct"),
            "iqm_relative_gain_pct": ev.get("iqm_relative_gain_pct"),
            "q10_task_gain_pct": ev.get("q10_task_gain_pct"),
            "l1o_min_mean_gain_pct": ev.get("l1o_min_mean_gain_pct"),
            "l1o_all_positive": ev.get("l1o_all_positive"),
            "mean_gain_on_evolved_tasks_pct": ev.get("mean_gain_on_evolved_tasks_pct"),
            "min_task_gain_pct": ev.get("min_task_gain_pct"),
            "by_task_type": ev.get("by_task_type", {}),
            "mean_runtime_ratio": ev.get("mean_runtime_ratio"),
            "wins": ev.get("wins"),
            "ties": ev.get("ties"),
            "losses": ev.get("losses"),
            "failures": ev.get("failures"),
            "stock_evolution_ran_count": ev.get("stock_evolution_ran_count"),
            "candidate_evolution_ran_count": ev.get("candidate_evolution_ran_count"),
            "stock_hpo_valid_evals": ev.get("stock_hpo_valid_evals"),
            "stock_hpo_total_evals": ev.get("stock_hpo_total_evals"),
            "candidate_hpo_valid_evals": ev.get("candidate_hpo_valid_evals"),
            "candidate_hpo_total_evals": ev.get("candidate_hpo_total_evals"),
        }

    def get_node_summary(self, node_id: str) -> dict[str, Any] | None:
        for node in self.nodes:
            if node["node_id"] == node_id:
                return node
        return None

    def get_node(self, node_id: str) -> dict[str, Any]:
        summary = self.get_node_summary(node_id)
        if summary is None:
            raise KeyError(f"Unknown archive node: {node_id!r}")
        changed_path = self.nodes_dir / node_id / "changed_files.json"
        diff_path = self.nodes_dir / node_id / "patch.diff"
        changed_files = (
            json.loads(changed_path.read_text(encoding="utf-8"))
            if changed_path.is_file()
            else {}
        )
        patch_diff = diff_path.read_text(encoding="utf-8") if diff_path.is_file() else ""
        return {**summary, "changed_files": changed_files, "patch_diff": patch_diff}

    def buggy_nodes(self, max_debug_depth: int = 2) -> list[dict[str, Any]]:
        parents_with_children = {n["parent_id"] for n in self.nodes}
        return [
            n
            for n in self.nodes
            if n["status"] == "bug"
            and n["debug_depth"] < max_debug_depth
            and n["node_id"] not in parents_with_children
            and n.get("changed_paths")
        ]

    def winning_niches(self, *, allow_fast_fallback: bool = False) -> list[dict[str, Any]]:
        elites_by_niche_node: dict[str, tuple[float, dict[str, Any]]] = {}
        for niche, nid in self.elites_by_niche.items():
            node = self.get_node_summary(nid)
            if node and node.get("full_eval") and (node["full_eval"].get("mean_relative_gain_pct") or 0) > 0:
                gain = float(node["full_eval"]["mean_relative_gain_pct"])
                elites_by_niche_node[niche] = (gain, node)

        if allow_fast_fallback:
            for n in self.nodes:
                if n.get("stage0_pass") is not True:
                    continue
                if self._is_auditor_rejected(n.get("auditor_verdict"), n.get("auditor_report")):
                    continue
                if not n.get("changed_paths"):
                    continue
                ev = n.get("full_eval") or n.get("fast_eval")
                if not ev or not ev.get("all_valid"):
                    continue
                rt = ev.get("mean_runtime_ratio")
                if rt is None or rt > 1.25:
                    continue
                mean_g = float(ev.get("mean_relative_gain_pct") or 0.0)
                if not (mean_g > 0.0 or _is_strong_hpo_recovery(ev)):
                    continue
                niche = str(n.get("niche") or "other")
                prev = elites_by_niche_node.get(niche)
                if prev is None or mean_g > prev[0]:
                    elites_by_niche_node[niche] = (mean_g, n)

        elites = [pair[1] for pair in elites_by_niche_node.values()]
        elites.sort(
            key=lambda n: float(((n.get("full_eval") or n.get("fast_eval") or {}).get("mean_relative_gain_pct")) or 0.0),
            reverse=True,
        )
        return elites

    def top_k_portfolio(self, k: int = 5, *, allow_fast_fallback: bool = False) -> list[dict[str, Any]]:
        """Return up to k diverse, audited, Stage-0-clean candidates for downstream verification."""
        if k <= 0:
            return []
        eligible: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        for n in self.nodes:
            if n.get("stage0_pass") is not True:
                continue
            if self._is_auditor_rejected(n.get("auditor_verdict"), n.get("auditor_report")):
                continue
            if not n.get("changed_paths"):
                continue
            has_full = bool(n.get("full_eval"))
            ev = n.get("full_eval") or (n.get("fast_eval") if allow_fast_fallback else None)
            if not ev or not ev.get("all_valid"):
                continue
            rt = ev.get("mean_runtime_ratio")
            min_g = ev.get("min_task_gain_pct")
            mean_g = ev.get("mean_relative_gain_pct")
            iqm_g = ev.get("iqm_relative_gain_pct")
            med_g = ev.get("median_relative_gain_pct")
            if rt is None or rt > 1.25:
                continue
            if min_g is not None and min_g < -2.5:
                continue
            score_iqm = iqm_g if iqm_g is not None else mean_g
            strong_hpo = allow_fast_fallback and _is_strong_hpo_recovery(ev)
            if score_iqm is None or (score_iqm < -0.5 and not strong_hpo):
                continue
            if has_full:
                passed_or_strong = self._passes_generalization_gate(
                    n.get("stage0_pass"),
                    ev,
                    auditor_verdict=n.get("auditor_verdict"),
                    auditor_report=n.get("auditor_report"),
                )
            else:
                passed_or_strong = bool(allow_fast_fallback and ((score_iqm > 0.0 and (mean_g or 0.0) > 0.0) or strong_hpo))
            key = (
                1 if passed_or_strong else 0,
                float(score_iqm),
                float(med_g if med_g is not None else (mean_g or 0.0)),
                float(mean_g or 0.0),
            )
            eligible.append((key, n))

        eligible.sort(key=lambda pair: pair[0], reverse=True)
        seen_diff_hashes: set[str] = set()
        niche_counts: dict[str, int] = {}
        selected: list[dict[str, Any]] = []
        deferred: list[dict[str, Any]] = []

        for _, node in eligible:
            diff_file = self.nodes_dir / node["node_id"] / "patch.diff"
            raw_diff = diff_file.read_text(encoding="utf-8") if diff_file.is_file() else ""
            diff_hash = hashlib.sha256(raw_diff.encode("utf-8")).hexdigest() if raw_diff else node["node_id"]
            if diff_hash in seen_diff_hashes:
                continue
            seen_diff_hashes.add(diff_hash)
            niche = str(node.get("niche") or "other")
            if niche_counts.get(niche, 0) < 2:
                selected.append(node)
                niche_counts[niche] = niche_counts.get(niche, 0) + 1
                if len(selected) >= k:
                    return selected
            else:
                deferred.append(node)

        for node in deferred:
            selected.append(node)
            if len(selected) >= k:
                break
        return selected

    def render_summary(self, max_nodes: int = 20) -> str:
        if not self.nodes:
            return "Archive is empty (no recorded nodes yet; currently on stock)."
        elite_str = (
            ", ".join(f"{k}={v}" for k, v in sorted(self.elites_by_niche.items()))
            if self.elites_by_niche
            else "none yet"
        )
        lines = [
            f"Best full-DEV node (Ladder margin={self.min_improvement_margin:+.2f}%): {self.best_node_id or 'none yet'} | MAP-Elites: {elite_str}",
            "| Node | Parent | Op | Niche | Stage | Fast DEV | Full DEV (gain / min / rt) | Reflection |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for n in self.nodes[-max_nodes:]:
            fe = n.get("fast_eval")
            fu = n.get("full_eval")
            fe_str = (
                f"{fe['mean_relative_gain_pct']:+.2f}% ({fe['wins']}W/{fe['losses']}L/{fe['failures']}F)"
                if fe and fe.get("mean_relative_gain_pct") is not None
                else ("fail" if fe else "—")
            )
            if fu and fu.get("mean_relative_gain_pct") is not None:
                min_g = fu.get("min_task_gain_pct")
                min_s = f"{min_g:+.1f}%" if min_g is not None else "?"
                med_g = fu.get("median_relative_gain_pct")
                med_s = f", med {med_g:+.1f}%" if med_g is not None else ""
                fu_str = f"{fu['mean_relative_gain_pct']:+.2f}%{med_s} (min {min_s}, {fu['mean_runtime_ratio']}x)"
            else:
                fu_str = "fail" if fu else "—"
            mark = " *" if n["node_id"] == self.best_node_id else ""
            stage = n.get("stage_reached") or n["status"]
            refl = n["reflection"].replace("|", "/").replace("\n", " ")[:70]
            lines.append(
                f"| {n['node_id']}{mark} | {n['parent_id']} | {n.get('operator', '?')} | {n.get('niche', '?')} | {stage} | {fe_str} | {fu_str} | {refl} |"
            )
        return "\n".join(lines)
