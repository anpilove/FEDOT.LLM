"""Plain Coding-Agent Baseline for apples-to-apples ablation against EvolveAgent.

Shares the exact same FedotWorkspace, DevEvaluator (same seed, cpus, budgets,
Stage 0 smoke, DEV gate, and post-export independent holdout evaluation), and
OpenRouterClient, WITHOUT EvolveAgent's scientific scaffolding:
- No Phase 1 X-ray stock profiler
- No arXiv literature tools (search_arxiv / read_arxiv_paper)
- No MAP-Elites archive, niche diversity, COMBINE operator, or Meta-Scratchpad
- No structured PI hypothesis planning phase
"""
import json
from pathlib import Path
from typing import Any

from .agent import CODE_READ_TOOLS, _chat_with_length_recovery, _compact_messages
from .evaluator import DevEvaluator, anonymize_eval_report
from .provider import OpenRouterClient
from .workspace import FedotWorkspace

CODING_BASELINE_TOOLS: list[dict[str, Any]] = CODE_READ_TOOLS + [
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique substring in a fedot/ file. Validates Python syntax.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": "Create a new file under fedot/. Validates Python syntax.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "revert_file",
            "description": "Revert a file under fedot/ back to stock (or delete if newly created).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diff",
            "description": "Show the unified diff of the current workspace against stock FEDOT.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run an isolated Python snippet against 'candidate' or 'stock' FEDOT.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "target": {"type": "string", "enum": ["candidate", "stock"], "default": "candidate"},
                    "timeout": {"type": "integer", "default": 60},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_smoke",
            "description": "Run fast contract & optimizer smoke tests (pass/fail only, not a quality score).",
            "parameters": {
                "type": "object",
                "properties": {
                    "include_optimizer": {"type": "boolean", "default": False},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_dev_eval",
            "description": "Run paired DEV quality evaluation against stock FEDOT on the same seed & budgets ('fast' or 'full').",
            "parameters": {
                "type": "object",
                "properties": {"mode": {"type": "string", "enum": ["fast", "full"], "default": "fast"}},
                "required": ["mode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Finish editing and submit the current candidate workspace for final verification & export.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]


def build_coding_baseline_prompt(cpus: int, fast_seconds: int, full_seconds: int) -> str:
    return (
        "You are an autonomous coding agent improving the FEDOT AutoML library (`fedot/`).\n"
        f"Your goal is to improve FEDOT's tabular ML quality (binary ROC AUC, multiclass log-loss, regression RMSE) "
        f"under `n_jobs={cpus}` without breaking API compatibility or inflating runtime.\n"
        f"You can inspect `fedot/` and read-only `golem/`, edit files under `fedot/`, run `run_python`, "
        f"check `run_smoke` (pass/fail check, separate from quality), and evaluate quality "
        f"against stock FEDOT via `run_dev_eval` (`fast`: {fast_seconds}s/task, `full`: {full_seconds}s/task).\n"
        "When ready with your best verified patch, call `finish`."
    )


class CodingAgentBaseline:
    """Single-loop coding-agent baseline (ablation control without research/MAP-Elites scaffolding)."""

    def __init__(
        self,
        *,
        run_dir: Path,
        workspace: FedotWorkspace,
        evaluator: DevEvaluator,
        client: OpenRouterClient,
        mode: str = "general",
        max_steps: int = 40,
        max_cost: float = 5.0,
        min_improvement_margin: float = 0.5,
        run_holdout: bool = False,
        holdout_seconds: int | None = None,
    ):
        self.run_dir = Path(run_dir).resolve()
        self.workspace = workspace
        self.evaluator = evaluator
        self.client = client
        self.mode = mode
        self.anonymize = mode == "general"
        self.max_steps = max(4, int(max_steps))
        self.max_cost = float(max_cost)
        self.min_improvement_margin = float(min_improvement_margin)
        self.run_holdout = bool(run_holdout)
        self.holdout_seconds = holdout_seconds
        self.eval_history: list[dict[str, Any]] = []
        self.best_snapshot: dict[str, Any] | None = None

    def _check_stop(self) -> tuple[bool, str | None]:
        if (self.run_dir / "STOP").exists():
            return True, "operator_stopped"
        if self.client.total_cost > self.max_cost:
            return True, "budget_exhausted"
        return False, None

    def _maybe_update_best(self, full_eval: dict[str, Any], stage0_pass: bool) -> None:
        if not stage0_pass or not full_eval.get("all_valid"):
            return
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
        if gain is None or rt is None or gain <= 0.0 or rt > 1.25:
            return
        if min_gain is not None and min_gain < -2.5:
            return
        if median_gain is not None and median_gain <= 0.0:
            return
        if iqm_gain is not None and iqm_gain <= 0.0:
            return
        if l1o_min is not None and l1o_min <= -0.25:
            return
        if wins is not None and losses is not None:
            n_scored = int(wins) + int(ties or 0) + int(losses)
            if n_scored >= 4 and (int(wins) + int(losses)) > 0 and int(wins) <= int(losses):
                return
        if (
            stock_evo_cnt is not None
            and int(stock_evo_cnt) > 0
            and evolved_gain is not None
            and evolved_gain <= 0.0
        ):
            return
        prev_gain = (
            self.best_snapshot["full_eval"]["mean_relative_gain_pct"]
            if self.best_snapshot is not None
            else None
        )
        qualifies = (
            gain > self.min_improvement_margin
            if prev_gain is None
            else gain >= prev_gain + self.min_improvement_margin
        )
        if qualifies:
            self.best_snapshot = {
                "changed_files": self.workspace.changed_files(),
                "patch_diff": self.workspace.diff(),
                "full_eval": full_eval,
            }

    def _execute_tool(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        if name == "list_files":
            return self.workspace.list_files(prefix=args.get("prefix", "fedot/"), scope=args.get("scope", "fedot")), None
        if name == "search_code":
            return self.workspace.search_code(args["pattern"], prefix=args.get("prefix", "fedot/"), scope=args.get("scope", "fedot")), None
        if name == "read_file":
            return self.workspace.read_file(
                args["path"],
                start_line=args.get("start_line", 1),
                end_line=args.get("end_line", 200),
                scope=args.get("scope", "fedot"),
            ), None
        if name == "edit_file":
            return self.workspace.edit_file(args["path"], args["old_text"], args["new_text"]), None
        if name == "create_file":
            return self.workspace.create_file(args["path"], args["content"]), None
        if name == "revert_file":
            return self.workspace.revert_file(args["path"]), None
        if name == "diff":
            text = self.workspace.diff()
            return {"diff": text[:20000], "truncated": len(text) > 20000}, None
        if name == "run_python":
            target = args.get("target", "candidate")
            source = self.workspace.stock_root if target == "stock" else self.workspace.candidate_root
            return self.evaluator.run_python(args["code"], source, timeout=args.get("timeout", 60)), None
        if name == "run_smoke":
            out = {"contract_smoke": self.evaluator.run_contract_smoke(self.workspace.candidate_root)}
            if args.get("include_optimizer", False):
                out["optimizer_smoke"] = self.evaluator.run_optimizer_smoke(self.workspace.candidate_root)
            return out, None
        if name == "run_dev_eval":
            mode = args.get("mode", "fast")
            smoke = self.evaluator.run_contract_smoke(self.workspace.candidate_root)
            if not smoke["passed"]:
                return {"stage0_passed": False, "error": smoke.get("error"), "smoke": smoke}, None
            raw = self.evaluator.evaluate_candidate(self.workspace.candidate_root, mode=mode)
            visible = anonymize_eval_report(raw) if self.anonymize else raw
            self.eval_history.append({"mode": mode, "eval": visible})
            if mode == "full":
                self._maybe_update_best(visible, True)
            return visible, None
        if name == "finish":
            return {"status": "finishing"}, str(args.get("summary", "Completed"))
        raise ValueError(f"Unknown coding baseline tool: {name!r}")

    def run(self) -> dict[str, Any]:
        self.workspace.reset_to_overlay(None)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": build_coding_baseline_prompt(
                    self.evaluator.cpus,
                    self.evaluator.fast_seconds,
                    self.evaluator.full_seconds,
                ),
            },
            {
                "role": "user",
                "content": (
                    "Inspect FEDOT under `fedot/` and `golem/`, implement your improvements, "
                    "verify with smoke tests and `run_dev_eval`, and call `finish`."
                ),
            },
        ]

        terminal_status = "completed"
        reason = f"Reached {self.max_steps} steps"
        finish_summary: str | None = None
        no_tool_streak = 0

        for step in range(1, self.max_steps + 1):
            stopped, stop_reason = self._check_stop()
            if stopped:
                terminal_status = stop_reason or "stopped"
                reason = f"Stopped at step {step} (cost=${self.client.total_cost:.4f})"
                break

            if step > 1 and step % 10 == 0:
                messages = _compact_messages(
                    messages,
                    f"Completed {len(self.eval_history)} DEV evaluations.",
                    "stock",
                    sorted(self.workspace.changed_files().keys()),
                )

            resp = _chat_with_length_recovery(self.client, messages, CODING_BASELINE_TOOLS)
            messages.append(resp["message"])

            if not resp["tool_calls"]:
                no_tool_streak += 1
                if no_tool_streak >= 2:
                    reason = "Agent stopped issuing tool calls"
                    break
                messages.append(
                    {"role": "user", "content": "Use a tool or call `finish`."}
                )
                continue

            no_tool_streak = 0
            for call in resp["tool_calls"]:
                fn = call.get("function") or {}
                t_name = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    t_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(t_args, dict):
                        raise ValueError("Tool arguments must decode to a JSON object")
                    output, fin = self._execute_tool(t_name, t_args)
                    if fin is not None:
                        finish_summary = fin
                except Exception as exc:
                    output = {"error": f"{type(exc).__name__}: {exc}"}

                encoded = json.dumps(output, ensure_ascii=False)
                if len(encoded) > 24000:
                    encoded = encoded[:24000] + "...[truncated]"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": encoded})
                if finish_summary is not None:
                    reason = finish_summary
                    break
            if finish_summary is not None:
                break

        # Evaluate final workspace if edited and not yet captured as best
        changed = self.workspace.changed_files()
        if changed and (
            self.best_snapshot is None or self.best_snapshot["changed_files"] != changed
        ):
            cascade = self.evaluator.evaluate_cascade(self.workspace.candidate_root)
            if cascade.get("full_eval"):
                vis = (
                    anonymize_eval_report(cascade["full_eval"])
                    if self.anonymize
                    else cascade["full_eval"]
                )
                self.eval_history.append({"mode": "full_final", "eval": vis})
                self._maybe_update_best(vis, bool(cascade["stage0"]["passed"]))

        best_dir = None
        holdout_eval = None
        if self.best_snapshot is not None:
            dest = self.run_dir / "best_candidate"
            self.workspace.export_overlay(
                dest,
                self.best_snapshot["changed_files"],
                {
                    "agent_type": "coding_baseline",
                    "mode": self.mode,
                    "full_eval": self.best_snapshot["full_eval"],
                },
            )
            best_dir = str(dest)
            if self.run_holdout:
                holdout_eval = self.evaluator.evaluate_holdout(
                    dest / "fedot_source",
                    time_limit=self.holdout_seconds,
                )

        (self.run_dir / "evaluations.json").write_text(
            json.dumps(self.eval_history, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        result = {
            "agent_type": "coding_baseline",
            "status": terminal_status,
            "reason": reason,
            "mode": self.mode,
            "suite": self.evaluator.suite,
            "model": self.client.model,
            "cpus": self.evaluator.cpus,
            "seed": self.evaluator.seed,
            "best_candidate_dir": best_dir,
            "best_full_gain_pct": (
                self.best_snapshot["full_eval"].get("mean_relative_gain_pct")
                if self.best_snapshot
                else None
            ),
            "holdout_eval_summary": (
                {
                    "suite": holdout_eval["suite"],
                    "all_valid": holdout_eval["all_valid"],
                    "mean_relative_gain_pct": holdout_eval["mean_relative_gain_pct"],
                    "min_task_gain_pct": holdout_eval["min_task_gain_pct"],
                    "wins": holdout_eval["wins"],
                    "ties": holdout_eval["ties"],
                    "losses": holdout_eval["losses"],
                    "failures": holdout_eval["failures"],
                }
                if holdout_eval
                else None
            ),
            "evaluations_count": len(self.eval_history),
            "cost_usd": round(self.client.total_cost, 6),
            "prompt_tokens": self.client.total_prompt_tokens,
            "completion_tokens": self.client.total_completion_tokens,
        }
        (self.run_dir / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        report_lines = [
            "# Ordinary Coding Agent Baseline Report",
            f"- **Status:** {terminal_status} ({reason})",
            f"- **Mode:** `{self.mode}` | **DEV Suite:** `{self.evaluator.suite}` | **Model:** `{self.client.model}` | **CPUs:** {self.evaluator.cpus} | **Seed:** {self.evaluator.seed}",
            f"- **Cost:** ${result['cost_usd']:.4f} | **DEV Evaluations:** {len(self.eval_history)}",
            f"- **Best Full DEV gain:** {result['best_full_gain_pct']}",
        ]
        if holdout_eval:
            report_lines.append(
                f"- **Independent Holdout (`{holdout_eval['suite']}`):** "
                f"mean={holdout_eval['mean_relative_gain_pct']}% "
                f"(W/T/L/F={holdout_eval['wins']}/{holdout_eval['ties']}/{holdout_eval['losses']}/{holdout_eval['failures']})"
            )
        else:
            report_lines.append("- **Independent Holdout:** not run (no promoted candidate or skipped)")
        (self.run_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
        return result
