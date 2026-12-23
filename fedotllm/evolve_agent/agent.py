"""Research-First AIDE + AlphaEvolve orchestrator for EvolveAgent."""
import json
from pathlib import Path
from typing import Any, Callable

from .archive import SolutionArchive
from .auditor import CodeAuditor
from .evaluator import DevEvaluator, anonymize_eval_report
from .harness_memory import FEDOT_OPTIMIZATION_STRATEGY_MAP, HarnessMemory
from .literature import read_arxiv_paper, search_arxiv, search_scientific_web
from .profiler import profile_stock, render_profile_report
from .provider import OpenRouterClient, scan_messages_for_leakage
from .radar import AutoMLRadar
from .workspace import FedotWorkspace

NICHES = (
    "optimization_strategy",
    "ensembling",
    "search_budget",
    "parallelism",
    "preprocessing",
    "calibration",
    "model_portfolio",
    "other",
)

LITERATURE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_arxiv",
            "description": (
                "Search live arXiv papers for modern tabular ML / AutoML algorithms, "
                "ensembling, calibration, HPO, preprocessing, or evolutionary search methods."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                    "sort_by": {"type": "string", "enum": ["relevance", "recent"], "default": "relevance"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_arxiv_paper",
            "description": "Read full extracted text (or abstract) of an arXiv paper by ID (e.g. '2407.04491').",
            "parameters": {
                "type": "object",
                "properties": {"arxiv_id": {"type": "string"}},
                "required": ["arxiv_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_scientific_web",
            "description": (
                "Search fresh peer-reviewed ML/AutoML publications across NeurIPS, ICML, ICLR, OpenReview, "
                "Nature, Springer, ACM, IEEE, AutoML Conf, and arXiv via OpenAlex (with benchmark firewall). "
                "Use to discover recent optimization strategies, ensembling, HPO, and self-evolving agent ideas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                    "from_year": {"type": "integer", "default": 2023},
                    "sort_by": {"type": "string", "enum": ["relevance", "recent", "cited"], "default": "relevance"},
                },
                "required": ["query"],
            },
        },
    },
]

CODE_READ_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under fedot/ (editable) or golem/ (read-only reference).",
            "parameters": {
                "type": "object",
                "properties": {
                    "prefix": {"type": "string", "default": "fedot/"},
                    "scope": {"type": "string", "enum": ["fedot", "golem"], "default": "fedot"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search regex pattern in Python/config files under fedot/ or golem/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "prefix": {"type": "string", "default": "fedot/"},
                    "scope": {"type": "string", "enum": ["fedot", "golem"], "default": "fedot"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read numbered lines from a file in fedot/ (workspace) or golem/ (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 200},
                    "scope": {"type": "string", "enum": ["fedot", "golem"], "default": "fedot"},
                },
                "required": ["path"],
            },
        },
    },
]

PROPOSE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "propose_hypotheses",
        "description": "Register distinct, literature-backed AutoML architectural hypotheses for isolated implementation sprints.",
        "parameters": {
            "type": "object",
            "properties": {
                "hypotheses": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "niche": {"type": "string", "enum": list(NICHES)},
                            "title": {"type": "string"},
                            "hypothesis": {"type": "string"},
                            "prediction": {"type": "string"},
                            "papers_used": {"type": "array", "items": {"type": "string"}},
                            "target_modules": {"type": "array", "items": {"type": "string"}},
                            "expected_mechanism": {"type": "string"},
                        },
                        "required": [
                            "niche",
                            "title",
                            "hypothesis",
                            "prediction",
                            "expected_mechanism",
                        ],
                    },
                }
            },
            "required": ["hypotheses"],
        },
    },
}

PLANNER_TOOLS: list[dict[str, Any]] = LITERATURE_TOOLS + CODE_READ_TOOLS + [PROPOSE_TOOL]

SPRINT_TOOLS: list[dict[str, Any]] = (
    LITERATURE_TOOLS
    + CODE_READ_TOOLS
    + [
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
                "description": (
                    "Run an isolated Python experiment, unit test, or controlled A/B lab check "
                    "against 'candidate' or 'stock' FEDOT to verify your mechanism works."
                ),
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
                "name": "run_stage0",
                "description": (
                    "Run fast Stage 0 contract smoke tests (pass/fail only, separate from quality). "
                    "Optionally run optimizer smoke (proving post-initial generations & valid offspring)."
                ),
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
                "name": "submit_candidate",
                "description": (
                    "Submit the current candidate FEDOT workspace for the independent Cascade Sanity Gate "
                    "(Stage 0 -> Fast DEV -> Full DEV) and archive recording."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "hypothesis": {"type": "string"},
                        "prediction": {"type": "string"},
                        "papers_used": {"type": "array", "items": {"type": "string"}},
                        "reflection": {"type": "string"},
                    },
                    "required": ["title", "hypothesis", "prediction", "reflection"],
                },
            },
        },
    ]
)


def build_system_prompt(
    cpus: int,
    fast_seconds: int,
    full_seconds: int,
    *,
    mode: str = "general",
    enable_arxiv: bool = True,
) -> str:
    lit_clause = (
        " backed by modern literature (`search_arxiv` / `read_arxiv_paper`) and FEDOT/Golem source evidence"
        if enable_arxiv
        else " grounded in empirical profiling telemetry and FEDOT/Golem source evidence"
    )
    lit_step = (
        " and use `search_arxiv` / `read_arxiv_paper` when modern literature helps"
        if enable_arxiv
        else ""
    )
    mode_block = (
        "### Mode: GENERAL (Universal AutoML Library Modernization)\n"
        "- Produce general tabular AutoML improvements in `fedot/` that transfer to unseen real-world benchmarks (both `pd.DataFrame` and `np.ndarray`, binary/multiclass/regression).\n"
        "- The local DEV suite is strictly an **anonymized sanity & verification gate** — do NOT attempt to guess datasets or tune magic numbers to a benchmark.\n"
        f"- Prefer **algorithmic & architectural upgrades**{lit_clause} over trivial constant tweaks."
        if mode == "general"
        else "### Mode: DOMAIN (Team-Specific FEDOT Specialization)\n"
        "- Tailor FEDOT's preprocessing, model portfolio, ensembling, and search strategy specifically to the target domain datasets provided by the team while keeping clean code and API compatibility."
    )
    return f"""You are EvolveAgent, an autonomous Principal AutoML Scientist & Systems Engineer improving FEDOT (`fedot/`).
FEDOT's codebase has lagged behind modern 2023–2026 tabular ML advances. Your mission is to **audit FEDOT/Golem internals empirically, design falsifiable algorithmic upgrades, verify your own mechanism via controlled lab tests (`run_python`), and submit clean improvements** at `n_jobs={cpus}` under a strict wall-clock budget.

{mode_block}

### Scientific Workflow
1. **Diagnose First:** Inspect `fedot/` and read-only `golem/` together with the Phase 1 X-ray profile (stage times, preset, `generations_after_initial`, `valid_offspring`, HPO `tuning_s`/`hpo_evals`/tuner validity & errors, composer exceptions, concurrency threads){lit_step}.
2. **Design for Long-Budget Real AutoML (Not Micro-Timeout Hacks):** Target deployment is a generous 1-hour (`3600s`) `n_jobs={cpus}` AutoML run where FEDOT performs full evolutionary composition + HPO. Prioritize **custom optimization strategies** (`optimization_strategy` niche), **effective HPO / tuning**, and systemic mechanisms (OOF ensembling over `OptHistory`, eliminating stacking leakage, probability calibration, model portfolio/defaults, parallelism) over isolated magic-number tweaks or shortcuts that only exploit short budgets.
3. **Respect Wall-Clock Safety & Cross-Domain Scope:** NEVER relax or bypass `timeout` / `have_time_for_composing` without bounding per-pipeline fit time (`max_pipeline_fit_time`) and clamping every per-trial/per-fold cap to the remaining overall `timeout`, as unguarded composition or tuning causes 5400s timeouts on large multiclass tasks. Note that patches touching shared/core FEDOT modules automatically run Stage 0 `ts_forecasting` non-regression smoke in addition to tabular contracts, while scoped patches route only to affected task/trait slices.
4. **Clean Error Handling (L0 Audit Rule):** NEVER write broad silent `except Exception: pass` anywhere in your patch — it will be rejected by the independent L0 CodeAuditor. Always catch specific exception types (e.g. `(ValueError, KeyError, TypeError, RuntimeError)`) or explicitly log/record the exception (e.g. `self.log.debug(...)` / `warnings.warn(...)` / incrementing an explicit error counter) instead of silently swallowing errors.
5. **Verify Mechanics Before Gate:** Use `run_python` (controlled A/B checks on synthetic data) and `run_stage0` (contract + optional optimizer smoke) to prove your mechanism actually executes and improves quality; short local tests ONLY verify contracts and mechanism activation — final quality is decided on 1-hour multi-seed same-hardware DEV runs with zero timeouts allowed.
6. **Declare Falsifiable Predictions:** Always state a measurable `prediction` before `submit_candidate` triggers the independent L0 CodeAuditor, Stage 0 contract + scope gate, and paired evaluation."""


def _compact_messages(
    messages: list[dict[str, Any]],
    archive_summary: str,
    current_parent: str,
    changed_paths: list[str],
    keep_tail: int = 26,
) -> list[dict[str, Any]]:
    if len(messages) <= keep_tail + 2:
        return messages
    head = messages[:1]
    tail_start = len(messages) - keep_tail
    while tail_start < len(messages) and messages[tail_start].get("role") == "tool":
        tail_start += 1
    if tail_start >= len(messages):
        return messages
    recap = {
        "role": "user",
        "content": (
            "[Context compacted — current state summary]\n"
            f"Current workspace parent: {current_parent}\n"
            f"Currently modified files: {changed_paths or 'none'}\n\n"
            f"{archive_summary}"
        ),
    }
    return head + [recap] + messages[tail_start:]


def _chat_with_length_recovery(
    client: OpenRouterClient,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    tool_choice: str | dict[str, Any] = "auto",
) -> dict[str, Any]:
    resp = client.chat(messages, tools=tools, tool_choice=tool_choice)
    if (
        resp.get("finish_reason") == "length"
        and not resp.get("tool_calls")
        and client.reasoning_effort != "low"
    ):
        resp = client.chat(
            messages,
            tools=tools,
            reasoning_effort="low",
            tool_choice=tool_choice,
        )
    return resp


def _default_hypotheses(num_drafts: int) -> list[dict[str, Any]]:
    defaults = [
        {
            "niche": "optimization_strategy",
            "title": "Two-phase multi-fidelity optimization strategy",
            "hypothesis": "Screening candidate pipelines with a fast lower-fidelity phase before promoting top diverse graphs to full CV improves search quality per unit wall time.",
            "prediction": "Evaluates more diverse high-quality pipelines within the same budget and improves mean score across binary, multiclass, and regression.",
            "papers_used": [],
            "target_modules": ["fedot/core/optimisers/", "fedot/api/api_utils/api_composer.py"],
            "expected_mechanism": "Multi-fidelity / successive-halving portfolio-to-evolution composition strategy.",
        },
        {
            "niche": "ensembling",
            "title": "Post-hoc OOF weighted ensemble from OptHistory",
            "hypothesis": "Combining diverse top valid pipelines via weighted blending outperforms returning a single pipeline.",
            "prediction": "Improves ROC AUC, multiclass log-loss, and regression RMSE across all task types with <=1.15x wall time.",
            "papers_used": [],
            "target_modules": ["fedot/api/api_utils/api_composer.py", "fedot/api/main.py"],
            "expected_mechanism": "Greedy/weighted ensemble over diverse OptHistory candidates.",
        },
        {
            "niche": "parallelism",
            "title": "Eliminate nested thread oversubscription in parallel evaluation",
            "hypothesis": "Constraining inner estimator threads during parallel worker evaluation reduces contention and increases throughput.",
            "prediction": "Lowers peak OS thread count and evaluates more individuals/generations within the same wall-clock budget.",
            "papers_used": [],
            "target_modules": ["fedot/core/operations/evaluation/operation_implementations/models/"],
            "expected_mechanism": "Propagate worker n_jobs cleanly into boosting/BLAS estimators.",
        },
        {
            "niche": "search_budget",
            "title": "Improve composing vs tuning budget allocation",
            "hypothesis": "Fixing time estimation and tuner initialization prevents skipped evolution and wasted tuning overhead.",
            "prediction": "Increases was_optimised rate and completed generations while respecting wall-clock timeout.",
            "papers_used": [],
            "target_modules": ["fedot/api/time.py", "fedot/api/api_utils/api_composer.py"],
            "expected_mechanism": "Balanced adaptive budget split across init, evolution, and tuning.",
        },
    ]
    return defaults[: max(1, num_drafts)]


class EvolveOrchestrator:
    """Research-First AIDE + AlphaEvolve search controller driving focused LLM sprints."""

    def __init__(
        self,
        *,
        run_dir: Path,
        workspace: FedotWorkspace,
        evaluator: DevEvaluator,
        archive: SolutionArchive,
        client: OpenRouterClient,
        mode: str = "general",
        num_drafts: int = 4,
        max_iterations: int = 8,
        sprint_steps: int = 24,
        planner_steps: int = 6,
        max_debug_depth: int = 2,
        max_cost: float = 5.0,
        run_holdout: bool = False,
        holdout_seconds: int | None = None,
        enable_arxiv: bool = True,
        mvp_mode: bool = False,
        num_waves: int = 1,
        auditor: CodeAuditor | None = None,
        top_k_export: int = 5,
        fast_prune_threshold: float = -10.0,
        fast_only_gate: bool = False,
        extra_profile_text: str = "",
        harness_memory: HarnessMemory | None = None,
        radar: AutoMLRadar | None = None,
        on_wave_complete: Callable[[int, list[dict[str, Any]]], None] | None = None,
        on_sprint_complete: Callable[[dict[str, Any]], None] | None = None,
    ):
        if mode not in ("general", "domain"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'general' or 'domain'")
        self.run_dir = Path(run_dir).resolve()
        self.workspace = workspace
        self.evaluator = evaluator
        self.archive = archive
        self.client = client
        self.mode = mode
        self.anonymize = mode == "general"
        self.mvp_mode = bool(mvp_mode)
        self.enable_arxiv = bool(enable_arxiv) and not self.mvp_mode
        self.num_drafts = max(1, int(num_drafts))
        self.num_waves = max(1, int(num_waves))
        self.max_iterations = max(1, int(max_iterations))
        self.sprint_steps = max(4, int(sprint_steps))
        self.planner_steps = max(1, int(planner_steps))
        self.max_debug_depth = min(max(0, int(max_debug_depth)), 1) if self.mvp_mode else max(0, int(max_debug_depth))
        self.max_cost = float(max_cost)
        self.run_holdout = bool(run_holdout)
        self.holdout_seconds = holdout_seconds
        self.auditor = auditor
        self.top_k_export = max(1, int(top_k_export))
        self.fast_prune_threshold = float(fast_prune_threshold)
        self.fast_only_gate = bool(fast_only_gate)
        self.extra_profile_text = str(extra_profile_text or "")
        self.harness_memory = harness_memory if harness_memory is not None else HarnessMemory(self.run_dir)
        self.radar = radar
        self.on_wave_complete = on_wave_complete
        self.on_sprint_complete = on_sprint_complete
        self.plan_path = self.run_dir / "hypotheses.json"
        self.papers_dir = self.run_dir / "papers"
        self.papers_consulted: list[str] = []
        self._combined_pairs: set[tuple[str, str]] = set()

    def _planner_tools(self) -> list[dict[str, Any]]:
        if self.enable_arxiv:
            return PLANNER_TOOLS
        return CODE_READ_TOOLS + [PROPOSE_TOOL]

    def _sprint_tools(self) -> list[dict[str, Any]]:
        if self.enable_arxiv:
            return SPRINT_TOOLS
        lit_names = {t["function"]["name"] for t in LITERATURE_TOOLS}
        return [t for t in SPRINT_TOOLS if t["function"]["name"] not in lit_names]

    def _check_budget_or_stop(self) -> tuple[bool, str | None]:
        if (self.run_dir / "STOP").exists():
            return True, "operator_stopped"
        if self.client.total_cost > self.max_cost:
            return True, "budget_exhausted"
        return False, None

    def _phase1_profile_and_baseline(self) -> tuple[dict[str, Any], str]:
        profile = profile_stock(self.evaluator)
        self.evaluator.get_or_run_stock_baseline("fast")
        self.evaluator.get_or_run_stock_baseline("full")
        text = render_profile_report(profile, anonymize=self.anonymize)
        extra = self.extra_profile_text.strip()
        if extra:
            if self.anonymize:
                scan_messages_for_leakage([{"role": "user", "content": extra}])
            text = f"{text}\n\n{extra}"
        return profile, text

    def _execute_shared_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "search_arxiv":
            res = search_arxiv(
                args["query"],
                max_results=args.get("max_results", 5),
                mode=self.mode,
                sort_by=args.get("sort_by", "relevance"),
            )
            for paper in (res.get("papers") or [])[:3]:
                aid = paper.get("arxiv_id")
                title = str(paper.get("title", ""))[:80]
                if aid:
                    tag = f"[search] {aid}: {title}"
                    if tag not in self.papers_consulted and not any(
                        p.startswith(f"{aid}:") for p in self.papers_consulted
                    ):
                        self.papers_consulted.append(tag)
            return res
        if name == "read_arxiv_paper":
            res = read_arxiv_paper(
                args["arxiv_id"],
                cache_dir=self.papers_dir,
                mode=self.mode,
            )
            tag = f"{res['arxiv_id']}: {res['title'][:80]}"
            if tag not in self.papers_consulted:
                self.papers_consulted.append(tag)
            return res
        if name == "search_scientific_web":
            res = search_scientific_web(
                args["query"],
                max_results=args.get("max_results", 5),
                from_year=args.get("from_year", 2023),
                sort_by=args.get("sort_by", "relevance"),
                mode=self.mode,
            )
            for paper in (res.get("papers") or [])[:3]:
                pid = paper.get("arxiv_id") or paper.get("doi") or paper.get("openalex_id")
                title = str(paper.get("title", ""))[:80]
                if pid:
                    tag = f"[openalex] {pid}: {title}"
                    if tag not in self.papers_consulted:
                        self.papers_consulted.append(tag)
            return res
        if name == "list_files":
            return self.workspace.list_files(prefix=args.get("prefix", "fedot/"), scope=args.get("scope", "fedot"))
        if name == "search_code":
            return self.workspace.search_code(args["pattern"], prefix=args.get("prefix", "fedot/"), scope=args.get("scope", "fedot"))
        if name == "read_file":
            return self.workspace.read_file(
                args["path"],
                start_line=args.get("start_line", 1),
                end_line=args.get("end_line", 200),
                scope=args.get("scope", "fedot"),
            )
        raise ValueError(f"Unknown shared tool: {name!r}")

    def _parse_hypotheses(self, raw_args: str | dict[str, Any]) -> list[dict[str, Any]]:
        parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        items = parsed.get("hypotheses") or []
        out: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, dict) and item.get("title") and item.get("hypothesis"):
                niche = item.get("niche", "other")
                if niche not in NICHES:
                    niche = "other"
                out.append(
                    {
                        "niche": niche,
                        "title": str(item["title"])[:140],
                        "hypothesis": str(item["hypothesis"])[:1200],
                        "prediction": str(item.get("prediction", ""))[:600],
                        "papers_used": [str(x)[:120] for x in (item.get("papers_used") or [])][:6],
                        "target_modules": item.get("target_modules", []),
                        "expected_mechanism": str(item.get("expected_mechanism", ""))[:600],
                    }
                )
        return out

    def _wave_focus_guidance(self, wave_idx: int) -> str:
        guidance = {
            1: (
                "Wave 1 Focus: Core empirical bottlenecks observed in X-Ray & source code "
                "(e.g., HPO trial validity / search-space health, custom `optimization_strategy` in GOLEM, "
                "OOF ensembling foundations, model portfolio / defaults)."
            ),
            2: (
                "Wave 2 Focus: Post-hoc ensembling & validation integrity — Caruana greedy ensemble selection, "
                "OOF bagging over `OptHistory`, flat stacking vs multi-layer stacking, eliminating `predict_for_fit` leakage."
            ),
            3: (
                "Wave 3 Focus: Leak-free tabular preprocessing / feature engineering (TabPrep-style OOF encodings, "
                "missingness/skewness handling, tree-vs-linear splits) AND probability calibration for multiclass log_loss / ROC AUC."
            ),
            4: (
                "Wave 4 Focus: Adaptive search budget allocation, early stopping / surrogate screening, "
                "parallelism/thread efficiency, and orthogonal architectural synergies building on archive lessons."
            ),
        }
        return guidance.get(
            wave_idx,
            f"Wave {wave_idx} Focus: Novel orthogonal tabular AutoML mechanisms unexplored in prior waves.",
        )

    def _phase2_plan_wave(
        self,
        wave_idx: int,
        profile_text: str,
        prior_hypotheses: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Multi-turn Principal Investigator planning session for a single research wave."""
        wave_path = self.plan_path if wave_idx == 1 else self.run_dir / f"hypotheses_wave_{wave_idx}.json"
        if wave_path.is_file():
            saved = json.loads(wave_path.read_text(encoding="utf-8"))
            if isinstance(saved, list) and saved:
                return saved

        top_files = self.workspace.list_files(prefix="fedot/", scope="fedot", limit=120)["files"]
        sys_prompt = build_system_prompt(
            self.evaluator.cpus,
            self.evaluator.fast_seconds,
            self.evaluator.full_seconds,
            mode=self.mode,
            enable_arxiv=self.enable_arxiv,
        )
        prior_titles = [str(h.get("title", "")).strip() for h in prior_hypotheses if h.get("title")]
        prior_block = (
            "\n## Already-Proposed Hypotheses (DO NOT DUPLICATE OR REWORD)\n"
            + "\n".join(f"- {t}" for t in prior_titles)
            + "\n"
            if prior_titles
            else ""
        )
        step1_line = (
            "1. Search recent AutoML / tabular ML papers on arXiv (`search_arxiv` / `read_arxiv_paper`).\n"
            "2. Inspect relevant `fedot/` and read-only `golem/` source modules.\n"
            f"3. Call `propose_hypotheses` with exactly **{self.num_drafts} distinct, non-overlapping, "
            "literature-backed architectural upgrades** (each targeting a different niche, with a falsifiable `prediction`)."
            if self.enable_arxiv
            else "1. Analyze the Phase 1 X-ray profile above (stage times, evolution metrics, HPO validity & tuner errors, composer exceptions, hotspots).\n"
            "2. Inspect relevant `fedot/` and read-only `golem/` source modules to find concrete architectural root causes.\n"
            f"3. Call `propose_hypotheses` with exactly **{self.num_drafts} distinct, non-overlapping, "
            "evidence-backed architectural upgrades** (each targeting a different niche, with a falsifiable `prediction`)."
        )
        radar_block = (
            f"\n{self.radar.render_prompt_block()}\n"
            if self.radar is not None and self.radar.render_prompt_block()
            else ""
        )
        user_prompt = (
            f"{profile_text}\n\n"
            f"## Research Wave {wave_idx}/{self.num_waves}\n{self._wave_focus_guidance(wave_idx)}\n"
            f"{prior_block}\n"
            f"{self.harness_memory.render_prompt_block()}\n"
            f"{radar_block}\n"
            f"{FEDOT_OPTIMIZATION_STRATEGY_MAP}\n\n"
            f"## Meta-Scratchpad\n{self.archive.read_scratchpad()}\n\n"
            f"## FEDOT Key Modules (sample)\n" + "\n".join(f"- {p}" for p in top_files[:60]) + "\n\n"
            f"You have up to **{self.planner_steps} turns** as Principal Investigator to:\n"
            f"{step1_line}"
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        hypotheses: list[dict[str, Any]] = []
        planner_tools = self._planner_tools()
        for turn in range(self.planner_steps):
            stopped, _ = self._check_budget_or_stop()
            if stopped:
                break
            if self.planner_steps >= 2 and turn == self.planner_steps - 1:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Final planning turn for Wave {wave_idx}: synthesize your findings from the X-ray profile, "
                            f"literature, and source code, and call `propose_hypotheses` now with {self.num_drafts} distinct non-duplicate hypotheses."
                        ),
                    }
                )
            resp = _chat_with_length_recovery(self.client, messages, planner_tools)
            messages.append(resp["message"])
            if not resp["tool_calls"]:
                messages.append(
                    {"role": "user", "content": "Use research tools or call `propose_hypotheses` now."}
                )
                continue
            for call in resp["tool_calls"]:
                fn = call.get("function") or {}
                t_name = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    t_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(t_args, dict):
                        raise ValueError("Tool arguments must decode to a JSON object")
                    if t_name == "propose_hypotheses":
                        parsed = self._parse_hypotheses(t_args)
                        prior_low = {t.lower() for t in prior_titles}
                        hypotheses = [h for h in parsed if h["title"].lower() not in prior_low]
                        if not hypotheses:
                            hypotheses = parsed
                        output = {"status": "registered", "count": len(hypotheses)}
                    else:
                        output = self._execute_shared_tool(t_name, t_args)
                except Exception as exc:
                    output = {"error": f"{type(exc).__name__}: {exc}"}
                encoded = json.dumps(output, ensure_ascii=False)
                if len(encoded) > 22000:
                    encoded = encoded[:22000] + "...[truncated]"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": encoded})
                if hypotheses:
                    break
            if hypotheses:
                break

        if not hypotheses:
            prior_low = {t.lower() for t in prior_titles}
            defaults = [h for h in _default_hypotheses(self.num_drafts) if h["title"].lower() not in prior_low]
            hypotheses = defaults or _default_hypotheses(self.num_drafts)
        hypotheses = hypotheses[: self.num_drafts]
        for h in hypotheses:
            h["wave"] = wave_idx
        wave_path.write_text(json.dumps(hypotheses, indent=2, ensure_ascii=False), encoding="utf-8")
        if wave_idx > 1:
            combined = list(prior_hypotheses) + hypotheses
            self.plan_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
        return hypotheses

    def _phase2_research_and_hypothesize(self, profile_text: str) -> list[dict[str, Any]]:
        """Multi-turn Principal Investigator research session using live arXiv + code audit."""
        return self._phase2_plan_wave(1, profile_text, [])

    def _select_next_sprint(
        self, hypotheses: list[dict[str, Any]], used_draft_titles: set[str]
    ) -> dict[str, Any]:
        for hyp in hypotheses:
            if hyp["title"] not in used_draft_titles:
                papers = ", ".join(hyp.get("papers_used") or []) or "none cited yet"
                return {
                    "operator": "draft",
                    "parent_id": "stock",
                    "niche": hyp["niche"],
                    "title": hyp["title"],
                    "hypothesis": hyp["hypothesis"],
                    "prediction": hyp.get("prediction", ""),
                    "expected_mechanism": hyp.get("expected_mechanism", ""),
                    "papers_used": hyp.get("papers_used") or [],
                    "debug_depth": 0,
                    "brief": (
                        f"## Sprint Assignment: DRAFT ({hyp['niche']})\n"
                        f"- **Title:** {hyp['title']}\n"
                        f"- **Hypothesis:** {hyp['hypothesis']}\n"
                        f"- **Falsifiable prediction:** {hyp.get('prediction', '')}\n"
                        f"- **Papers cited:** {papers}\n"
                        f"- **Expected mechanism:** {hyp.get('expected_mechanism', '')}\n"
                        f"- **Suggested modules:** {hyp.get('target_modules', [])}\n\n"
                        "Inspect the relevant `fedot/` / `golem/` code, implement this mechanism cleanly, "
                        "run a **falsifiable L0 Mechanism Lab A/B test** in `run_python` (proving your new code executes, "
                        "avoids in-sample leakage, and shows the intended mechanistic effect vs stock), "
                        "run `run_stage0(include_optimizer=True)`, then call `submit_candidate`."
                    ),
                }

        buggy = self.archive.buggy_nodes(max_debug_depth=self.max_debug_depth)
        if buggy:
            target = buggy[-1]
            node = self.archive.get_node(target["node_id"])
            return {
                "operator": "debug",
                "parent_id": node["node_id"],
                "niche": node["niche"],
                "title": f"Fix {node['title']}",
                "hypothesis": node["hypothesis"],
                "prediction": node.get("prediction", ""),
                "papers_used": node.get("papers_used") or [],
                "debug_depth": int(node["debug_depth"]) + 1,
                "brief": (
                    f"## Sprint Assignment: DEBUG `{node['node_id']}` (attempt {node['debug_depth'] + 1}/{self.max_debug_depth})\n"
                    f"- **Original idea:** {node['title']} — {node['hypothesis']}\n"
                    f"- **Stage failed:** {node.get('stage_reached')}\n"
                    f"- **Error / Traceback:**\n```\n{node.get('traceback') or 'unknown error'}\n```\n\n"
                    f"- **Current diff vs stock:**\n```diff\n{node.get('patch_diff', '')[:6000]}\n```\n\n"
                    "Fix the root cause cleanly without weakening the core algorithmic mechanism. "
                    "Verify with `run_python` and `run_stage0`, then call `submit_candidate`."
                ),
            }

        winners = self.archive.winning_niches(allow_fast_fallback=self.fast_only_gate)
        if not self.mvp_mode and len(winners) >= 2:
            a, b = winners[0], winners[1]
            pair = (a["node_id"], b["node_id"])
            if pair not in self._combined_pairs:
                self._combined_pairs.add(pair)
                node_a = self.archive.get_node(a["node_id"])
                node_b = self.archive.get_node(b["node_id"])
                ev_a = node_a.get("full_eval") or node_a.get("fast_eval") or {}
                ev_b = node_b.get("full_eval") or node_b.get("fast_eval") or {}
                lbl_a = "full DEV" if node_a.get("full_eval") else "fast DEV"
                lbl_b = "full DEV" if node_b.get("full_eval") else "fast DEV"
                gain_a = float(ev_a.get("mean_relative_gain_pct") or 0.0)
                gain_b = float(ev_b.get("mean_relative_gain_pct") or 0.0)
                return {
                    "operator": "combine",
                    "parent_id": node_a["node_id"],
                    "niche": f"{node_a['niche']}+{node_b['niche']}",
                    "title": f"Combine {node_a['niche']} + {node_b['niche']}",
                    "hypothesis": f"Stacking {node_b['title']} onto {node_a['title']} compounds gains across task regimes.",
                    "prediction": "Outperforms both individual niche elites on the sanity gate without hurting runtime.",
                    "papers_used": list(set((node_a.get("papers_used") or []) + (node_b.get("papers_used") or []))),
                    "debug_depth": 0,
                    "brief": (
                        f"## Sprint Assignment: COMBINE `{node_a['node_id']}` + `{node_b['node_id']}`\n"
                        f"Workspace starts from `{node_a['node_id']}` ({node_a['title']}, "
                        f"{lbl_a} {gain_a:+.2f}%).\n"
                        f"Integrate the complementary winning mechanism from `{node_b['node_id']}` ({node_b['title']}, "
                        f"{lbl_b} {gain_b:+.2f}%):\n"
                        f"```diff\n{node_b.get('patch_diff', '')[:7000]}\n```\n\n"
                        "Resolve interactions cleanly, verify with `run_stage0`, and call `submit_candidate`."
                    ),
                }

        parent_id = self.archive.best_node_id or (winners[0]["node_id"] if winners else "stock")
        parent_desc = "stock FEDOT"
        parent_diff = ""
        niche = "other"
        if parent_id != "stock":
            pnode = self.archive.get_node(parent_id)
            niche = pnode["niche"]
            pev = pnode.get("full_eval") or pnode.get("fast_eval") or {}
            plbl = "full DEV" if pnode.get("full_eval") else "fast DEV"
            pgain = float(pev.get("mean_relative_gain_pct") or 0.0)
            parent_desc = f"`{parent_id}` ({pnode['title']}, {plbl} gain={pgain:+.2f}%)"
            parent_diff = f"\n- **Parent diff vs stock:**\n```diff\n{pnode.get('patch_diff', '')[:6000]}\n```\n"
        return {
            "operator": "improve",
            "parent_id": parent_id,
            "niche": niche,
            "title": f"Improve on {parent_id}",
            "hypothesis": f"Next literature-backed algorithmic upgrade building on {parent_desc}.",
            "prediction": "Exceeds parent by >=0.5% mean gain across task regimes without regressions.",
            "papers_used": [],
            "debug_depth": 0,
            "brief": (
                f"## Sprint Assignment: IMPROVE on {parent_desc}\n"
                f"{parent_diff}\n"
                + (
                    "Check the Meta-Scratchpad and arXiv literature (`search_arxiv`) for a deeper algorithmic "
                    if self.enable_arxiv
                    else "Check the Meta-Scratchpad, X-ray profile, and `fedot/`/`golem/` code for a deeper algorithmic "
                )
                + "improvement addressing whichever task regime (binary / multiclass / regression) still lags. "
                "Do NOT tweak numeric constants blindly. Verify with `run_python` and `run_stage0`, then call `submit_candidate`."
            ),
        }

    def _execute_sprint_tool(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        if name in ("search_arxiv", "read_arxiv_paper", "search_scientific_web", "list_files", "search_code", "read_file"):
            return self._execute_shared_tool(name, args), None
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
        if name == "run_stage0":
            changed_paths = sorted(self.workspace.changed_files().keys())
            out = self.evaluator.run_contract_smoke(
                self.workspace.candidate_root,
                changed_paths=changed_paths,
                patch_diff=self.workspace.diff(),
            )
            if args.get("include_optimizer", False):
                out["optimizer_smoke"] = self.evaluator.run_optimizer_smoke(self.workspace.candidate_root)
            return out, None
        if name == "submit_candidate":
            submission = {
                "title": args.get("title", ""),
                "hypothesis": args.get("hypothesis", ""),
                "prediction": args.get("prediction", ""),
                "papers_used": args.get("papers_used") or [],
                "reflection": args.get("reflection", ""),
            }
            return {"status": "submitted_for_sanity_gate"}, submission
        raise ValueError(f"Unknown sprint tool: {name!r}")

    def _run_sprint(self, assignment: dict[str, Any], profile_text: str) -> dict[str, Any] | None:
        parent_id = assignment["parent_id"]
        if parent_id == "stock":
            self.workspace.reset_to_overlay(None)
        else:
            parent_node = self.archive.get_node(parent_id)
            self.workspace.reset_to_overlay(parent_node["changed_files"])
        parent_changed = self.workspace.changed_files()

        sys_prompt = build_system_prompt(
            self.evaluator.cpus,
            self.evaluator.fast_seconds,
            self.evaluator.full_seconds,
            mode=self.mode,
            enable_arxiv=self.enable_arxiv,
        )
        initial_user = (
            f"{profile_text}\n\n"
            f"{self.harness_memory.render_prompt_block()}\n\n"
            f"{FEDOT_OPTIMIZATION_STRATEGY_MAP}\n\n"
            f"## Solution Archive\n{self.archive.render_summary()}\n\n"
            f"## Meta-Scratchpad (Distilled Lessons)\n{self.archive.read_scratchpad()}\n\n"
            f"{assignment['brief']}\n\n"
            f"You have at most {self.sprint_steps} tool turns in this sprint. "
            "Verify your mechanism with `run_python` and `run_stage0`, then call `submit_candidate`."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": initial_user},
        ]

        submission: dict[str, Any] | None = None
        no_tool_streak = 0
        lab_verified = False

        sprint_tools = self._sprint_tools()
        for step in range(1, self.sprint_steps + 1):
            stopped, _ = self._check_budget_or_stop()
            if stopped:
                break
            resp = _chat_with_length_recovery(self.client, messages, sprint_tools)
            messages.append(resp["message"])

            if not resp["tool_calls"]:
                no_tool_streak += 1
                if no_tool_streak >= 2:
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": f"Use a tool or call `submit_candidate` (remaining sprint turns: {self.sprint_steps - step}).",
                    }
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
                    output, sub = self._execute_sprint_tool(t_name, t_args)
                    if t_name == "run_python" and output.get("returncode") == 0:
                        lab_verified = True
                    elif t_name == "run_stage0" and output.get("passed"):
                        lab_verified = True
                    if sub is not None:
                        submission = sub
                except Exception as exc:
                    output = {"error": f"{type(exc).__name__}: {exc}"}

                encoded = json.dumps(output, ensure_ascii=False)
                if len(encoded) > 24000:
                    encoded = encoded[:24000] + "...[truncated]"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": encoded})
                if submission is not None:
                    break
            if submission is not None:
                break
            if self.sprint_steps >= 6 and step == self.sprint_steps - 2:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Two tool turns remaining in this sprint. Finish your edits cleanly, "
                            "run a quick verification (`run_python` / `run_stage0`), and call `submit_candidate`."
                        ),
                    }
                )

        changed = self.workspace.changed_files()
        if not changed or changed == parent_changed:
            return self.archive.record(
                parent_id=parent_id,
                title=assignment["title"],
                hypothesis=assignment["hypothesis"],
                prediction=assignment.get("prediction", ""),
                papers_used=assignment.get("papers_used") or [],
                changed_files={},
                patch_diff="",
                reflection="No new file edits produced beyond parent in sprint.",
                niche=assignment["niche"],
                operator=assignment["operator"],
                debug_depth=assignment["debug_depth"],
                stage0_pass=False,
                stage_reached="no_changes",
            )

        patch_diff = self.workspace.diff()
        novelty = self.archive.check_diff_novelty(parent_id, patch_diff)
        title = (submission or {}).get("title") or assignment["title"]
        hypothesis = (submission or {}).get("hypothesis") or assignment["hypothesis"]
        prediction = (submission or {}).get("prediction") or assignment.get("prediction", "")
        papers_used = list(
            dict.fromkeys((assignment.get("papers_used") or []) + ((submission or {}).get("papers_used") or []))
        )
        reflection = (submission or {}).get("reflection") or f"Auto-evaluated after {assignment['operator']} sprint."

        changed_paths = sorted(changed.keys())
        stage0 = self.evaluator.run_contract_smoke(
            self.workspace.candidate_root,
            changed_paths=changed_paths,
            patch_diff=self.workspace.diff(),
        )
        patch_scope = stage0.get("patch_scope")
        if not stage0["passed"]:
            return self.archive.record(
                parent_id=parent_id,
                title=title,
                hypothesis=hypothesis,
                prediction=prediction,
                papers_used=papers_used,
                novelty=novelty,
                changed_files=changed,
                patch_diff=patch_diff,
                reflection=reflection,
                niche=assignment["niche"],
                operator=assignment["operator"],
                debug_depth=assignment["debug_depth"],
                stage0_pass=False,
                stage_reached="stage0_failed",
                traceback=stage0.get("error"),
                lab_verified=lab_verified,
                patch_scope=patch_scope,
            )
        audit_report = None
        if self.auditor is not None:
            audit_report = self.auditor.audit_patch(
                title=title,
                hypothesis=hypothesis,
                expected_mechanism=assignment.get("expected_mechanism") or hypothesis,
                patch_diff=patch_diff,
                changed_paths=changed_paths,
                stage0_summary=stage0,
                extra_checks=self.harness_memory.render_auditor_addenda(),
            )
            audit_verdict = str(audit_report.get("verdict") or "").strip().upper()
            if audit_verdict != "PASS" or bool(audit_report.get("fallback")):
                stage_name = "auditor_blocked" if audit_verdict == "BLOCK" else "auditor_error"
                block_msg = "; ".join(
                    audit_report.get("reasons")
                    or [audit_report.get("audit_error") or f"Blocked/failed by L0 CodeAuditor ({audit_verdict or 'ERROR'})"]
                )
                return self.archive.record(
                    parent_id=parent_id,
                    title=title,
                    hypothesis=hypothesis,
                    prediction=prediction,
                    papers_used=papers_used,
                    novelty=novelty,
                    changed_files=changed,
                    patch_diff=patch_diff,
                    reflection=reflection,
                    niche=assignment["niche"],
                    operator=assignment["operator"],
                    debug_depth=assignment["debug_depth"],
                    stage0_pass=True,
                    stage_reached=stage_name,
                    traceback=block_msg,
                    auditor_report=audit_report,
                    lab_verified=lab_verified,
                    patch_scope=patch_scope,
                )

        cascade = self.evaluator.evaluate_cascade(
            self.workspace.candidate_root,
            fast_prune_threshold=self.fast_prune_threshold,
            stage0_override=stage0,
            skip_full=self.fast_only_gate,
            changed_paths=changed_paths,
        )

        fast_ev = anonymize_eval_report(cascade["fast_eval"]) if (self.anonymize and cascade.get("fast_eval")) else cascade.get("fast_eval")
        full_ev = anonymize_eval_report(cascade["full_eval"]) if (self.anonymize and cascade.get("full_eval")) else cascade.get("full_eval")
        if not (submission or {}).get("reflection"):
            reflection = f"Auto-evaluated after {assignment['operator']} sprint ({cascade['stage_reached']})."

        return self.archive.record(
            parent_id=parent_id,
            title=title,
            hypothesis=hypothesis,
            prediction=prediction,
            papers_used=papers_used,
            novelty=novelty,
            changed_files=changed,
            patch_diff=patch_diff,
            reflection=reflection,
            niche=assignment["niche"],
            operator=assignment["operator"],
            debug_depth=assignment["debug_depth"],
            stage0_pass=cascade["stage0"]["passed"],
            stage_reached=cascade["stage_reached"],
            traceback=cascade.get("traceback"),
            fast_eval=fast_ev,
            full_eval=full_ev,
            auditor_report=audit_report,
            lab_verified=lab_verified,
            patch_scope=cascade.get("patch_scope") or patch_scope,
        )

    def export_node(self, node_id: str, dest: Path) -> Path:
        """Export a single recorded node overlay and return its fedot_source directory."""
        node = self.archive.get_node(node_id)
        dest = Path(dest)
        self.workspace.export_overlay(
            dest,
            node["changed_files"],
            {
                "agent_type": "evolve",
                "node_id": node_id,
                "mode": self.mode,
                "title": node["title"],
                "niche": node["niche"],
                "hypothesis": node["hypothesis"],
                "prediction": node.get("prediction", ""),
                "papers_used": node.get("papers_used", []),
                "auditor_verdict": node.get("auditor_verdict"),
                "auditor_report": node.get("auditor_report"),
                "lab_verified": node.get("lab_verified"),
                "reflection": node["reflection"],
                "full_eval": node["full_eval"],
                "fast_eval": node["fast_eval"],
            },
        )
        return dest / "fedot_source"

    def export_portfolio(self) -> list[dict[str, Any]]:
        """Export Top-K audited portfolio candidates to run_dir/portfolio/."""
        selected = self.archive.top_k_portfolio(
            self.top_k_export, allow_fast_fallback=self.fast_only_gate
        )
        exported: list[dict[str, Any]] = []
        portfolio_dir = self.run_dir / "portfolio"
        portfolio_dir.mkdir(parents=True, exist_ok=True)
        for idx, summary in enumerate(selected, start=1):
            nid = summary["node_id"]
            node = self.archive.get_node(nid)
            dest = portfolio_dir / f"cand-{idx:02d}-{nid}"
            self.workspace.export_overlay(
                dest,
                node["changed_files"],
                {
                    "agent_type": "evolve",
                    "rank": idx,
                    "node_id": nid,
                    "mode": self.mode,
                    "title": node["title"],
                    "niche": node["niche"],
                    "hypothesis": node["hypothesis"],
                    "prediction": node.get("prediction", ""),
                    "papers_used": node.get("papers_used", []),
                    "auditor_verdict": node.get("auditor_verdict"),
                    "auditor_report": node.get("auditor_report"),
                    "lab_verified": node.get("lab_verified"),
                    "reflection": node["reflection"],
                    "full_eval": node["full_eval"],
                    "fast_eval": node["fast_eval"],
                },
            )
            exported.append(
                {
                    "rank": idx,
                    "node_id": nid,
                    "niche": node["niche"],
                    "title": node["title"],
                    "auditor_verdict": node.get("auditor_verdict"),
                    "export_dir": str(dest),
                    "fedot_source": str(dest / "fedot_source"),
                    "full_eval": node.get("full_eval"),
                }
            )
        (portfolio_dir / "index.json").write_text(
            json.dumps(exported, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return exported

    def _export_results(self, terminal_status: str, reason: str, profile_text: str) -> dict[str, Any]:
        best_id = self.archive.best_node_id
        best_dir = None
        holdout_eval = None
        if best_id is not None:
            node = self.archive.get_node(best_id)
            dest = self.run_dir / "best_candidate"
            self.workspace.export_overlay(
                dest,
                node["changed_files"],
                {
                    "agent_type": "evolve",
                    "mode": self.mode,
                    "best_node_id": best_id,
                    "title": node["title"],
                    "niche": node["niche"],
                    "hypothesis": node["hypothesis"],
                    "prediction": node.get("prediction", ""),
                    "papers_used": node.get("papers_used", []),
                    "reflection": node["reflection"],
                    "full_eval": node["full_eval"],
                    "fast_eval": node["fast_eval"],
                },
            )
            best_dir = str(dest)
            if self.run_holdout:
                holdout_eval = self.evaluator.evaluate_holdout(
                    dest / "fedot_source",
                    time_limit=self.holdout_seconds,
                )

        portfolio = self.export_portfolio()
        auditor_cost = round(self.auditor.client.total_cost, 6) if self.auditor is not None else 0.0
        result = {
            "agent_type": "evolve",
            "status": terminal_status,
            "reason": reason,
            "mode": self.mode,
            "suite": self.evaluator.suite,
            "model": self.client.model,
            "auditor_model": self.auditor.client.model if self.auditor is not None else None,
            "cpus": self.evaluator.cpus,
            "seed": self.evaluator.seed,
            "best_node_id": best_id,
            "elites_by_niche": self.archive.elites_by_niche,
            "portfolio_candidates": portfolio,
            "papers_consulted": self.papers_consulted,
            "best_candidate_dir": best_dir,
            "holdout_eval_summary": (
                {
                    "suite": holdout_eval["suite"],
                    "all_valid": holdout_eval["all_valid"],
                    "mean_relative_gain_pct": holdout_eval["mean_relative_gain_pct"],
                    "mean_gain_on_evolved_tasks_pct": holdout_eval.get("mean_gain_on_evolved_tasks_pct"),
                    "min_task_gain_pct": holdout_eval["min_task_gain_pct"],
                    "wins": holdout_eval["wins"],
                    "ties": holdout_eval["ties"],
                    "losses": holdout_eval["losses"],
                    "failures": holdout_eval["failures"],
                    "unverified": holdout_eval.get("unverified", []),
                }
                if holdout_eval
                else None
            ),
            "nodes_recorded": len(self.archive.nodes),
            "cost_usd": round(self.client.total_cost, 6),
            "auditor_cost_usd": auditor_cost,
            "total_cost_usd": round(self.client.total_cost + auditor_cost, 6),
            "prompt_tokens": self.client.total_prompt_tokens,
            "completion_tokens": self.client.total_completion_tokens,
        }
        (self.run_dir / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        papers_md = (
            "\n".join(f"- {p}" for p in self.papers_consulted)
            if self.papers_consulted
            else "- (none downloaded)"
        )
        report_lines = [
            "# EvolveAgent (Research-First AIDE + AlphaEvolve) Report",
            f"- **Status:** {terminal_status} ({reason})",
            f"- **Mode:** `{self.mode}` | **DEV Suite:** `{self.evaluator.suite}` | **Model:** `{self.client.model}` | **CPUs:** {self.evaluator.cpus} | **Seed:** {self.evaluator.seed}",
            f"- **Cost:** ${result['cost_usd']:.4f} | **Nodes:** {result['nodes_recorded']}",
            f"- **Best full-DEV node (Ladder gated):** `{best_id or 'none'}`",
            "",
            "## Papers Consulted",
            papers_md,
            "",
            profile_text,
            "",
            "## Meta-Scratchpad",
            self.archive.read_scratchpad(max_chars=8000),
            "",
            "## Solution Archive & MAP-Elites",
            self.archive.render_summary(max_nodes=50),
            "",
        ]
        if holdout_eval:
            report_lines.extend(
                [
                    f"## Independent Holdout Verification (`{holdout_eval['suite']}`, seed={self.evaluator.seed}, limit={holdout_eval['time_limit']}s)",
                    f"- Mean gain: `{holdout_eval['mean_relative_gain_pct']}%` | Evolved-only gain: `{holdout_eval.get('mean_gain_on_evolved_tasks_pct')}%` | Min task gain: `{holdout_eval['min_task_gain_pct']}%`",
                    f"- W/T/L/F: `{holdout_eval['wins']}/{holdout_eval['ties']}/{holdout_eval['losses']}/{holdout_eval['failures']}` | Stock evo ran: `{holdout_eval['stock_evolution_ran_count']}/{len(holdout_eval['tasks'])}` | Cand evo ran: `{holdout_eval['candidate_evolution_ran_count']}/{len(holdout_eval['tasks'])}`",
                    "- Unverified: " + "; ".join(holdout_eval.get("unverified") or []),
                    "",
                ]
            )
        if best_dir:
            report_lines.append(
                f"Exported ready-to-benchmark FEDOT source at `{best_dir}/fedot_source` "
                "(evaluate on TabArena-Lite / TabArena-Full with `tools/run_tabarena_fedot.py`)."
            )
        (self.run_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")
        return result

    def _run_sprint_safe(
        self,
        assignment: dict[str, Any],
        profile_text: str,
    ) -> dict[str, Any]:
        """Execute a sprint while isolating transient/upstream LLM API failures."""
        try:
            return self._run_sprint(assignment, profile_text)
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            return self.archive.record(
                parent_id=assignment.get("parent_id", "stock"),
                title=assignment.get("title", "unnamed sprint"),
                hypothesis=assignment.get("hypothesis", ""),
                prediction=assignment.get("prediction", ""),
                papers_used=assignment.get("papers_used") or [],
                changed_files={},
                patch_diff="",
                reflection=f"Sprint aborted due to runtime/API error: {err_text[:400]}",
                niche=assignment.get("niche", "other"),
                operator=assignment.get("operator", "draft"),
                debug_depth=int(assignment.get("debug_depth", 0)),
                stage0_pass=False,
                stage_reached="api_error",
                traceback=err_text[:2000],
            )

    def run(self) -> dict[str, Any]:
        _, profile_text = self._phase1_profile_and_baseline()
        stopped, stop_reason = self._check_budget_or_stop()
        if stopped:
            return self._export_results(stop_reason or "stopped", "Stopped after Phase 1", profile_text)

        used_draft_titles = {
            n["title"] for n in self.archive.nodes if n.get("operator") == "draft"
        }
        all_hypotheses: list[dict[str, Any]] = []
        sprints_done = len(self.archive.nodes)

        if self.num_waves == 1:
            all_hypotheses = self._phase2_research_and_hypothesize(profile_text)
            for _ in range(self.max_iterations):
                stopped, stop_reason = self._check_budget_or_stop()
                if stopped:
                    return self._export_results(
                        stop_reason or "stopped",
                        f"Stopped at cost=${self.client.total_cost:.4f}",
                        profile_text,
                    )
                assignment = self._select_next_sprint(all_hypotheses, used_draft_titles)
                if assignment["operator"] == "draft":
                    used_draft_titles.add(assignment["title"])
                node_record = self._run_sprint_safe(assignment, profile_text)
                if self.on_sprint_complete is not None and node_record is not None:
                    try:
                        self.on_sprint_complete(node_record)
                    except Exception:
                        pass
                sprints_done += 1
            self.harness_memory.distill_from_archive(self.archive.nodes, source_tag="wave_1")
            if self.on_wave_complete is not None:
                self.on_wave_complete(1, self.export_portfolio())
            return self._export_results(
                "completed",
                f"Completed {sprints_done} research sprints",
                profile_text,
            )

        for wave_idx in range(1, self.num_waves + 1):
            if sprints_done >= self.max_iterations:
                break
            stopped, stop_reason = self._check_budget_or_stop()
            if stopped:
                return self._export_results(
                    stop_reason or "stopped",
                    f"Stopped at cost=${self.client.total_cost:.4f} (before wave {wave_idx})",
                    profile_text,
                )
            wave_hyps = self._phase2_plan_wave(wave_idx, profile_text, all_hypotheses)
            all_hypotheses.extend(wave_hyps)

            wave_pending = [h for h in wave_hyps if h["title"] not in used_draft_titles]
            if not wave_pending:
                continue
            for _ in range(len(wave_pending)):
                if sprints_done >= self.max_iterations:
                    break
                stopped, stop_reason = self._check_budget_or_stop()
                if stopped:
                    return self._export_results(
                        stop_reason or "stopped",
                        f"Stopped at cost=${self.client.total_cost:.4f} (wave {wave_idx})",
                        profile_text,
                    )
                assignment = self._select_next_sprint(all_hypotheses, used_draft_titles)
                if assignment["operator"] == "draft":
                    used_draft_titles.add(assignment["title"])
                node_record = self._run_sprint_safe(assignment, profile_text)
                if self.on_sprint_complete is not None and node_record is not None:
                    try:
                        self.on_sprint_complete(node_record)
                    except Exception:
                        pass
                sprints_done += 1

            # Optional 1 follow-up debug/combine/improve sprint per wave when budget permits
            if sprints_done < self.max_iterations:
                stopped, _ = self._check_budget_or_stop()
                if not stopped and (self.archive.buggy_nodes(max_debug_depth=self.max_debug_depth) or len(self.archive.winning_niches(allow_fast_fallback=self.fast_only_gate)) >= 2):
                    assignment = self._select_next_sprint(all_hypotheses, used_draft_titles)
                    if assignment["operator"] != "draft":
                        node_record = self._run_sprint_safe(assignment, profile_text)
                        if self.on_sprint_complete is not None and node_record is not None:
                            try:
                                self.on_sprint_complete(node_record)
                            except Exception:
                                pass
                        sprints_done += 1

            self.harness_memory.distill_from_archive(self.archive.nodes, source_tag=f"wave_{wave_idx}")
            exported = self.export_portfolio()
            if self.on_wave_complete is not None:
                try:
                    self.on_wave_complete(wave_idx, exported)
                except Exception:
                    pass

        # Spend remaining iteration budget (if any) on combine/improve/debug sprints
        while sprints_done < self.max_iterations:
            stopped, stop_reason = self._check_budget_or_stop()
            if stopped:
                return self._export_results(
                    stop_reason or "stopped",
                    f"Stopped at cost=${self.client.total_cost:.4f}",
                    profile_text,
                )
            assignment = self._select_next_sprint(all_hypotheses, used_draft_titles)
            if assignment["operator"] == "draft":
                used_draft_titles.add(assignment["title"])
            node_record = self._run_sprint_safe(assignment, profile_text)
            if self.on_sprint_complete is not None and node_record is not None:
                try:
                    self.on_sprint_complete(node_record)
                except Exception:
                    pass
            sprints_done += 1

        return self._export_results(
            "completed",
            f"Completed {self.num_waves} waves ({sprints_done} sprints)",
            profile_text,
        )
