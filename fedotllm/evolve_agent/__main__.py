"""CLI entry point for EvolveAgent (Research-First AIDE + AlphaEvolve)."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

from dotenv import dotenv_values

from .agent import EvolveOrchestrator
from .archive import SolutionArchive
from .auditor import CodeAuditor
from .coding_baseline import CodingAgentBaseline
from .dev_suite import list_holdout_tasks, list_tasks, resolve_holdout_suite, resolve_suite
from .evaluator import CACHE_SCHEMA_VERSION, DevEvaluator
from .harness_memory import HarnessMemory
from .profiler import profile_stock, render_profile_report
from .provider import OpenRouterClient
from .radar import AutoMLRadar
from .workspace import FedotWorkspace


def _check_runtime(python_executable: Path, fedot_root: Path) -> dict[str, str]:
    if not fedot_root.is_dir() or not (fedot_root / "fedot").is_dir():
        raise RuntimeError(f"Invalid FEDOT root: {fedot_root}")
    env = dict(
        PATH="/usr/bin:/bin:/usr/local/bin",
        PYTHONPATH=str(fedot_root),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    probe = (
        "from pathlib import Path; import sys, numpy, pandas, sklearn, golem; "
        "from fedot.api import main; "
        "assert Path(main.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()); "
        "print(Path(golem.__file__).resolve().parent)"
    )
    res = subprocess.run(
        [str(python_executable), "-B", "-c", probe, str(fedot_root)],
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Worker runtime check failed:\n{res.stderr.strip()[-1500:]}")
    return {"golem_root": res.stdout.strip().splitlines()[-1]}


def _ensure_openrouter_route(repo_root: Path) -> None:
    domain = f"gui/{os.getuid()}"
    plist = repo_root / "tools/local.fedotllm.openrouter-route.plist"
    if plist.is_file():
        if subprocess.run(
            ["launchctl", "print", f"{domain}/local.fedotllm.openrouter-route"],
            capture_output=True,
        ).returncode:
            subprocess.run(["launchctl", "bootstrap", domain, str(plist)], capture_output=True, check=False)
    route_script = repo_root / "tools/openrouter_route.py"
    if route_script.is_file():
        # Non-fatal if user lacks sudo/route privileges and OpenRouter is already reachable.
        subprocess.run(["/usr/bin/python3", str(route_script), "--apply"], capture_output=True, check=False)
    with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=20) as resp:
        if resp.status != 200:
            raise RuntimeError(f"OpenRouter models endpoint returned HTTP {resp.status}")


def _load_api_key(repo_root: Path) -> str:
    key = os.environ.get("FEDOTLLM_LLM_API_KEY")
    if not key:
        for candidate in (repo_root.parent / ".env", repo_root / ".env"):
            if candidate.is_file():
                key = dotenv_values(candidate).get("FEDOTLLM_LLM_API_KEY")
                if key:
                    break
    if not key:
        raise RuntimeError("FEDOTLLM_LLM_API_KEY not found in environment or .env")
    return key


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    runtime = repo_root / ".runtime"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Output run directory (e.g. runs/evolve-scientist-01)")
    parser.add_argument(
        "--agent-type",
        choices=["evolve", "coding_baseline"],
        default="evolve",
        help="Agent architecture: 'evolve' (research-first) or 'coding_baseline' (plain coding agent)",
    )
    parser.add_argument("--mode", choices=["general", "domain"], default="general")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Team dataset directory with manifest.json (for --mode domain)")
    parser.add_argument("--suite", choices=["auto", "openml", "openml_v2", "synthetic", "domain"], default="auto")
    parser.add_argument("--model", default="deepseek/deepseek-v4.1-flash", help="OpenRouter model slug")
    parser.add_argument("--provider", default=None, help="Optional OpenRouter provider slug (e.g. z-ai)")
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high"],
        default="medium",
    )
    parser.add_argument("--drafts", type=int, default=4, help="Initial diverse hypotheses per wave")
    parser.add_argument("--waves", type=int, default=1, help="Number of orthogonal research waves (e.g. 4 x 4 = 16 hypotheses)")
    parser.add_argument("--auditor-model", type=str, default="openai/gpt-4.1-mini", help="Independent second-family model for fail-closed L0 CodeAuditor (empty string disables)")
    parser.add_argument("--fast-prune-threshold", type=float, default=-10.0, help="Fast DEV catastrophe prune threshold (%%)")
    parser.add_argument("--fast-only-gate", action="store_true", help="Skip local full DEV tier when full 900s/3600s verification runs remotely")
    parser.add_argument("--top-k-export", type=int, default=5, help="Number of diverse audited portfolio candidates to export")
    parser.add_argument("--extra-profile", type=Path, default=None, help="Optional leak-free markdown report appended to Phase 1 X-Ray")
    parser.add_argument("--harness-state", type=Path, default=None, help="Optional versioned harness_state.json to seed self-evolving skills and auditor addenda")
    parser.add_argument("--distill-harness", action="store_true", help="Offline deterministic harness self-improvement distillation (no LLM)")
    parser.add_argument("--distill-archives", type=Path, nargs="*", default=None, help="Archive JSON files to mine failure signatures from (--distill-harness)")
    parser.add_argument("--distill-verdict", type=Path, default=None, help="Same-hardware mvp_verdict JSON to mine 1h timeout/survival rules from (--distill-harness)")
    parser.add_argument("--radar-state", type=Path, default=None, help="Optional radar_state.json to inject fresh AutoML papers & ecosystem releases into planning")
    parser.add_argument("--update-radar", action="store_true", help="Poll arXiv, OpenAlex, and ecosystem GitHub releases into radar_state.json and exit (no LLM)")
    parser.add_argument("--radar-days", type=int, default=90, help="Lookback window in days for --update-radar")
    parser.add_argument("--max-iterations", type=int, default=8, help="Total orchestrated sprints")
    parser.add_argument("--sprint-steps", type=int, default=24, help="Max LLM turns per sprint")
    parser.add_argument("--baseline-steps", type=int, default=48, help="Max LLM turns for --agent-type coding_baseline")
    parser.add_argument("--planner-steps", type=int, default=6, help="Max PI research turns in Phase 2")
    parser.add_argument("--max-cost", type=float, default=5.0)
    parser.add_argument("--min-margin", type=float, default=0.5, help="The Ladder minimum mean gain margin (%%) for promotion")
    parser.add_argument("--mvp-mode", action="store_true", help="Clean MVP loop: no live arXiv, linear draft/debug/improve without combine")
    parser.add_argument("--no-arxiv", action="store_true", help="Disable live arXiv search/read tools")
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument("--fast-seconds", type=int, default=25)
    parser.add_argument("--full-seconds", type=int, default=60)
    parser.add_argument("--holdout-seconds", type=int, default=None, help="Per-task budget for independent holdout check")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip post-export independent holdout check")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional stratified row cap for DEV/calibration tasks")
    parser.add_argument("--no-cache", action="store_true", help="Ignore cached stock baselines/profiles and recompute fresh")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fedot-root", type=Path, default=runtime / "FEDOT")
    parser.add_argument("--python-executable", type=Path, default=runtime / "worker/bin/python")
    parser.add_argument("--check", action="store_true", help="Verify runtime and exit")
    parser.add_argument("--smoke-only", action="store_true", help="Run separated smoke + regression checks on stock FEDOT and exit")
    parser.add_argument("--calibrate-dev", action="store_true", help="Run empirical stock DEV calibration and exit")
    parser.add_argument("--calibrate-tasks", type=str, default=None, help="Comma-separated DEV task names for --calibrate-dev")
    parser.add_argument("--calibrate-budgets", type=str, default=None, help="Comma-separated seconds budgets for --calibrate-dev")
    parser.add_argument("--aa-check", action="store_true", help="Run stock(seed_a) vs stock(seed_b) A/A noise floor check on DEV and exit")
    parser.add_argument("--aa-seeds", type=str, default="42,43", help="Two comma-separated seeds for --aa-check")
    parser.add_argument("--compare-candidate", type=Path, default=None, help="Run offline paired smoke/regression/holdout check for an exported fedot_source (no LLM)")
    parser.add_argument("--profile-stock-only", action="store_true", help="Run Phase 1 X-ray stock profiler and exit")
    parser.add_argument("--eval-stock-only", action="store_true", help="Run & cache stock DEV baseline then exit")
    parser.add_argument("--skip-route-check", action="store_true", help="Skip OpenRouter VPN route check")
    args = parser.parse_args(argv)

    if args.distill_harness:
        if args.run is None:
            parser.error("--run is required with --distill-harness")
        hm = HarnessMemory(args.run, seed_state_path=args.harness_state)
        summary: dict[str, object] = {"archives": [], "verdict": None}
        for ap in (args.distill_archives or []):
            if ap.is_file():
                data = json.loads(ap.read_text(encoding="utf-8"))
                nodes = data.get("nodes") if isinstance(data, dict) else data
                if isinstance(nodes, list):
                    summary["archives"].append(
                        {"path": str(ap), **hm.distill_from_archive(nodes, source_tag=ap.parent.name or ap.name)}
                    )
        if args.distill_verdict is not None and args.distill_verdict.is_file():
            vdata = json.loads(args.distill_verdict.read_text(encoding="utf-8"))
            summary["verdict"] = hm.ingest_mvp_verdict(vdata, source_tag=args.distill_verdict.name)
        summary["harness_version"] = hm.state.get("version")
        summary["state_path"] = str(hm.state_path)
        summary["prompt_preview"] = hm.render_prompt_block()
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.update_radar:
        if args.run is None:
            parser.error("--run is required with --update-radar")
        radar = AutoMLRadar(args.run, seed_state_path=args.radar_state)
        res = radar.scan(days_back=args.radar_days)
        res["digest_preview"] = radar.render_prompt_block()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "domain" and args.dataset_dir is None:
        parser.error("--dataset-dir is required when --mode domain")

    fedot_root = args.fedot_root.resolve(strict=True)
    python_exec = args.python_executable.absolute()
    if not python_exec.exists():
        raise FileNotFoundError(f"Worker python not found: {python_exec}")
    info = _check_runtime(python_exec, fedot_root)
    golem_root = Path(info["golem_root"])
    resolved_suite = "domain" if args.dataset_dir is not None else resolve_suite(args.suite)
    resolved_holdout = resolve_holdout_suite("auto")

    if args.check:
        print(
            json.dumps(
                {
                    "status": "ready",
                    "agent_type": args.agent_type,
                    "mode": args.mode,
                    "cache_schema_version": CACHE_SCHEMA_VERSION,
                    "suite": resolved_suite,
                    "fast_tasks": list_tasks("fast", suite=resolved_suite, dataset_dir=args.dataset_dir),
                    "full_tasks": list_tasks("full", suite=resolved_suite, dataset_dir=args.dataset_dir),
                    "holdout_suite": resolved_holdout,
                    "holdout_tasks": list_holdout_tasks(resolved_holdout),
                    "fedot_root": str(fedot_root),
                    "golem_root": str(golem_root),
                    "python": str(python_exec),
                    "cpus": args.cpus,
                },
                indent=2,
            )
        )
        return 0

    if args.run is None:
        parser.error("--run is required unless --check is set")

    run_dir = args.run.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    evaluator = DevEvaluator(
        run_dir,
        fedot_root,
        python_exec,
        cpus=args.cpus,
        fast_seconds=args.fast_seconds,
        full_seconds=args.full_seconds,
        seed=args.seed,
        suite=resolved_suite,
        dataset_dir=args.dataset_dir,
        max_rows_override=args.max_rows,
        use_cache=not args.no_cache,
    )

    if args.smoke_only:
        out = {
            "contract_smoke": evaluator.run_contract_smoke(fedot_root),
            "optimizer_smoke": evaluator.run_optimizer_smoke(fedot_root),
            "regressions": evaluator.run_regression_suite(fedot_root),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.calibrate_dev:
        cal_tasks = [t.strip() for t in args.calibrate_tasks.split(",") if t.strip()] if args.calibrate_tasks else None
        cal_budgets = [int(x.strip()) for x in args.calibrate_budgets.split(",") if x.strip()] if args.calibrate_budgets else None
        cal = evaluator.calibrate_dev(task_names=cal_tasks, time_limits=cal_budgets)
        print(json.dumps(cal, indent=2, ensure_ascii=False))
        return 0

    if args.aa_check:
        parts = [int(x.strip()) for x in args.aa_seeds.split(",") if x.strip()]
        if len(parts) != 2:
            parser.error("--aa-seeds must contain exactly two comma-separated integers")
        aa = evaluator.run_aa_noise_check(seeds=(parts[0], parts[1]), mode="full")
        print(json.dumps(aa, indent=2, ensure_ascii=False))
        return 0

    if args.compare_candidate is not None:
        cand_src = args.compare_candidate.resolve(strict=True)
        stock_reg = evaluator.run_regression_suite(fedot_root)
        cand_reg = evaluator.run_regression_suite(cand_src)
        out = {
            "candidate_source": str(cand_src),
            "smoke": {
                "contract": evaluator.run_contract_smoke(cand_src),
                "optimizer": evaluator.run_optimizer_smoke(cand_src),
            },
            "regressions": {
                "stock": stock_reg,
                "candidate": cand_reg,
                "diff": evaluator.compare_regressions(stock_reg, cand_reg),
            },
        }
        if not args.skip_holdout:
            out["holdout"] = evaluator.evaluate_holdout(
                cand_src,
                time_limit=args.holdout_seconds,
            )
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.profile_stock_only:
        prof = profile_stock(evaluator)
        print(render_profile_report(prof, anonymize=(args.mode == "general")))
        return 0

    if args.eval_stock_only:
        fast_base = evaluator.get_or_run_stock_baseline("fast")
        full_base = evaluator.get_or_run_stock_baseline("full")
        print(json.dumps({"suite": resolved_suite, "fast": fast_base["tasks"], "full": full_base["tasks"]}, indent=2))
        return 0

    if not args.skip_route_check:
        _ensure_openrouter_route(repo_root)

    api_key = _load_api_key(repo_root)
    workspace = FedotWorkspace(fedot_root, run_dir / "workspace", golem_root=golem_root)
    client = OpenRouterClient(
        api_key,
        model=args.model,
        provider=args.provider,
        reasoning_effort=args.reasoning_effort,
        trace_dir=run_dir / "trace",
    )
    if args.agent_type == "coding_baseline":
        runner = CodingAgentBaseline(
            run_dir=run_dir,
            workspace=workspace,
            evaluator=evaluator,
            client=client,
            mode=args.mode,
            max_steps=args.baseline_steps,
            max_cost=args.max_cost,
            min_improvement_margin=args.min_margin,
            run_holdout=not args.skip_holdout,
            holdout_seconds=args.holdout_seconds,
        )
        result = runner.run()
    else:
        archive = SolutionArchive(run_dir, min_improvement_margin=args.min_margin)
        harness_memory = HarnessMemory(run_dir, seed_state_path=args.harness_state)
        radar = AutoMLRadar(run_dir, seed_state_path=args.radar_state) if args.radar_state is not None else None
        auditor = None
        if args.auditor_model:
            aud_client = OpenRouterClient(
                api_key,
                model=args.auditor_model,
                reasoning_effort="low",
                max_tokens=2000,
                trace_dir=run_dir / "trace_auditor",
            )
            auditor = CodeAuditor(aud_client)
        orchestrator = EvolveOrchestrator(
            run_dir=run_dir,
            workspace=workspace,
            evaluator=evaluator,
            archive=archive,
            client=client,
            mode=args.mode,
            num_drafts=args.drafts,
            num_waves=args.waves,
            max_iterations=args.max_iterations,
            sprint_steps=args.sprint_steps,
            planner_steps=args.planner_steps,
            max_cost=args.max_cost,
            run_holdout=not args.skip_holdout,
            holdout_seconds=args.holdout_seconds,
            enable_arxiv=not (args.no_arxiv or args.mvp_mode),
            mvp_mode=args.mvp_mode,
            auditor=auditor,
            top_k_export=args.top_k_export,
            fast_prune_threshold=args.fast_prune_threshold,
            fast_only_gate=args.fast_only_gate,
            harness_memory=harness_memory,
            radar=radar,
            extra_profile_text=(
                args.extra_profile.read_text(encoding="utf-8")
                if args.extra_profile is not None and args.extra_profile.is_file()
                else ""
            ),
        )
        result = orchestrator.run()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
