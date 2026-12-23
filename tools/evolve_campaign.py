#!/usr/bin/env python3
"""Run a continuous multi-round autonomous EvolveAgent improvement campaign.

Example (local generation + remote SSH 1-hour DEV-v2 paired verification):
  python tools/evolve_campaign.py \
    --campaign-dir runs/campaign_v1_2 \
    --fedot-root .runtime/FEDOT_evolve_v1_1_frozen \
    --max-rounds 5 --max-cost 10.0 \
    --ssh-host fedot-a --ssh-config ~/.ssh/fedot-1223.conf \
    --remote-work /root/fedot_work --remote-run-root /tmp/fedot_runs/dev_v2 \
    --baseline-results-dir runs/selectel-20261223-night/fedot-a/dev_v2/candidate_results/sel23-r10-super-s43-1h
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fedotllm.evolve_agent.campaign import AutonomousCampaign, CampaignConfig


def _load_dev_json_dirs(directories: list[Path]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for directory in directories:
        if not directory.is_dir():
            continue
        for p in sorted(directory.glob("*_c*.json")):
            if p.name == "summary.json":
                continue
            try:
                out[p.name] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
    return out


def _make_ssh_cluster_evaluator(
    *,
    ssh_hosts: list[str],
    ssh_config: Path | None,
    remote_work: str,
    remote_run_root: str,
    local_results_root: Path,
    baseline_dirs: list[Path],
    budget_s: int,
    seeds: list[int],
    poll_seconds: int = 60,
):
    ssh_base = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    scp_base = ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    if ssh_config is not None:
        ssh_base.extend(["-F", str(ssh_config)])
        scp_base.extend(["-F", str(ssh_config)])

    def _evaluate(round_idx: int, champ_root: Path, stack_dir: Path):
        stamp = int(time.time())
        base_job_id = f"campaign-r{round_idx}-{stamp}"
        # Partition seeds across available homogeneous same-CPU SSH hosts for parallel 1-wave runs
        host_seed_batches: list[tuple[str, list[int], str, Path]] = []
        n_hosts = max(1, len(ssh_hosts))
        for idx, host in enumerate(ssh_hosts):
            h_seeds = [s for i, s in enumerate(seeds) if i % n_hosts == idx]
            if not h_seeds:
                continue
            job_id = base_job_id if len(ssh_hosts) == 1 else f"{base_job_id}-s{'-'.join(str(x) for x in h_seeds)}"
            local_out = local_results_root / job_id
            local_out.mkdir(parents=True, exist_ok=True)
            host_seed_batches.append((host, h_seeds, job_id, local_out))

        with tempfile.TemporaryDirectory(prefix="campaign_tar_") as td:
            tar_path = Path(td) / f"{base_job_id}.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                tf.add(stack_dir, arcname=f"{base_job_id}_src")
            for host, h_seeds, job_id, _ in host_seed_batches:
                remote_src = f"{remote_work}/{base_job_id}_src"
                subprocess.run([*scp_base, str(tar_path), f"{host}:{remote_work}/"], check=True)
                queue_payload = json.dumps(
                    {
                        "job_id": job_id,
                        "kind": "dev_multibudget",
                        "suite": "openml_v2",
                        "fedot_source": remote_src,
                        "budgets": [budget_s],
                        "seeds": h_seeds,
                        "disable_early_prune": True,
                    },
                    indent=2,
                )
                remote_cmd = (
                    f"set -e; rm -rf {remote_src}; tar -xzf {remote_work}/{base_job_id}.tar.gz -C {remote_work}/; "
                    f"mkdir -p {remote_run_root}/candidate_queue; "
                    f"cat > {remote_run_root}/candidate_queue/01_{job_id}.json << 'EOF'\n{queue_payload}\nEOF"
                )
                subprocess.run([*ssh_base, host, remote_cmd], check=True)

        expected_total = 8 * len(seeds)
        deadline = time.monotonic() + max(budget_s * 2 + 1200, 5400)
        while time.monotonic() < deadline:
            time.sleep(poll_seconds)
            merged_got: dict[str, dict[str, Any]] = {}
            for host, _, job_id, local_out in host_seed_batches:
                subprocess.run(
                    [
                        "rsync",
                        "-az",
                        "-e",
                        " ".join(ssh_base),
                        f"{host}:{remote_run_root}/candidate_results/{job_id}/",
                        f"{local_out}/",
                    ],
                    check=False,
                )
                merged_got.update(_load_dev_json_dirs([local_out]))
            if len(merged_got) >= expected_total:
                break
        return _load_dev_json_dirs(baseline_dirs), _load_dev_json_dirs([x[3] for x in host_seed_batches])

    return _evaluate


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign-dir", type=Path, required=True)
    p.add_argument("--fedot-root", type=Path, required=True)
    p.add_argument("--max-rounds", type=int, default=5)
    p.add_argument("--max-cost", type=float, default=15.0)
    p.add_argument("--max-stale-rounds", type=int, default=2)
    p.add_argument("--max-stack-layers", type=int, default=3)
    p.add_argument("--model", default="deepseek/deepseek-v4.1-flash")
    p.add_argument("--auditor-model", default="openai/gpt-4.1-mini")
    p.add_argument("--drafts", type=int, default=5)
    p.add_argument("--waves", type=int, default=3)
    p.add_argument("--cpus", type=int, default=4)
    p.add_argument("--seed-context", type=Path, default=None)
    p.add_argument("--seed-harness-state", type=Path, default=None)
    p.add_argument("--ssh-host", type=str, default=None, help="Single SSH host or comma-separated homogeneous hosts (e.g. fedot-a,fedot-b)")
    p.add_argument("--ssh-config", type=Path, default=None)
    p.add_argument("--remote-work", type=str, default="/root/fedot_work")
    p.add_argument("--remote-run-root", type=str, default="/tmp/fedot_runs/dev_v2")
    p.add_argument("--baseline-results-dir", type=str, default=None, help="Single baseline dir or comma-separated dirs")
    p.add_argument("--eval-budget", type=int, default=3600)
    p.add_argument("--eval-seeds", type=str, default="42")
    args = p.parse_args(argv)

    evaluator = None
    if args.ssh_host and args.baseline_results_dir:
        hosts = [x.strip() for x in args.ssh_host.split(",") if x.strip()]
        bdirs = [Path(x.strip()) for x in args.baseline_results_dir.split(",") if x.strip()]
        seeds = [int(x.strip()) for x in args.eval_seeds.split(",") if x.strip()]
        evaluator = _make_ssh_cluster_evaluator(
            ssh_hosts=hosts,
            ssh_config=args.ssh_config,
            remote_work=args.remote_work,
            remote_run_root=args.remote_run_root,
            local_results_root=args.campaign_dir / "cluster_evals",
            baseline_dirs=bdirs,
            budget_s=args.eval_budget,
            seeds=seeds,
        )

    cfg = CampaignConfig(
        campaign_dir=args.campaign_dir,
        initial_fedot_root=args.fedot_root,
        repo_root=REPO_ROOT,
        max_rounds=args.max_rounds,
        max_campaign_cost_usd=args.max_cost,
        max_stale_rounds=args.max_stale_rounds,
        max_stack_layers=args.max_stack_layers,
        model=args.model,
        auditor_model=args.auditor_model,
        drafts=args.drafts,
        waves=args.waves,
        cpus=args.cpus,
        seed_context_path=args.seed_context,
        seed_harness_state=args.seed_harness_state,
    )
    campaign = AutonomousCampaign(cfg, paired_evaluator=evaluator)
    state = campaign.run()
    print(json.dumps(state, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
