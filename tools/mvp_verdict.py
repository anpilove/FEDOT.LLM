#!/usr/bin/env python3
"""Strict same-hardware multi-server DEV-v2 MVP verdict generator.

Enforces three non-negotiable scientific safeguards:
1. Same-hardware pairing only — NEVER pools or compares metrics across different
   CPU architectures or hosts (Selectel #1, Selectel #2, wb-h200, Teleport).
2. Strict separation between autonomous EvolveAgent candidates and protocol
   calibration controls (Gold-1/Gold-2/Anti-Gold are reported separately and
   NEVER credited to EvolveAgent).
3. Auditable, fail-closed MVP promotion rules (`PROMOTE_CANDIDATE`,
   `PROMISING_NEEDS_SEEDS`, `INCONCLUSIVE`, `REJECT`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

DEV_V2_ORDER: tuple[str, ...] = (
    "adult",
    "jasmine",
    "MagicTelescope",
    "steel-plates-fault",
    "fabert",
    "volkert",
    "socmob",
    "Ailerons",
)


@dataclass(frozen=True)
class HostSpec:
    host_id: str
    hw_label: str
    local_dir: Path
    stock_prefixes: tuple[str, ...]


DEFAULT_HOSTS: tuple[HostSpec, ...] = (
    HostSpec(
        host_id="selectel-1",
        hw_label="Selectel #1 AMD EPYC 9754 (96 vCPU / 192 GB)",
        local_dir=REPO_ROOT / "runs" / "selectel-epyc9754-dev-v2",
        stock_prefixes=("sel-stock-v1-clean",),
    ),
    HostSpec(
        host_id="selectel-2",
        hw_label="Selectel #2 AMD EPYC 9754 (64 vCPU / 128 GB)",
        local_dir=REPO_ROOT / "runs" / "selectel2-epyc9754-64c-dev-v2",
        stock_prefixes=("sel2-stock-v1-clean",),
    ),
    HostSpec(
        host_id="wb-h200",
        hw_label="wb-h200 Intel Xeon Gold 6530 (32 CPU)",
        local_dir=REPO_ROOT / "runs" / "h200-dev-v2-calibration",
        stock_prefixes=("h200-stock-v1-clean",),
    ),
    HostSpec(
        host_id="teleport-rc",
        hw_label="Teleport research-cluster AMD EPYC 7643 (32 CPU)",
        local_dir=REPO_ROOT / "runs" / "rc-epyc7643-dev-v2",
        stock_prefixes=("rc-stock-v1-clean", "stock-v1-clean"),
    ),
)


def rel_gain(stock_val: float, cand_val: float, higher_is_better: bool) -> float:
    denom = max(abs(stock_val), 1e-12)
    if higher_is_better:
        return 100.0 * (cand_val - stock_val) / denom
    return 100.0 * (stock_val - cand_val) / denom


def compute_stats(gains: list[float]) -> dict[str, Any]:
    if not gains:
        return {"n": 0, "mean": None, "median": None, "iqm": None, "l1o_min": None}
    sg = sorted(gains)
    n = len(sg)
    k = n // 4
    iqm = sum(sg[k : n - k]) / len(sg[k : n - k]) if n >= 4 else float(statistics.median(sg))
    l1o_min = min((sum(sg) - x) / (n - 1) for x in sg) if n >= 2 else None
    return {
        "n": n,
        "mean": round(sum(sg) / n, 4),
        "median": round(float(statistics.median(sg)), 4),
        "iqm": round(float(iqm), 4),
        "l1o_min": round(float(l1o_min), 4) if l1o_min is not None else None,
    }


def sum_hook_errors(ht: Any) -> int:
    if not isinstance(ht, dict):
        return 0
    total = 0
    for k, v in ht.items():
        if k == "hook_error_count" and isinstance(v, (int, float)) and not isinstance(v, bool):
            total += int(v)
        elif isinstance(v, dict):
            total += sum_hook_errors(v)
    return total


def is_calibration_control(job_id: str) -> bool:
    low = job_id.lower()
    return any(tok in low for tok in ("gold1", "gold2", "antigold", "anti-gold", "anti_gold"))


def canonical_candidate_name(job_id: str) -> str:
    low = job_id.lower()
    for tag in (
        "r1-node0004",
        "r1-node0010",
        "r2-node0002",
        "r2-node0005",
        "r3-node0006",
        "r4-node0004",
        "r5-node",
        "gold2",
        "gold1",
        "antigold",
    ):
        if tag in low:
            return tag.replace("-node", ":node-") if tag.startswith("r") and "node" in tag else tag
    return job_id


def classify_verdict(
    *,
    per_seed: dict[int, dict[str, Any]],
    pooled: dict[str, Any],
    total_errors: int,
    total_hook_errors: int,
    expected_tasks_per_seed: int = 8,
) -> tuple[str, str]:
    """Apply explicit, auditable MVP promotion gate on a single hardware host."""
    if total_hook_errors > 0:
        return "REJECT", f"hook_errors={total_hook_errors} (must be 0)"
    if total_errors > 0:
        return "REJECT", f"runtime/timeout errors={total_errors} (must be 0)"

    n_paired = int(pooled.get("n") or 0)
    mean_g = pooled.get("mean")
    iqm_g = pooled.get("iqm")
    l1o_min = pooled.get("l1o_min")

    if n_paired == 0 or mean_g is None or iqm_g is None:
        return "INCOMPLETE", "no paired 1h results yet"

    completed_seeds = [
        seed for seed, info in per_seed.items()
        if int((info.get("stats") or {}).get("n") or 0) >= max(6, expected_tasks_per_seed - 2)
    ]
    if not completed_seeds:
        return "INCOMPLETE", f"in-progress ({n_paired} pairs completed so far, 0 errors)"

    if iqm_g < 0.0 or (mean_g <= 0.0 and iqm_g <= 0.0):
        return "REJECT", f"negative or flat quality (mean={mean_g:+.2f}%, iqm={iqm_g:+.2f}%)"
    all_seed_iqm_nonneg = all(
        ((per_seed[s].get("stats") or {}).get("iqm") or 0.0) >= 0.0
        for s in completed_seeds
    )

    if (
        len(completed_seeds) >= 2
        and n_paired >= 14
        and mean_g > 0.0
        and iqm_g > 0.0
        and (l1o_min is not None and l1o_min >= -0.25)
        and all_seed_iqm_nonneg
    ):
        return (
            "PROMOTE_CANDIDATE",
            f"0 errors across {len(completed_seeds)} seeds ({n_paired} pairs), "
            f"mean={mean_g:+.2f}%, iqm={iqm_g:+.2f}%, l1o_min={l1o_min:+.2f}%",
        )

    if len(completed_seeds) == 1 and mean_g > 0.0 and iqm_g > 0.0:
        return (
            "PROMISING_NEEDS_SEEDS",
            f"single-seed positive (n={n_paired}, mean={mean_g:+.2f}%, iqm={iqm_g:+.2f}%), needs >=2 seeds",
        )

    return (
        "INCONCLUSIVE",
        f"0 errors but insufficient/mixed signal (seeds={len(completed_seeds)}, n={n_paired}, "
        f"mean={mean_g:+.2f}%, iqm={iqm_g:+.2f}%, l1o_min={l1o_min})",
    )


def load_host_results(spec: HostSpec, budget_s: int = 3600) -> dict[str, Any]:
    """Load and evaluate all jobs for a single host without mixing across hosts."""
    cr = spec.local_dir / "candidate_results"
    if not cr.is_dir():
        return {"host_id": spec.host_id, "hw_label": spec.hw_label, "present": False}

    stock_rows: dict[tuple[str, int], dict[str, Any]] = {}
    cand_jobs: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}

    for cdir in sorted(cr.iterdir()):
        if not cdir.is_dir():
            continue
        is_stock = any(cdir.name.startswith(pref) for pref in spec.stock_prefixes)
        for fp in sorted(cdir.glob("*_c8.json")):
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if int(d.get("budget_s") or 0) != budget_s:
                continue
            key = (str(d["dataset"]), int(d["seed"]))
            if is_stock:
                stock_rows[key] = d
            else:
                cand_jobs.setdefault(cdir.name, {})[key] = d

    # Compute 1h A/A seed noise floor on this host's stock runs
    stock_seeds = sorted({seed for _, seed in stock_rows})
    aa_noise: list[dict[str, Any]] = []
    if len(stock_seeds) >= 2:
        base_seed = stock_seeds[0]
        for other_seed in stock_seeds[1:]:
            gs = []
            for ds in DEV_V2_ORDER:
                r0 = stock_rows.get((ds, base_seed))
                r1 = stock_rows.get((ds, other_seed))
                if r0 and r1 and r0.get("metric") is not None and r1.get("metric") is not None:
                    gs.append(rel_gain(float(r0["metric"]), float(r1["metric"]), bool(r0["higher_is_better"])))
            if gs:
                rms = math.sqrt(sum(g * g for g in gs) / len(gs))
                aa_noise.append(
                    {
                        "pair": f"s{other_seed}_vs_s{base_seed}",
                        "n": len(gs),
                        "rms_pct": round(rms, 3),
                        "max_abs_pct": round(max(abs(g) for g in gs), 3),
                    }
                )

    candidates: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []

    for jid, rows in sorted(cand_jobs.items()):
        seeds_present = sorted({seed for _, seed in rows})
        per_seed: dict[int, dict[str, Any]] = {}
        all_gains: list[float] = []
        total_errs = 0
        total_herrs = 0
        total_hv = 0
        total_ht = 0
        wins = ties = losses = 0
        rescued_stock_hangs = 0

        for seed in seeds_present:
            gs: list[float] = []
            errs = herrs = hv_s = ht_s = 0
            for ds in DEV_V2_ORDER:
                c = rows.get((ds, seed))
                if not c:
                    continue
                if c.get("error") or c.get("metric") is None:
                    errs += 1
                    continue
                herrs += sum_hook_errors(c.get("hook_telemetry"))
                ch = c.get("hpo") or {}
                hv = int(ch.get("hpo_valid_evals") or 0)
                hi = int(ch.get("hpo_invalid_evals") or 0)
                hv_s += hv
                ht_s += hv + hi
                s = stock_rows.get((ds, seed))
                if s and (s.get("error") or s.get("metric") is None):
                    rescued_stock_hangs += 1
                    continue
                if s and s.get("metric") is not None:
                    g = rel_gain(float(s["metric"]), float(c["metric"]), bool(s["higher_is_better"]))
                    gs.append(g)
                    all_gains.append(g)
                    if g > 0.05:
                        wins += 1
                    elif g < -0.05:
                        losses += 1
                    else:
                        ties += 1
            total_errs += errs
            total_herrs += herrs
            total_hv += hv_s
            total_ht += ht_s
            per_seed[seed] = {
                "stats": compute_stats(gs),
                "errors": errs,
                "hook_errors": herrs,
                "hpo_valid": hv_s,
                "hpo_total": ht_s,
            }

        pooled = compute_stats(all_gains)
        verdict, reason = classify_verdict(
            per_seed=per_seed,
            pooled=pooled,
            total_errors=total_errs,
            total_hook_errors=total_herrs,
        )
        entry = {
            "job_id": jid,
            "candidate": canonical_candidate_name(jid),
            "is_control": is_calibration_control(jid),
            "seeds": seeds_present,
            "per_seed": {str(k): v for k, v in per_seed.items()},
            "pooled": pooled,
            "total_errors": total_errs,
            "total_hook_errors": total_herrs,
            "rescued_stock_hangs": rescued_stock_hangs,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "hpo_valid": total_hv,
            "hpo_total": total_ht,
            "verdict": verdict,
            "reason": reason,
        }
        if entry["is_control"]:
            controls.append(entry)
        else:
            candidates.append(entry)

    stock_errors = sum(1 for r in stock_rows.values() if r.get("error") or r.get("metric") is None)
    return {
        "host_id": spec.host_id,
        "hw_label": spec.hw_label,
        "present": True,
        "budget_s": budget_s,
        "stock_seeds": stock_seeds,
        "stock_runs": len(stock_rows),
        "stock_errors": stock_errors,
        "aa_noise": aa_noise,
        "candidates": candidates,
        "controls": controls,
    }


def _fmt_pct(v: float | None) -> str:
    return f"{v:+.2f}%" if v is not None else "—"


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# EvolveAgent MVP Multi-Server Verdict (Strictly Same-Hardware DEV-v2, 3600s)",
        "",
        "Each server is evaluated strictly against its own untouched `FEDOT_stock_v1_clean` baseline on identical seeds/CPUs. Cross-host pooling is prohibited.",
        "",
    ]
    for host in report["hosts"]:
        if not host.get("present"):
            continue
        lines.append(f"## {host['hw_label']} (`{host['host_id']}`)")
        if host.get("stock_errors"):
            lines.append(f"- **Stock baseline errors/timeouts:** `{host['stock_errors']}/{host['stock_runs']}`")
        if host["aa_noise"]:
            aa_str = "; ".join(
                f"{a['pair']} (n={a['n']}/8): RMS={a['rms_pct']:.3f}%, max|Δ|={a['max_abs_pct']:.3f}%"
                for a in host["aa_noise"]
            )
            lines.append(f"- **1h A/A Seed Noise Floor:** {aa_str}")
        else:
            lines.append(f"- **Stock seeds available:** {host['stock_seeds']} (single-seed host)")
        lines.append("")
        if host["candidates"]:
            lines.append("### Autonomous EvolveAgent Candidates")
            lines.append("| Candidate | Job ID | Seeds | Pairs | Err | Hook | W/T/L | Mean Δ | Med Δ | IQM Δ | L1O min | Verdict |")
            lines.append("|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|")
            for c in host["candidates"]:
                p = c["pooled"]
                seeds_s = ",".join(str(s) for s in c["seeds"])
                wtl = f"{c['wins']}/{c['ties']}/{c['losses']}"
                lines.append(
                    f"| `{c['candidate']}` | `{c['job_id']}` | {seeds_s} | {p['n']} | "
                    f"{c['total_errors']} | {c['total_hook_errors']} | {wtl} | "
                    f"{_fmt_pct(p['mean'])} | {_fmt_pct(p['median'])} | {_fmt_pct(p['iqm'])} | "
                    f"{_fmt_pct(p['l1o_min'])} | **{c['verdict']}** |"
                )
            lines.append("")
        if host["controls"]:
            lines.append("### Protocol Calibration Controls (NOT credited to EvolveAgent)")
            lines.append("| Control | Job ID | Seeds | Pairs | Err | Mean Δ | IQM Δ | L1O min | Verdict |")
            lines.append("|---|---|---|---:|---:|---:|---:|---:|---|")
            for c in host["controls"]:
                p = c["pooled"]
                seeds_s = ",".join(str(s) for s in c["seeds"])
                lines.append(
                    f"| `{c['candidate']}` | `{c['job_id']}` | {seeds_s} | {p['n']} | "
                    f"{c['total_errors']} | {_fmt_pct(p['mean'])} | {_fmt_pct(p['iqm'])} | "
                    f"{_fmt_pct(p['l1o_min'])} | {c['verdict']} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=3600)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args()

    hosts_data = [load_host_results(spec, budget_s=args.budget) for spec in DEFAULT_HOSTS]
    report = {"budget_s": args.budget, "hosts": hosts_data}
    md = render_markdown(report)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
