#!/usr/bin/env python3
"""Helper for pulling results, reporting same-hardware paired DEV-v2 tables, and enqueueing verified patches on wb-h200.

Strictly isolated to /tmp/fedot_evolve_h200 (never touches WB/lamfi files, envs, or processes).
Never prints credentials or tokens.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
WB_H200_BIN = "/Users/kirillanpilov/projects/WB/bin/wb-h200"
WB_H200_PUT = "/Users/kirillanpilov/projects/WB/bin/wb-h200-put"
REMOTE_ROOT = "/tmp/fedot_evolve_h200"
REMOTE_RUN = f"{REMOTE_ROOT}/run"
DEFAULT_LOCAL_DIR = REPO_ROOT / "runs" / "h200-dev-v2-calibration"

DEV_V2_ORDER = (
    "adult",
    "jasmine",
    "MagicTelescope",
    "steel-plates-fault",
    "fabert",
    "volkert",
    "socmob",
    "Ailerons",
)

BEGIN_MARKER = "__H200_B64_BEGIN__"
END_MARKER = "__H200_B64_END__"


def _run_h200(cmd: str, *, timeout: int = 90) -> str:
    # Never leave trailing newlines inside wb-h200 command strings.
    clean_cmd = cmd.strip()
    proc = subprocess.run(
        [WB_H200_BIN, clean_cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-1200:]
        raise RuntimeError(f"wb-h200 exited {proc.returncode}: {tail}")
    return proc.stdout


def _extract_b64_block(output: str) -> bytes:
    pattern = rf"(?m)^{re.escape(BEGIN_MARKER)}\r?\n(.*?)\r?\n{re.escape(END_MARKER)}\r?$"
    matches = re.findall(pattern, output, flags=re.DOTALL)
    if not matches:
        raise RuntimeError(f"Missing base64 markers in wb-h200 output (tail={output[-600:]!r})")
    payload = re.sub(r"\s+", "", matches[-1])
    return base64.b64decode(payload)


def cmd_pull(args: argparse.Namespace) -> int:
    local_dir: Path = args.local_dir.resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    py_code = (
        "import base64, io, pathlib, tarfile; "
        f"run=pathlib.Path('{REMOTE_RUN}'); "
        "buf=io.BytesIO(); "
        "tf=tarfile.open(fileobj=buf, mode='w:gz'); "
        "[tf.add(p, arcname=p.relative_to(run).as_posix()) "
        "for p in sorted((run/'candidate_results').rglob('*')) "
        "if p.is_file() and p.suffix in ('.json','.md')] "
        "if (run/'candidate_results').is_dir() else None; "
        "[tf.add(run/f, arcname=f) for f in ('status.json','runner.log') if (run/f).is_file()]; "
        "tf.close(); "
        f"print('__H200_'+'B64_BEGIN__'); "
        "print(base64.b64encode(buf.getvalue()).decode()); "
        f"print('__H200_'+'B64_END__')"
    )
    # Also report live PID and queue listing in the same single round-trip
    remote_cmd = (
        f"echo LIVE_PID=$(ps -p $(cat {REMOTE_RUN}/runner.pid 2>/dev/null || echo 0) -o pid= 2>/dev/null | tr -d ' '); "
        f"echo DONE_JOBS=$(ls -1 {REMOTE_RUN}/candidate_queue/done 2>/dev/null | tr '\\n' ','); "
        f"echo RUNNING_JOBS=$(ls -1 {REMOTE_RUN}/candidate_queue/running 2>/dev/null | tr '\\n' ','); "
        f"echo PENDING_JOBS=$(ls -1 {REMOTE_RUN}/candidate_queue/*.json 2>/dev/null | xargs -r -n1 basename | tr '\\n' ','); "
        f"echo BACKUP_FILES=$(find /home/jovyan/fedot_evolve_results -type f 2>/dev/null | wc -l | tr -d ' '); "
        f"{REMOTE_ROOT}/env/bin/python -c \"{py_code}\""
    )
    out = _run_h200(remote_cmd, timeout=120)
    raw_tar = _extract_b64_block(out)
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:gz") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(local_dir, filter="data")
        else:
            tf.extractall(local_dir)

    for line in out.splitlines():
        if line.startswith(("LIVE_PID=", "DONE_JOBS=", "RUNNING_JOBS=", "PENDING_JOBS=", "BACKUP_FILES=")):
            print(line.strip())
    n_json = sum(1 for _ in (local_dir / "candidate_results").rglob("*.json")) if (local_dir / "candidate_results").is_dir() else 0
    print(f"PULLED_OK local_dir={local_dir} tar_bytes={len(raw_tar)} result_jsons={n_json}")
    log_path = local_dir / "runner.log"
    if log_path.is_file():
        tail_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
        print("--- runner.log tail ---")
        for ln in tail_lines:
            print(ln)
    return 0


def _rel_gain(stock_val: float, cand_val: float, higher_is_better: bool) -> float:
    denom = max(abs(stock_val), 1e-12)
    return 100.0 * (cand_val - stock_val) / denom if higher_is_better else 100.0 * (stock_val - cand_val) / denom


def _stats(gains: list[float]) -> dict[str, Any]:
    if not gains:
        return {"n": 0, "mean": None, "median": None, "iqm": None, "l1o_min": None}
    sg = sorted(gains)
    n = len(sg)
    k = n // 4
    iqm = sum(sg[k : n - k]) / len(sg[k : n - k]) if n >= 4 else statistics.median(sg)
    l1o_min = min((sum(sg) - x) / (n - 1) for x in sg) if n >= 2 else None
    return {
        "n": n,
        "mean": round(sum(sg) / n, 4),
        "median": round(float(statistics.median(sg)), 4),
        "iqm": round(float(iqm), 4),
        "l1o_min": round(float(l1o_min), 4) if l1o_min is not None else None,
    }


def _ranks(vals: list[float]) -> list[float]:
    indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for t in range(i, j + 1):
            ranks[indexed[t][0]] = avg_r
        i = j + 1
    return ranks


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(x) != len(y):
        return None
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return round(num / (dx * dy), 4)


def _load_job_rows(local_dir: Path) -> dict[str, dict[tuple[str, int, int], dict[str, Any]]]:
    out: dict[str, dict[tuple[str, int, int], dict[str, Any]]] = {}
    cand_root = local_dir / "candidate_results"
    if not cand_root.is_dir():
        return out
    for cdir in sorted(cand_root.iterdir()):
        if not cdir.is_dir():
            continue
        rows: dict[tuple[str, int, int], dict[str, Any]] = {}
        for fp in sorted(cdir.glob("*_c8.json")):
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            rows[(str(d.get("dataset")), int(d.get("budget_s") or 0), int(d.get("seed") or 42))] = d
        if rows:
            out[cdir.name] = rows
    return out


def _sum_hook_errors(ht: Any) -> int:
    if not isinstance(ht, dict):
        return 0
    total = 0
    for k, v in ht.items():
        if k == "hook_error_count" and isinstance(v, (int, float)) and not isinstance(v, bool):
            total += int(v)
        elif isinstance(v, dict):
            total += _sum_hook_errors(v)
    return total


def build_paired_report(local_dir: Path) -> tuple[dict[str, Any], str]:
    jobs = _load_job_rows(local_dir)
    stock_by_bs: dict[tuple[int, int, str], dict[str, Any]] = {}
    for job_id in ("h200-stock-v1-clean-s42-900s", "h200-stock-v1-clean-s42-1h", "h200-stock-v1-clean-s43-1h"):
        for (ds, b, s), row in jobs.get(job_id, {}).items():
            stock_by_bs[(b, s, ds)] = row

    summary: dict[str, Any] = {"hardware": "wb-h200 (Intel Xeon Gold 6530, 32 CPU)", "jobs": {}, "aa_noise_3600": None, "budget_agreement_900_vs_3600": {}}
    lines = [
        "# wb-h200 Same-Hardware Paired DEV-v2 Report (Intel Xeon Gold 6530)",
        "",
        "All comparisons below are strictly **Intel Xeon vs Intel Xeon** (zero mixing with AMD EPYC `research-cluster`).",
        "",
    ]

    # 1. A/A 1h seed noise (s43 vs s42)
    aa_gains = []
    aa_rows = []
    for ds in DEV_V2_ORDER:
        r42 = stock_by_bs.get((3600, 42, ds))
        r43 = stock_by_bs.get((3600, 43, ds))
        if r42 and r43 and r42.get("metric") is not None and r43.get("metric") is not None:
            g = _rel_gain(float(r42["metric"]), float(r43["metric"]), bool(r42["higher_is_better"]))
            aa_gains.append(g)
            aa_rows.append((ds, r42["metric"], r43["metric"], g))
    if aa_gains:
        rms_aa = math.sqrt(sum(g * g for g in aa_gains) / len(aa_gains))
        summary["aa_noise_3600"] = {
            "n_paired": len(aa_gains),
            "rms_pct": round(rms_aa, 4),
            "max_abs_pct": round(max(abs(g) for g in aa_gains), 4),
            "stats": _stats(aa_gains),
        }
        lines.append(
            f"## 1h A/A Seed Noise (`stock s43` vs `stock s42`, n={len(aa_gains)}/8): "
            f"**RMS = {rms_aa:.3f}%**, mean = {sum(aa_gains)/len(aa_gains):+.3f}%, max|Δ| = {max(abs(g) for g in aa_gains):.3f}%"
        )
        lines.append("")

    # 2. Candidate paired comparisons vs same-hardware stock s42
    lines.append("## Paired Results vs `h200-stock-v1-clean` (seed 42)")
    lines.append("| Job ID | Budget | N/8 | Err | Mean Δ | Median Δ | IQM Δ | L1O min | HPO valid/tot | Hook Err |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for job_id in sorted(jobs):
        if job_id.startswith("h200-stock-v1-clean-"):
            continue
        rows = jobs[job_id]
        by_b: dict[int, dict[str, Any]] = {}
        gain_maps: dict[int, dict[str, float]] = {}
        for b in (900, 3600):
            gains = []
            gmap: dict[str, float] = {}
            errs = 0
            hv_tot = ht_tot = herr_tot = 0
            for ds in DEV_V2_ORDER:
                c = rows.get((ds, b, 42))
                if not c:
                    continue
                if c.get("error") or c.get("metric") is None:
                    errs += 1
                    continue
                herr_tot += _sum_hook_errors(c.get("hook_telemetry"))
                ch = c.get("hpo") or {}
                hv = int(ch.get("hpo_valid_evals") or 0)
                hi = int(ch.get("hpo_invalid_evals") or 0)
                hv_tot += hv
                ht_tot += hv + hi
                s = stock_by_bs.get((b, 42, ds))
                if s and s.get("metric") is not None:
                    g = _rel_gain(float(s["metric"]), float(c["metric"]), bool(s["higher_is_better"]))
                    gains.append(g)
                    gmap[ds] = g
            if gains or errs:
                st = _stats(gains)
                by_b[b] = {"stats": st, "errors": errs, "hpo_valid": hv_tot, "hpo_total": ht_tot, "hook_errors": herr_tot, "per_task": gmap}
                gain_maps[b] = gmap
                def _fmt(v): return f"{v:+.2f}%" if v is not None else "—"
                lines.append(
                    f"| `{job_id}` | {b}s | {st['n']} | {errs} | {_fmt(st['mean'])} | {_fmt(st['median'])} | {_fmt(st['iqm'])} | {_fmt(st['l1o_min'])} | {hv_tot}/{ht_tot} | {herr_tot} |"
                )
        if by_b:
            summary["jobs"][job_id] = by_b
        if 900 in gain_maps and 3600 in gain_maps:
            shared = [ds for ds in DEV_V2_ORDER if ds in gain_maps[900] and ds in gain_maps[3600]]
            if shared:
                x900 = [gain_maps[900][ds] for ds in shared]
                y3600 = [gain_maps[3600][ds] for ds in shared]
                flips = sum(1 for a, b in zip(x900, y3600) if (a > 0.25 and b < -0.25) or (a < -0.25 and b > 0.25))
                summary["budget_agreement_900_vs_3600"][job_id] = {
                    "n_shared": len(shared),
                    "spearman_rho": _spearman(x900, y3600),
                    "sign_flips_gt_0_25pct": flips,
                }

    if summary["budget_agreement_900_vs_3600"]:
        lines.extend(["", "## 900s vs 3600s Agreement (Rank Correlation & Sign Flips >0.25%)"])
        lines.append("| Job ID | Shared N | Spearman ρ | Sign Flips |")
        lines.append("|---|---:|---:|---:|")
        for jid, info in summary["budget_agreement_900_vs_3600"].items():
            lines.append(f"| `{jid}` | {info['n_shared']} | {info['spearman_rho']} | {info['sign_flips_gt_0_25pct']} |")

    return summary, "\n".join(lines) + "\n"


def cmd_report(args: argparse.Namespace) -> int:
    local_dir: Path = args.local_dir.resolve()
    summary, md = build_paired_report(local_dir)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


def cmd_enqueue(args: argparse.Namespace) -> int:
    patch_path: Path = args.patch.resolve(strict=True)
    job_id = re.sub(r"[^a-zA-Z0-9-]+", "-", args.job_id.strip().lower()).strip("-")[:48]
    if not job_id:
        raise ValueError("Invalid --job-id")
    if "gold" in job_id:
        raise ValueError("Refusing to enqueue calibration gold label via agent enqueue helper")
    priority = f"{int(args.priority):02d}"
    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    # Detect patch strip level automatically (-p1 for a/fedot/..., -p2 for prefix/fedot/...)
    sample = patch_path.read_text(encoding="utf-8", errors="replace")
    strip_level = 1
    for line in sample.splitlines():
        if line.startswith("--- ") or line.startswith("+++ "):
            p = line[4:].split("\t", 1)[0].strip()
            if p == "/dev/null":
                continue
            parts = p.split("/")
            if "fedot" in parts:
                strip_level = parts.index("fedot")
                break

    remote_patch = f"{REMOTE_ROOT}/run/patches/{job_id}.patch"
    remote_cand = f"{REMOTE_ROOT}/candidates/{job_id}"
    remote_queue_file = f"{REMOTE_RUN}/candidate_queue/{priority}_{job_id}.json"

    put_proc = subprocess.run(
        [WB_H200_PUT, str(patch_path), remote_patch],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if put_proc.returncode != 0:
        raise RuntimeError(f"wb-h200-put failed: {(put_proc.stdout + put_proc.stderr)[-800:]}")

    spec = {
        "job_id": job_id,
        "kind": "dev_multibudget",
        "fedot_source": remote_cand,
        "suite": "openml_v2",
        "budgets": budgets,
        "seeds": seeds,
        "disable_early_prune": True,
        "notes": args.notes or f"Overnight audited EvolveAgent candidate {job_id}",
    }
    spec_b64 = base64.b64encode(json.dumps(spec, indent=2).encode("utf-8")).decode("ascii")
    # Collect relative target files so we can normalize CRLF inside the isolated candidate copy.
    target_files: list[str] = []
    for line in sample.splitlines():
        if line.startswith("+++ "):
            p = line[4:].split("\t", 1)[0].strip()
            if p == "/dev/null":
                continue
            parts = p.split("/")
            if "fedot" in parts:
                rel = "/".join(parts[parts.index("fedot") :])
                if rel not in target_files:
                    target_files.append(rel)
    norm_cmds = " ".join(
        f"[ -f '{rel}' ] && sed -i 's/\\r$//' '{rel}' || true;" for rel in target_files
    )

    remote_cmd = (
        f"set -e; "
        f"rm -rf '{remote_cand}'; "
        f"cp -a '{REMOTE_ROOT}/candidates/FEDOT_stock_v1_clean' '{remote_cand}'; "
        f"cd '{remote_cand}'; "
        f"{norm_cmds} "
        f"if command -v patch >/dev/null 2>&1; then patch -p{strip_level} --batch --forward -l < '{remote_patch}'; "
        f"else git apply -p{strip_level} --ignore-whitespace '{remote_patch}'; fi; "
        f"PYTHONPATH='{remote_cand}:{REMOTE_RUN}/code' {REMOTE_ROOT}/env/bin/python -c \"import fedot; from fedot.api.main import Fedot; print('IMPORT_OK', fedot.__file__)\"; "
        f"echo '{spec_b64}' | base64 -d > '{remote_queue_file}'; "
        f"echo 'ENQUEUED {remote_queue_file}'"
    )
    out = _run_h200(remote_cmd, timeout=90)
    print(out[-1200:])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pull = sub.add_parser("pull", help="Pull lightweight JSON/MD results and runner tail from wb-h200")
    p_pull.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    p_pull.set_defaults(func=cmd_pull)

    p_rep = sub.add_parser("report", help="Compute same-hardware Intel Xeon paired report from pulled results")
    p_rep.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    p_rep.add_argument("--json-out", type=Path, default=None)
    p_rep.add_argument("--md-out", type=Path, default=None)
    p_rep.set_defaults(func=cmd_report)

    p_enq = sub.add_parser("enqueue", help="Upload verified patch.diff, build isolated FEDOT tree, and enqueue on wb-h200")
    p_enq.add_argument("--patch", type=Path, required=True)
    p_enq.add_argument("--job-id", type=str, required=True)
    p_enq.add_argument("--priority", type=int, default=7)
    p_enq.add_argument("--budgets", type=str, default="900,3600")
    p_enq.add_argument("--seeds", type=str, default="42")
    p_enq.add_argument("--notes", type=str, default="")
    p_enq.set_defaults(func=cmd_enqueue)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
