#!/usr/bin/env python3
"""Unified experiment board generator for EvolveAgent rounds + cluster results.

Reads all local `runs/goal-*/evolve_campaign/archive.json` campaigns, merges
live or cached 8-CPU cluster results (`180s / 300s / 900s` + TabArena-Lite),
and writes:
  - `EXPERIMENTS.md` (repo root, clean human-readable leaderboard & history)
  - `runs/cluster-night-reports/experiments_board.json` (structured snapshot)

Also supports `--issue-markdown <prefix>:<node_id>` to render a crisp GitHub
Issue/PR draft for a single verified winning candidate (never spams Issues).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fedotllm.evolve_agent.dev_suite import relative_gain_pct  # noqa: E402
from fedotllm.evolve_agent.evaluator import compute_robust_stats  # noqa: E402

REAL_HOME = "/Users/kirillanpilov"
TSH_BIN = "/usr/local/bin/tsh"
CLUSTER_HOST = "anpilov.kirill2@research-cluster-anpilov-2ekirill2"
REMOTE_RUN = "/home/anpilov.kirill2/evolvebench/runs/20261221-cluster-night"
REMOTE_PYTHON = "/home/anpilov.kirill2/evolvebench/runtime/venv/bin/python"

DEFAULT_BOARD_MD = REPO_ROOT / "EXPERIMENTS.md"
DEFAULT_BOARD_JSON = REPO_ROOT / "runs/cluster-night-reports/experiments_board.json"
STOCK_ELO_JSON = REPO_ROOT / "runs/cluster-night-reports/stock51_unimputed_elo/stock51_elo_summary.json"


def _round_meta(run_dir: Path) -> tuple[str, str]:
    name = run_dir.name
    if name == "goal-20261221":
        return "R1", "goal"
    m = re.search(r"round(\d+)", name)
    if m:
        num = m.group(1)
        return f"R{num}", f"r{num}"
    short = name.replace("goal-", "")
    return short, short


def _pull_cluster_snapshot() -> dict[str, Any]:
    """Pull compact cluster queue & paired candidate metrics over Teleport SSH."""
    script = r"""
import json, statistics
from pathlib import Path

root = Path("/home/anpilov.kirill2/evolvebench/runs/20261221-cluster-night")
status_path = root / "status.json"
status = json.loads(status_path.read_text()) if status_path.is_file() else {}

queue = {}
qroot = root / "candidate_queue"
for bucket, d in [
    ("pending", qroot),
    ("running", qroot / "running"),
    ("done", qroot / "done"),
    ("skipped", qroot / "skipped"),
    ("failed", qroot / "failed"),
]:
    if not d.is_dir():
        continue
    for fp in sorted(d.glob("*.json")):
        try:
            spec = json.loads(fp.read_text())
            jid = str(spec.get("job_id") or fp.stem)
        except Exception:
            jid = fp.stem
        queue[jid] = {"bucket": bucket, "file": fp.name}

stock = {}
for fp in (root / "dev_calibration").glob("*_c8.json"):
    try:
        d = json.loads(fp.read_text())
    except Exception:
        continue
    if d.get("metric") is not None and not d.get("error"):
        stock[(str(d["dataset"]), int(d["budget_s"]), int(d["seed"]))] = d

def rel_gain(s, c, hib):
    denom = max(abs(s), 1e-12)
    return 100.0 * ((c - s) / denom if hib else (s - c) / denom)

def robust_stats(gains):
    if not gains:
        return {"mean": None, "med": None, "iqm": None, "l1o": None}
    s = sorted(float(x) for x in gains)
    n = len(s)
    mean_v = sum(s) / n
    med_v = float(statistics.median(s))
    if n >= 4:
        k = n // 4
        trim = s[k : n - k]
        iqm_v = sum(trim) / len(trim) if trim else mean_v
    else:
        iqm_v = med_v
    if n >= 2:
        l1o_v = min((sum(s) - x) / (n - 1) for x in s)
    else:
        l1o_v = mean_v
    return {
        "mean": round(mean_v, 4),
        "med": round(med_v, 4),
        "iqm": round(iqm_v, 4),
        "l1o": round(l1o_v, 4),
    }

candidates = {}
croot = root / "candidate_results"
if croot.is_dir():
    for cdir in sorted(croot.iterdir()):
        if not cdir.is_dir():
            continue
        by_b = {}
        for fp in sorted(cdir.glob("*_c8.json")):
            try:
                d = json.loads(fp.read_text())
            except Exception:
                continue
            by_b.setdefault(int(d["budget_s"]), []).append(d)
        budgets = {}
        for b, rows in sorted(by_b.items()):
            ok = [r for r in rows if r.get("metric") is not None and not r.get("error")]
            errs = [r for r in rows if r.get("error")]
            gains = []
            w = t = l = 0
            cand_hv = cand_ht = stock_hv = stock_ht = 0
            evo_c = evo_s = 0
            for r in ok:
                k = (str(r["dataset"]), b, int(r["seed"]))
                s = stock.get(k)
                if s is None:
                    continue
                g = rel_gain(float(s["metric"]), float(r["metric"]), bool(r["higher_is_better"]))
                gains.append(g)
                if g > 0.05:
                    w += 1
                elif g < -0.05:
                    l += 1
                else:
                    t += 1
                ch = r.get("hpo") or {}
                sh = s.get("hpo") or {}
                cand_hv += int(ch.get("hpo_valid_evals") or 0)
                cand_ht += int(ch.get("hpo_evals") or 0)
                stock_hv += int(sh.get("hpo_valid_evals") or 0)
                stock_ht += int(sh.get("hpo_evals") or 0)
                if (r.get("evolution") or {}).get("evolution_actually_ran"):
                    evo_c += 1
                if (s.get("evolution") or {}).get("evolution_actually_ran"):
                    evo_s += 1
            st = robust_stats(gains)
            budgets[str(b)] = {
                "ok": len(ok),
                "total": len(rows),
                "errors": len(errs),
                "n_paired": len(gains),
                "wins": w,
                "ties": t,
                "losses": l,
                "mean_pct": st["mean"],
                "med_pct": st["med"],
                "iqm_pct": st["iqm"],
                "l1o_pct": st["l1o"],
                "cand_hpo_valid": cand_hv,
                "cand_hpo_total": cand_ht,
                "stock_hpo_valid": stock_hv,
                "stock_hpo_total": stock_ht,
                "cand_evo_ran": evo_c,
                "stock_evo_ran": evo_s,
            }
        ep = cdir / "early_pruned.json"
        candidates[cdir.name] = {
            "budgets": budgets,
            "early_pruned": ep.is_file(),
            "has_tabarena_summary": (cdir / "summary.json").is_file() and (cdir / "tabarena_results").is_dir(),
        }

print(json.dumps({
    "fetched_online": True,
    "status": {
        "pid": status.get("pid"),
        "current_phase": status.get("current_phase"),
        "elapsed_hours": status.get("elapsed_hours"),
        "remaining_hours": status.get("remaining_hours"),
        "updated_utc": status.get("updated_utc"),
    },
    "queue": queue,
    "candidates": candidates,
}))
"""
    env = dict(**__import__("os").environ)
    env["HOME"] = REAL_HOME
    for attempt in range(1, 4):
        try:
            proc = subprocess.run(
                [TSH_BIN, "ssh", CLUSTER_HOST, f"{REMOTE_PYTHON} -"],
                input=script,
                env=env,
                capture_output=True,
                text=True,
                timeout=45,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                for line in reversed(proc.stdout.strip().splitlines()):
                    if line.startswith("{"):
                        return json.loads(line)
        except Exception:
            pass
        if attempt < 3:
            __import__("time").sleep(2 * attempt)
    return {"fetched_online": False, "status": {}, "queue": {}, "candidates": {}}


def _fmt_budget(b: dict[str, Any] | None) -> str:
    if not b or not b.get("n_paired"):
        return "—"
    mean_v = b["mean_pct"]
    iqm_v = b["iqm_pct"]
    err = int(b.get("errors") or 0)
    err_s = f", err={err}" if err else ""
    return (
        f"`{mean_v:+.2f}%` / IQM `{iqm_v:+.2f}%` "
        f"({b['wins']}W/{b['ties']}T/{b['losses']}L, {b['ok']}/{b['total']}{err_s})"
    )


def _classify_status(row: dict[str, Any]) -> str:
    if row.get("auditor_verdict") == "BLOCK":
        return "BLOCKED_AUDITOR"
    cl = row.get("cluster") or {}
    q_bucket = cl.get("queue_bucket")
    if cl.get("early_pruned"):
        return "DROP (300s)"
    b900 = (cl.get("budgets") or {}).get("900")
    if b900 and b900.get("n_paired", 0) >= 6:
        iqm = b900.get("iqm_pct")
        l1o = b900.get("l1o_pct")
        if iqm is not None and l1o is not None and iqm > 0.15 and l1o > -0.10:
            return "PROMISING_900s"
        if q_bucket == "done" or b900.get("n_paired", 0) >= 10:
            return "DROP (900s)"
        return "RUNNING_900s"
    if q_bucket == "running":
        return "RUNNING"
    if q_bucket == "pending":
        return "QUEUED"
    if q_bucket == "skipped":
        return "SKIPPED"
    if q_bucket == "failed":
        return "FAILED"
    if q_bucket == "done":
        return "DONE"
    if row.get("stage_reached") in ("stage0_failed", "fast_failed", "full_failed"):
        return "BUG"
    if row.get("stage_reached") == "fast_pruned":
        return "FAST_PRUNED"
    return "LOCAL_ONLY"


def build_board_data(runs_dir: Path, cluster: dict[str, Any]) -> dict[str, Any]:
    stock_elo: dict[str, Any] = {}
    if STOCK_ELO_JSON.is_file():
        stock_elo = json.loads(STOCK_ELO_JSON.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    q_map = cluster.get("queue") or {}
    c_map = cluster.get("candidates") or {}

    for run_dir in sorted(runs_dir.glob("goal-*")):
        arch_path = run_dir / "evolve_campaign" / "archive.json"
        if not arch_path.is_file():
            continue
        rlabel, prefix = _round_meta(run_dir)
        arch = json.loads(arch_path.read_text(encoding="utf-8"))
        for n in arch.get("nodes", []):
            nid = str(n["node_id"])
            dev_jid = f"{prefix}-{nid}-dev"
            ta_jid = f"{prefix}-{nid}-ta8"
            fe = n.get("fast_eval") or {}
            fast_gain = fe.get("mean_relative_gain_pct")
            fast_hpo_c = fe.get("candidate_hpo_valid_evals")
            fast_hpo_t = fe.get("candidate_hpo_total_evals")
            fast_hpo_s = fe.get("stock_hpo_valid_evals")
            cand_cl = c_map.get(dev_jid) or {}
            ta_cl = c_map.get(ta_jid) or {}
            q_info = q_map.get(dev_jid) or {}
            ta_q = q_map.get(ta_jid) or {}
            diff_path = run_dir / "evolve_campaign" / "nodes" / nid / "patch.diff"
            row: dict[str, Any] = {
                "id": f"{prefix}:{nid}",
                "round": rlabel,
                "prefix": prefix,
                "run_dir": str(run_dir),
                "node_id": nid,
                "operator": n.get("operator") or "draft",
                "niche": n.get("niche") or "other",
                "title": str(n.get("title") or "").replace("|", "/"),
                "hypothesis": str(n.get("hypothesis") or ""),
                "papers_used": n.get("papers_used") or [],
                "auditor_verdict": n.get("auditor_verdict") or "—",
                "stage_reached": n.get("stage_reached") or "—",
                "fast_gain_pct": fast_gain,
                "fast_iqm_pct": fe.get("iqm_relative_gain_pct"),
                "fast_hpo_valid": fast_hpo_c,
                "fast_hpo_total": fast_hpo_t,
                "fast_stock_hpo_valid": fast_hpo_s,
                "diff_path": str(diff_path) if diff_path.is_file() else None,
                "cluster": {
                    "dev_job_id": dev_jid,
                    "queue_bucket": q_info.get("bucket"),
                    "queue_file": q_info.get("file"),
                    "ta_job_id": ta_jid,
                    "ta_queue_bucket": ta_q.get("bucket"),
                    "ta_has_results": bool(ta_cl.get("has_tabarena_summary")),
                    "early_pruned": bool(cand_cl.get("early_pruned")),
                    "budgets": cand_cl.get("budgets") or {},
                },
            }
            row["board_status"] = _classify_status(row)
            rows.append(row)

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stock_baseline": {
            "method": (stock_elo.get("row") or {}).get("method", "FEDOT_stock_complete51_cpu8_3600s"),
            "pos": (stock_elo.get("row") or {}).get("pos"),
            "total": stock_elo.get("leaderboard_total_methods"),
            "elo": (stock_elo.get("row") or {}).get("elo"),
            "improvability": (stock_elo.get("row") or {}).get("improvability"),
            "winrate": (stock_elo.get("row") or {}).get("winrate"),
            "imputed": (stock_elo.get("row") or {}).get("imputed"),
        },
        "cluster_fetched_online": bool(cluster.get("fetched_online")),
        "cluster_status": cluster.get("status") or {},
        "rows": rows,
    }


def render_board_markdown(board: dict[str, Any]) -> str:
    sb = board.get("stock_baseline") or {}
    cs = board.get("cluster_status") or {}
    lines = [
        "# EvolveAgent Experiment Board",
        "",
        f"- **Updated:** `{board.get('generated_at')}` | **Cluster Live Sync:** `{'online' if board.get('cluster_fetched_online') else 'offline/cache'}`",
    ]
    if sb.get("elo") is not None:
        lines.append(
            f"- **Official Stock TabArena-Lite Baseline (51/51, `imputed={sb.get('imputed')}`):** "
            f"`#{int(sb['pos'])}/{sb.get('total')}`, **Elo `{sb['elo']}`**, "
            f"Improvability `{float(sb['improvability'])*100:.2f}%`, Winrate `{float(sb['winrate'])*100:.2f}%`"
        )
    if cs.get("current_phase"):
        lines.append(
            f"- **Cluster Runner:** PID `{cs.get('pid')}` | Phase `{cs.get('current_phase')}` | "
            f"Elapsed `{cs.get('elapsed_hours')}h` | Remaining `{cs.get('remaining_hours')}h`"
        )

    rows = board.get("rows") or []
    counts: dict[str, int] = {}
    for r in rows:
        st = r["board_status"]
        counts[st] = counts.get(st, 0) + 1
    lines.append(
        "- **Candidates:** `" + str(len(rows)) + "` total | "
        + ", ".join(f"{k}: `{v}`" for k, v in sorted(counts.items()))
    )
    lines.extend([
        "",
        "> GitHub Issues are reserved only for verified winners (`PROMISING_900s` or TabArena Elo gains). "
        "Generate a clean draft via `.venv/bin/python tools/sync_experiment_board.py --issue-markdown <round>:<node_id>`.",
        "",
        "| Round | Node | Op / Niche | Hypothesis | Auditor | Fast DEV | Cluster 180s | Cluster 300s | Cluster 900s | HPO Valid (900s or 180s) | TabArena | Status | Diff |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for r in rows:
        fg = r.get("fast_gain_pct")
        fh_c = r.get("fast_hpo_valid")
        fh_t = r.get("fast_hpo_total")
        fast_s = f"`{fg:+.2f}%`" if fg is not None else "—"
        if fh_c is not None and fh_t is not None:
            fast_s += f" (hpo `{fh_c}/{fh_t}`)"
        budgets = (r.get("cluster") or {}).get("budgets") or {}
        b180 = _fmt_budget(budgets.get("180"))
        b300 = _fmt_budget(budgets.get("300"))
        b900 = _fmt_budget(budgets.get("900"))
        hpo_src = budgets.get("900") or budgets.get("300") or budgets.get("180")
        if hpo_src and hpo_src.get("cand_hpo_total"):
            tag = "900s" if "900" in budgets else ("300s" if "300" in budgets else "180s")
            hpo_s = f"{tag}: `{hpo_src['cand_hpo_valid']}/{hpo_src['cand_hpo_total']}` (vs `{hpo_src['stock_hpo_valid']}/{hpo_src['stock_hpo_total']}`)"
        else:
            hpo_s = "—"
        ta_b = (r.get("cluster") or {}).get("ta_queue_bucket") or "—"
        if (r.get("cluster") or {}).get("ta_has_results"):
            ta_b = "DONE"
        diff_s = f"[diff](file://{r['diff_path']})" if r.get("diff_path") else "—"
        title = r["title"][:68] + ("…" if len(r["title"]) > 68 else "")
        lines.append(
            f"| {r['round']} | `{r['node_id']}` | `{r['operator']}` / `{r['niche']}` | {title} | "
            f"`{r['auditor_verdict']}` | {fast_s} | {b180} | {b300} | {b900} | {hpo_s} | `{ta_b}` | **{r['board_status']}** | {diff_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_issue_markdown(board: dict[str, Any], target_id: str) -> str:
    for r in board.get("rows") or []:
        if r["id"] == target_id:
            papers = "\n".join(f"- {p}" for p in (r.get("papers_used") or [])) or "- (none listed)"
            budgets = (r.get("cluster") or {}).get("budgets") or {}
            lines = [
                f"# [EvolveAgent {r['round']}] {r['title']} (`{r['node_id']}`)",
                "",
                f"- **Niche:** `{r['niche']}` | **Operator:** `{r['operator']}` | **L0 Auditor:** `{r['auditor_verdict']}`",
                f"- **Status:** `{r['board_status']}`",
                f"- **Patch diff:** `{r.get('diff_path') or 'missing'}`",
                "",
                "## Hypothesis",
                r.get("hypothesis") or "(none)",
                "",
                "## References",
                papers,
                "",
                "## 8-CPU Cluster Evaluation (Full Rows, Paired vs Stock)",
                "| Budget | Paired | Mean Gain | Median | IQM | L1O Min Mean | W/T/L | HPO Valid (cand vs stock) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
            ]
            for bkey in ("180", "300", "900"):
                b = budgets.get(bkey)
                if b and b.get("n_paired"):
                    lines.append(
                        f"| `{bkey}s` | {b['n_paired']} | `{b['mean_pct']:+.2f}%` | `{b['med_pct']:+.2f}%` | "
                        f"`{b['iqm_pct']:+.2f}%` | `{b['l1o_pct']:+.2f}%` | {b['wins']}W/{b['ties']}T/{b['losses']}L | "
                        f"`{b['cand_hpo_valid']}/{b['cand_hpo_total']}` vs `{b['stock_hpo_valid']}/{b['stock_hpo_total']}` |"
                    )
            return "\n".join(lines) + "\n"
    raise SystemExit(f"Candidate {target_id!r} not found in board.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    ap.add_argument("--out-md", type=Path, default=DEFAULT_BOARD_MD)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_BOARD_JSON)
    ap.add_argument("--offline", action="store_true", help="Skip live SSH cluster query")
    ap.add_argument("--issue-markdown", help="Render GitHub Issue draft for <prefix>:<node_id>, e.g. r2:node-0013")
    args = ap.parse_args()

    cluster: dict[str, Any]
    if args.offline:
        if args.out_json.is_file():
            prev = json.loads(args.out_json.read_text(encoding="utf-8"))
            cluster = {"fetched_online": False, "status": prev.get("cluster_status") or {}, "queue": {}, "candidates": {}}
            for r in prev.get("rows") or []:
                cl = r.get("cluster") or {}
                if cl.get("dev_job_id"):
                    if cl.get("queue_bucket"):
                        cluster["queue"][cl["dev_job_id"]] = {"bucket": cl["queue_bucket"], "file": cl.get("queue_file")}
                    if cl.get("budgets") or cl.get("early_pruned"):
                        cluster["candidates"][cl["dev_job_id"]] = {
                            "budgets": cl.get("budgets") or {},
                            "early_pruned": bool(cl.get("early_pruned")),
                            "has_tabarena_summary": bool(cl.get("ta_has_results")),
                        }
        else:
            cluster = {"fetched_online": False, "status": {}, "queue": {}, "candidates": {}}
    else:
        cluster = _pull_cluster_snapshot()

    board = build_board_data(args.runs_dir, cluster)
    if args.issue_markdown:
        print(render_issue_markdown(board, args.issue_markdown))
        return

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(board, indent=2, ensure_ascii=False), encoding="utf-8")
    args.out_md.write_text(render_board_markdown(board), encoding="utf-8")
    print(
        f"Wrote {args.out_md} and {args.out_json} "
        f"({len(board['rows'])} candidates, cluster_online={board['cluster_fetched_online']})"
    )


if __name__ == "__main__":
    main()
