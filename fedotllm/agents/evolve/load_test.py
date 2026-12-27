"""Concurrent HTTP load tester for EvolveAgent inference API (HW4).

Spins up an ephemeral in-process ThreadingHTTPServer on a free localhost port
(or targets --url if provided), runs fixed-request batches across increasing
concurrency levels, and writes JSON summary stats (RPS, p50/p95/p99, error rate).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import statistics
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fedotllm.agents.evolve.inference_api import create_server

WORKLOADS: list[tuple[str, str, dict[str, Any] | None]] = [
    ("GET", "/health", None),
    (
        "POST",
        "/scope",
        {
            "changed_files": ["fedot/core/composer/api_composer.py"],
            "source_snippet": "def build_pipeline(x):\n    return x\n",
        },
    ),
    (
        "POST",
        "/verdict",
        {
            "pairs": [
                {
                    "dataset": "adult",
                    "metric": "roc_auc",
                    "baseline": 0.920,
                    "candidate": 0.926,
                    "baseline_host": "fedot-a",
                    "candidate_host": "fedot-a",
                },
                {
                    "dataset": "fabert",
                    "metric": "log_loss",
                    "baseline": 0.810,
                    "candidate": 0.790,
                    "baseline_host": "fedot-a",
                    "candidate_host": "fedot-a",
                },
                {
                    "dataset": "socmob",
                    "metric": "rmse",
                    "baseline": 15.80,
                    "candidate": 15.60,
                    "baseline_host": "fedot-a",
                    "candidate_host": "fedot-a",
                },
                {
                    "dataset": "jasmine",
                    "metric": "roc_auc",
                    "baseline": 0.880,
                    "candidate": 0.883,
                    "baseline_host": "fedot-a",
                    "candidate_host": "fedot-a",
                },
            ]
        },
    ),
    (
        "POST",
        "/leakage-check",
        {
            "text": "Optimize CatBoost search space on DEV-v2 adult and fabert with OOF scaling."
        },
    ),
]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(
        len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    )
    return sorted_vals[idx]


def _send_once(
    host: str, port: int, method: str, path: str, body: dict[str, Any] | None
) -> tuple[bool, float]:
    t0 = time.perf_counter_ns()
    conn: http.client.HTTPConnection | None = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=5.0)
        if body is None:
            conn.request(method, path)
        else:
            raw = json.dumps(body).encode("utf-8")
            conn.request(
                method,
                path,
                body=raw,
                headers={"Content-Type": "application/json"},
            )
        resp = conn.getresponse()
        resp.read()
        ok = resp.status == 200
    except OSError:
        ok = False
    finally:
        if conn is not None:
            conn.close()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    return ok, elapsed_ms


def run_benchmark(
    host: str,
    port: int,
    concurrency_levels: list[int],
    requests_per_level: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    # Warm up connection & interpreter paths.
    for method, path, body in WORKLOADS:
        _send_once(host, port, method, path, body)

    for conc in concurrency_levels:
        latencies: list[float] = []
        errors = 0
        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [
                pool.submit(_send_once, host, port, *WORKLOADS[i % len(WORKLOADS)])
                for i in range(requests_per_level)
            ]
            for fut in concurrent.futures.as_completed(futs):
                ok, ms = fut.result()
                latencies.append(ms)
                if not ok:
                    errors += 1
        wall_s = max(1e-9, time.perf_counter() - t_start)
        lat_sorted = sorted(latencies)
        results.append(
            {
                "concurrency": conc,
                "requests": requests_per_level,
                "errors": errors,
                "error_rate_pct": round(errors / requests_per_level * 100.0, 2),
                "wall_s": round(wall_s, 4),
                "rps": round(requests_per_level / wall_s, 1),
                "p50_ms": round(_percentile(lat_sorted, 50), 2),
                "p95_ms": round(_percentile(lat_sorted, 95), 2),
                "p99_ms": round(_percentile(lat_sorted, 99), 2),
                "max_ms": round(max(lat_sorted), 2),
                "mean_ms": round(statistics.mean(lat_sorted), 2),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Load test EvolveAgent HTTP API")
    parser.add_argument(
        "--url", default="", help="Existing server URL (empty = ephemeral localhost)"
    )
    parser.add_argument("--concurrency", default="1,5,10,25,50")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    server = None
    thread = None

    if args.url:
        parsed = urlparse(args.url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
    else:
        server = create_server("127.0.0.1", 0)
        host, port = server.server_address[0], int(server.server_address[1])
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

    try:
        rows = run_benchmark(host, port, levels, args.requests)
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()

    payload = {
        "workload": "mixed (25% /health, 25% /scope, 25% /verdict, 25% /leakage-check)",
        "requests_per_level": args.requests,
        "results": rows,
    }
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    print(rendered)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
