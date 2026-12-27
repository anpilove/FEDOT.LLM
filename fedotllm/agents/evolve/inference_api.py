"""HTTP inference & control-plane API for EvolveAgent × FEDOT v1.1.

Zero external runtime dependencies (Python stdlib ThreadingHTTPServer) so any
reviewer can start the service immediately and call every endpoint with curl:

    python -m fedotllm.agents.evolve.inference_api --host 127.0.0.1 --port 8080

Endpoints:
    GET  /health         Liveness/readiness probe and target version metadata
    GET  /models         Baseline (FEDOT stock 8990f28) vs FEDOT v1.1 metrics
    GET  /openapi.json   Minimal OpenAPI 3.1 schema for all endpoints
    POST /scope          Classify changed FEDOT file paths into test scope tier
    POST /verdict        Paired promotion verdict (error-reduction ROC-AUC, IQM, L1O)
    POST /leakage-check  Benchmark leakage firewall check (TabArena / BeyondArena)
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import statistics
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SERVICE_VERSION = "1.1.0"
FEDOT_BASE_COMMIT = "8990f28b0664c99f7eb2fddcee3931151fe16e79"
FEDOT_V1_1_SHA256 = "b8b6603e6f89822330f2f651cbac90a136f3da29f11e88d4f772cecc818b418b"
FEDOT_STOCK_SHA256 = "eac8d131a690c58e22f39789ceee00a2b0899d43186807b7c15f5474a7920533"

BLOCKED_BENCHMARK_TOKENS = (
    "tabarena",
    "beyondarena",
    "sealed_mvp_1h",
    "hr_analytics_job_change",
    "qsar-tid-11",
    "hiva_agnostic",
    "polish_companies_bankruptcy",
    "maternal_health_risk",
    "airfoil_self_noise",
    "naticusdroid",
    "hazelnut-spread-contaminant",
    "concrete_compressive_strength",
    "miami_housing",
    "blood-transfusion-service-center",
    "bank_customer_churn",
    "apsfailure",
    "bioresponse",
    "customer_satisfaction_in_airline",
    "fitness_club",
    "amazon_employee_access",
    "e-commereshippingdata",
    "in_vehicle_coupon_recommendation",
    "credit_card_clients_default",
    "givemesocredit",
    "givemesomecredit",
    "students_dropout_and_academic_success",
    "physiochemical_protein",
    "healthcare_insurance_expenses",
    "superconductivity",
    "kddcup09_appetency",
    "online_shoppers_intention",
    "website_phishing",
    "another-dataset-on-used-fiat-500",
    "seismic-bumps",
    "taiwanese_bankruptcy_prediction",
    "coil2000_insurance_policies",
    "diabetes130us",
    "food_delivery_time",
    "micro_mass",
    "anes_voting_2026",
    "drug_induced_autoimmunity",
    "biogeographical_ancestry",
    "thyroid_discordant",
)

_MODELS_PAYLOAD: dict[str, Any] = {
    "service": "evolve-agent-inference",
    "service_version": SERVICE_VERSION,
    "fedot_base_commit": FEDOT_BASE_COMMIT,
    "models": [
        {
            "name": "FEDOT_stock8990",
            "role": "baseline",
            "sha256": FEDOT_STOCK_SHA256,
            "tabarena_lite_elo": 1119.1,
            "tabarena_family_rank": "37/43",
            "tabarena_config_rank": "64/85",
            "failures": "4/51",
            "mean_train_minutes": 58.6,
        },
        {
            "name": "FEDOT_evolve_v1_1",
            "role": "production_candidate",
            "sha256": FEDOT_V1_1_SHA256,
            "prs": "anpilove/FEDOT#64-#70 (combined #71)",
            "tabarena_lite_elo": 1226.8,
            "elo_delta": "+107.7",
            "tabarena_family_rank": "32/43",
            "tabarena_config_rank": "50/85",
            "valid_47_wtl": "33/1/13",
            "valid_47_mean_delta_pct": 7.02,
            "beyondarena_valid": "16/17",
            "beyondarena_mean_delta_pct": 3.14,
            "failures": "0/51",
            "mean_train_minutes": 57.2,
            "unit_tests": "316/316",
            "ts_non_regression": "4/4",
        },
    ],
}

_OPENAPI_SPEC: dict[str, Any] = {
    "openapi": "3.1.0",
    "info": {
        "title": "EvolveAgent × FEDOT v1.1 Inference & Control API",
        "version": SERVICE_VERSION,
    },
    "paths": {
        "/health": {"get": {"summary": "Liveness and readiness probe"}},
        "/models": {"get": {"summary": "Baseline vs FEDOT v1.1 registry metadata"}},
        "/scope": {"post": {"summary": "Patch AST/path scope classification"}},
        "/verdict": {"post": {"summary": "Paired multi-seed promotion verdict"}},
        "/leakage-check": {"post": {"summary": "Benchmark leakage firewall check"}},
    },
}


def classify_patch_scope(
    changed_files: list[str], source_snippet: str | None = None
) -> dict[str, Any]:
    """Classify changed FEDOT paths into an evaluation scope tier."""
    normalized = [
        f.replace("\\", "/").lower() for f in changed_files if isinstance(f, str)
    ]
    if not normalized:
        raise ValueError("changed_files must be a non-empty list of file paths")

    syntax_ok: bool | None = None
    syntax_error: str | None = None
    if source_snippet is not None:
        try:
            ast.parse(source_snippet)
            syntax_ok = True
        except SyntaxError as exc:
            syntax_ok = False
            syntax_error = f"{exc.msg} (line {exc.lineno})"

    def _has_any(tokens: tuple[str, ...]) -> bool:
        return any(any(tok in path for tok in tokens) for path in normalized)

    has_ts = _has_any(("time_series", "/ts/", "lagged", "forecast", "gapfilling"))
    has_cat = _has_any(("categorical", "encoding", "one_hot", "catboost"))
    has_clf = _has_any(("classification", "classifier", "calibration", "temperature"))
    has_reg = _has_any(("regression", "regressor"))
    has_core = _has_any(
        (
            "api_composer",
            "tuner",
            "composer",
            "pipeline",
            "search_space",
            "operation",
            "core/",
            "node",
            "model_adapter",
        )
    )

    if has_core or (int(has_ts) + int(has_clf) + int(has_reg) >= 2):
        tier = "core_shared"
        checks = [
            "stage0_tabular",
            "stage0_ts_forecasting",
            "wiring_gate",
            "dev_v2_1h_multiseed",
        ]
        dev_tasks = 8
    elif has_ts and not (has_cat or has_clf or has_reg):
        tier = "ts_only"
        checks = ["stage0_ts_forecasting", "wiring_gate"]
        dev_tasks = 4
    elif has_cat and not (has_ts or has_clf or has_reg):
        tier = "categorical_only"
        checks = ["stage0_tabular", "wiring_gate", "dev_v2_categorical_slice"]
        dev_tasks = 3
    elif has_clf and not (has_ts or has_reg):
        tier = "classification_only"
        checks = ["stage0_tabular", "wiring_gate", "dev_v2_clf_slice"]
        dev_tasks = 6
    elif has_reg and not (has_ts or has_clf):
        tier = "regression_only"
        checks = ["stage0_tabular", "wiring_gate", "dev_v2_reg_slice"]
        dev_tasks = 2
    else:
        tier = "tabular_only"
        checks = ["stage0_tabular", "wiring_gate", "dev_v2_1h_multiseed"]
        dev_tasks = 8

    return {
        "scope_tier": tier,
        "required_checks": checks,
        "dev_tasks_count": dev_tasks,
        "requires_ts_smoke": "stage0_ts_forecasting" in checks,
        "syntax_ok": syntax_ok,
        "syntax_error": syntax_error,
        "changed_files": normalized,
    }


def _relative_error_gain(metric: str, baseline: float, candidate: float) -> float:
    """Return positive % when candidate reduces error vs baseline."""
    metric_norm = metric.lower()
    if metric_norm in ("roc_auc", "auc", "roc-auc"):
        base_err = max(1e-12, 1.0 - baseline)
        cand_err = max(0.0, 1.0 - candidate)
    elif metric_norm in ("log_loss", "logloss", "rmse", "mae", "mse"):
        base_err = max(1e-12, baseline)
        cand_err = max(0.0, candidate)
    else:
        raise ValueError(f"Unsupported metric: {metric}")
    return (base_err - cand_err) / base_err * 100.0


def _iqm(values: list[float]) -> float:
    if not values:
        return 0.0
    if len(values) < 4:
        return float(statistics.mean(values))
    s = sorted(values)
    k = int(len(s) * 0.25)
    trimmed = s[k : len(s) - k]
    return float(statistics.mean(trimmed)) if trimmed else float(statistics.mean(s))


def evaluate_paired_verdict(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute canonical same-hardware promotion verdict for paired runs."""
    pairs = payload.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("pairs must be a non-empty list")

    hook_errors = int(payload.get("hook_errors", 0))
    min_mean_delta = float(payload.get("min_mean_delta_pct", 0.25))
    min_iqm_delta = float(payload.get("min_iqm_delta_pct", 0.0))

    deltas: list[float] = []
    hosts_mismatch: list[str] = []
    runtime_errors = 0

    for idx, pair in enumerate(pairs):
        if pair.get("error"):
            runtime_errors += 1
            continue
        base_host = pair.get("baseline_host")
        cand_host = pair.get("candidate_host")
        if base_host and cand_host and base_host != cand_host:
            hosts_mismatch.append(pair.get("dataset", f"pair_{idx}"))
        base_val = pair.get("baseline")
        cand_val = pair.get("candidate")
        if base_val is None or cand_val is None:
            runtime_errors += 1
            continue
        base_f = float(base_val)
        cand_f = float(cand_val)
        if not (math.isfinite(base_f) and math.isfinite(cand_f)):
            runtime_errors += 1
            continue
        deltas.append(_relative_error_gain(str(pair["metric"]), base_f, cand_f))

    if runtime_errors > 0 or hook_errors > 0 or hosts_mismatch:
        return {
            "verdict": "NOT_EVALUATED" if runtime_errors > 0 else "REJECT",
            "reasons": [
                r
                for r in (
                    f"runtime_errors={runtime_errors}" if runtime_errors else "",
                    f"hook_errors={hook_errors}" if hook_errors else "",
                    f"cross_host_mismatch={hosts_mismatch}" if hosts_mismatch else "",
                )
                if r
            ],
            "pairs_total": len(pairs),
            "pairs_valid": len(deltas),
        }

    mean_delta = float(statistics.mean(deltas))
    median_delta = float(statistics.median(deltas))
    iqm_delta = _iqm(deltas)
    wins = sum(1 for d in deltas if d > 1e-9)
    losses = sum(1 for d in deltas if d < -1e-9)
    ties = len(deltas) - wins - losses

    l1o_min = (
        min(
            float(statistics.mean(deltas[:i] + deltas[i + 1 :]))
            for i in range(len(deltas))
        )
        if len(deltas) > 1
        else mean_delta
    )

    reasons: list[str] = []
    if mean_delta < min_mean_delta:
        reasons.append(f"mean_delta={mean_delta:.3f}% < {min_mean_delta:.3f}%")
    if iqm_delta < min_iqm_delta:
        reasons.append(f"iqm_delta={iqm_delta:.3f}% < {min_iqm_delta:.3f}%")
    if l1o_min < 0.0:
        reasons.append(f"l1o_min={l1o_min:.3f}% < 0.0% (outlier-sensitive)")

    verdict = "PROMOTE" if not reasons else "REJECT"
    return {
        "verdict": verdict,
        "reasons": reasons,
        "pairs_total": len(pairs),
        "pairs_valid": len(deltas),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mean_delta_pct": round(mean_delta, 4),
        "median_delta_pct": round(median_delta, 4),
        "iqm_delta_pct": round(iqm_delta, 4),
        "l1o_min_delta_pct": round(l1o_min, 4),
    }


def check_leakage(text: str) -> dict[str, Any]:
    """Check prompt/query text against protected blind benchmark identifiers."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    low = text.lower()
    hits = [
        tok
        for tok in BLOCKED_BENCHMARK_TOKENS
        if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", low)
    ]
    return {
        "allowed": len(hits) == 0,
        "blocked_tokens": hits,
        "checked_chars": len(text),
    }


class EvolveInferenceHandler(BaseHTTPRequestHandler):
    """Thread-safe HTTP handler serving EvolveAgent control-plane endpoints."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep stdout clean during load tests unless explicitly enabled.
        return

    def _send_json(self, status: int, body: dict[str, Any], started_ns: int) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Process-Time-Ms", f"{elapsed_ms:.3f}")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > 1_048_576:
            raise ValueError("Invalid Content-Length (max 1 MiB)")
        raw = self.rfile.read(length) if length else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        started = time.perf_counter_ns()
        if self.path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "evolve-agent-inference",
                    "version": SERVICE_VERSION,
                    "fedot_v1_1_sha256": FEDOT_V1_1_SHA256[:12],
                },
                started,
            )
            return
        if self.path == "/models":
            self._send_json(HTTPStatus.OK, _MODELS_PAYLOAD, started)
            return
        if self.path == "/openapi.json":
            self._send_json(HTTPStatus.OK, _OPENAPI_SPEC, started)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, started)

    def do_POST(self) -> None:  # noqa: N802
        started = time.perf_counter_ns()
        try:
            body = self._read_json()
            if self.path == "/scope":
                result = classify_patch_scope(
                    body.get("changed_files", []),
                    body.get("source_snippet"),
                )
                self._send_json(HTTPStatus.OK, result, started)
                return
            if self.path == "/verdict":
                result = evaluate_paired_verdict(body)
                self._send_json(HTTPStatus.OK, result, started)
                return
            if self.path == "/leakage-check":
                result = check_leakage(body.get("text", ""))
                self._send_json(HTTPStatus.OK, result, started)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, started)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, started)


def create_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), EvolveInferenceHandler)
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="EvolveAgent HTTP inference API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    server = create_server(args.host, args.port)
    print(f"EvolveAgent API listening on http://{args.host}:{args.port} (GET /health)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
