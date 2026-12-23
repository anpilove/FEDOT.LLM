"""Evolutionary search (post-initial generations & valid offspring) and HPO telemetry.

Pure-stdlib module so it can be imported directly both by the controller venv
and by the isolated worker subprocess (``.runtime/worker/bin/python``).
"""
from typing import Any

EVOLUTIONARY_OPERATOR_TYPES = frozenset({"mutation", "crossover", "regularization"})


def _safe_float(val: Any) -> float | None:
    try:
        if val is None:
            return None
        return float(val)
    except Exception:
        return None


def _parent_operator_type(individual: Any) -> str | None:
    op = getattr(individual, "parent_operator", None)
    if op is None:
        return None
    op_type = getattr(op, "type_", None)
    if op_type is not None:
        return str(op_type)
    return None


def _is_valid_fitness(individual: Any) -> bool:
    fit = getattr(individual, "fitness", None)
    return bool(fit is not None and getattr(fit, "valid", False))


def _fitness_value(individual: Any) -> float | None:
    fit = getattr(individual, "fitness", None)
    if fit is None or not getattr(fit, "valid", False):
        return None
    if hasattr(fit, "value"):
        return _safe_float(fit.value)
    values = getattr(fit, "values", None)
    if values:
        return _safe_float(values[0])
    return None


def _graph_signature(individual: Any) -> str:
    return str(getattr(individual, "graph", ""))


def extract_history_telemetry(history: Any) -> dict[str, Any]:
    """Distinguish generation 0 (initial population) from true post-initial evolution."""
    out: dict[str, Any] = {
        "generations_total": 0,
        "generations_after_initial": 0,
        "initial_population_size": 0,
        "initial_population_valid": 0,
        "evaluated_individuals": 0,
        "valid_individuals": 0,
        "unique_pipelines": 0,
        "offspring_candidates_total": 0,
        "valid_offspring_count": 0,
        "novel_valid_offspring_count": 0,
        "offspring_by_operator": {},
        "evolution_actually_ran": False,
        "internal_cv_fitness": None,
        "top_pipelines": [],
    }
    if history is None:
        return out

    try:
        gens = list(getattr(history, "generations", []) or [])
    except Exception as exc:
        out["history_error"] = str(exc)
        return out

    out["generations_total"] = len(gens)
    out["generations_after_initial"] = max(0, len(gens) - 1)
    if not gens:
        return out

    gen0 = list(gens[0] or [])
    out["initial_population_size"] = len(gen0)
    gen0_uids: set[str] = set()
    gen0_graphs: set[str] = set()
    for ind in gen0:
        uid = getattr(ind, "uid", None)
        if uid is not None:
            gen0_uids.add(str(uid))
        g_sig = _graph_signature(ind)
        if g_sig:
            gen0_graphs.add(g_sig)
        if _is_valid_fitness(ind):
            out["initial_population_valid"] += 1

    seen_graphs: dict[str, float] = {}
    seen_offspring_uids: set[str] = set()
    op_counts: dict[str, int] = {}
    evaluated = 0
    valid = 0

    for gen_idx, gen in enumerate(gens):
        for ind in list(gen or []):
            evaluated += 1
            is_valid = _is_valid_fitness(ind)
            g_sig = _graph_signature(ind)
            if is_valid:
                valid += 1
                fval = _fitness_value(ind)
                if fval is not None and (g_sig not in seen_graphs or fval < seen_graphs[g_sig]):
                    seen_graphs[g_sig] = fval

            if gen_idx == 0:
                continue

            uid_raw = getattr(ind, "uid", None)
            uid = str(uid_raw) if uid_raw is not None else f"g{gen_idx}_{evaluated}"
            if uid in gen0_uids or uid in seen_offspring_uids:
                continue

            op_type = _parent_operator_type(ind)
            has_parents = bool(getattr(ind, "parents", None))
            native_gen = getattr(ind, "native_generation", None)
            is_offspring = (
                op_type in EVOLUTIONARY_OPERATOR_TYPES
                or (op_type is not None and has_parents)
                or (native_gen is not None and int(native_gen) >= 1 and has_parents)
            )
            if not is_offspring:
                continue

            seen_offspring_uids.add(uid)
            out["offspring_candidates_total"] += 1
            op_key = op_type or "evolutionary"
            op_counts[op_key] = op_counts.get(op_key, 0) + 1
            if is_valid:
                out["valid_offspring_count"] += 1
                if g_sig and g_sig not in gen0_graphs:
                    out["novel_valid_offspring_count"] += 1

    out["evaluated_individuals"] = evaluated
    out["valid_individuals"] = valid
    out["unique_pipelines"] = len(seen_graphs)
    out["offspring_by_operator"] = dict(sorted(op_counts.items()))
    out["evolution_actually_ran"] = bool(
        out["generations_after_initial"] >= 1 and out["valid_offspring_count"] >= 1
    )

    sorted_seen = sorted(seen_graphs.items(), key=lambda kv: kv[1])
    if sorted_seen:
        out["internal_cv_fitness"] = round(sorted_seen[0][1], 5)
    out["top_pipelines"] = [
        {"fitness": round(v, 5), "pipeline": k[:220]} for k, v in sorted_seen[:5]
    ]
    return out


def extract_model_telemetry(
    model: Any,
    *,
    stage_times: dict[str, float] | None = None,
    hpo_evals: int = 0,
    hpo_valid_evals: int | None = None,
    hpo_invalid_evals: int | None = None,
    hpo_error_samples: list[dict[str, Any]] | None = None,
    hook_telemetry: dict[str, Any] | None = None,
    total_fit_s: float | None = None,
    predict_s: float | None = None,
) -> dict[str, Any]:
    """Build unified evolution + HPO telemetry dict from a fitted Fedot model."""
    selected_preset = None
    try:
        params = getattr(model, "params", None)
        if params is not None:
            selected_preset = str(params.get("preset"))
    except Exception:
        pass

    composer = getattr(model, "api_composer", None)
    was_optimised = bool(getattr(composer, "was_optimised", False))
    was_tuned = bool(getattr(composer, "was_tuned", False))

    hist_info = extract_history_telemetry(getattr(model, "history", None))
    times = dict(stage_times or {})
    if total_fit_s is not None:
        times["total_fit_s"] = round(float(total_fit_s), 3)
    if predict_s is not None:
        times["predict_s"] = round(float(predict_s), 3)

    tuning_s = float(times.get("tuning_s") or 0.0)
    composing_s = float(times.get("composing_s") or 0.0)
    hpo_ran = bool(was_tuned or int(hpo_evals) > 0 or tuning_s > 0.5)

    evolution = {
        "selected_preset": selected_preset,
        "was_optimised": was_optimised,
        "was_tuned": was_tuned,
        # Backwards-compatible alias kept for existing readers
        "generations_count": hist_info["generations_total"],
        **hist_info,
    }
    hpo: dict[str, Any] = {
        "was_tuned": was_tuned,
        "tuning_s": round(tuning_s, 3),
        "hpo_evals": int(hpo_evals),
        "hpo_ran": hpo_ran,
    }
    if hpo_valid_evals is not None:
        hpo["hpo_valid_evals"] = int(hpo_valid_evals)
    if hpo_invalid_evals is not None:
        hpo["hpo_invalid_evals"] = int(hpo_invalid_evals)
    if hpo_error_samples:
        hpo["hpo_error_samples"] = list(hpo_error_samples)[:5]
    return {
        "stage_times": times,
        "evolution": evolution,
        "hpo": hpo,
        "hook_telemetry": dict(hook_telemetry or {}),
        "composing_s": round(composing_s, 3),
    }
