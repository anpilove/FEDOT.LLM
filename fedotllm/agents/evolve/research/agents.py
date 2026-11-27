"""Research model boundaries, using only checked development evidence."""

from __future__ import annotations

import ast
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from fedotllm.agents.evolve.model_contract import build_model_contract
from fedotllm.agents.evolve.storage.llm_audit import capture_structured_create
from fedotllm.agents.evolve.evaluation.judge import (
    measure_fedot_tests,
    confirm_candidate_tests,
)
from fedotllm.agents.evolve.agents.fixer import fix_lead
from fedotllm.agents.evolve.controller.probes import compare_behavior_probe
from fedotllm.agents.evolve.controller.probes import _behavior_probe_blocks_candidate
from fedotllm.agents.evolve.execution.checkout import (
    source_fingerprint,
    create_experiment_checkout,
)
from fedotllm.agents.evolve.storage.hypothesis import normalized_patch_hash
from fedotllm.agents.evolve.types import MatchSite
from .evidence import project_dev_evidence
from .protocol import DevDiagnosis, DevEvidence, ResearchProposal


class DevDiagnosisResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: Literal["support", "refute", "uncertain"]
    observations: list[str]
    counterevidence: list[str]
    next_check: str = Field(min_length=1)


def _client(inference, stage):
    if inference is None or not hasattr(inference, "config"):
        raise ValueError("configured inference required")
    contract = build_model_contract({stage: inference})
    if not contract["ok"]:
        raise ValueError(
            "model contract invalid: " + "; ".join(contract["diagnostics"])
        )
    return inference


def _origin(proposal, evidence):
    if not isinstance(proposal, ResearchProposal) or not isinstance(
        evidence, DevEvidence
    ):
        raise ValueError("typed proposal and DEV evidence required")
    if (proposal.study_id, proposal.proposal_id, proposal.protocol_hash) != (
        evidence.study_id,
        evidence.proposal_id,
        evidence.protocol_hash,
    ):
        raise ValueError("proposal and evidence origin mismatch")


def analyze_dev(
    *, inference, proposal: ResearchProposal, evidence: DevEvidence
) -> DevDiagnosis:
    _origin(proposal, evidence)
    if evidence.active_revision_id not in {"r1", "r2"}:
        raise ValueError("diagnosis requires active DEV revision")
    client = _client(inference, "scout")
    prompt = (
        "Diagnose the proposed intervention from DEV evidence only. "
        "Return support, refute, or uncertain; give counterevidence and next check.\n"
        + json.dumps(
            {
                "proposal": proposal.to_dict(),
                "dev_evidence": project_dev_evidence(evidence),
            },
            sort_keys=True,
        )
    )
    response, _ = capture_structured_create(
        client, prompt, DevDiagnosisResponse, stage="research_diagnosis"
    )
    return DevDiagnosis(
        evidence.study_id,
        evidence.proposal_id,
        evidence.protocol_hash,
        evidence.active_revision_id,
        evidence.hash,
        response.outcome,
        tuple(response.observations),
        tuple(response.counterevidence),
        response.next_check,
    )


def _read_site(source, file_path, line, source_hash, *, whole_file):
    from pathlib import Path
    from .protocol import FrozenSourceSite

    root = Path(source).absolute()
    if any(part.is_symlink() for part in (root, *root.parents)):
        raise ValueError("source checkout contains symlink")
    path = Path(file_path)
    if (
        path.is_absolute()
        or len(path.parts) < 2
        or path.parts[0] != "fedot"
        or any(part in {".", ".."} for part in path.parts)
        or path.suffix not in {".py", ".json"}
        or type(line) is not int
        or line < 1
    ):
        raise ValueError("invalid runtime source site")
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("source site contains symlink")
    if not current.is_file():
        raise ValueError("source site must exist")
    lines = current.read_text(encoding="utf-8").splitlines(keepends=True)
    if line > len(lines):
        raise ValueError("source site line outside file")
    return FrozenSourceSite(
        path.as_posix(),
        line,
        "".join(lines if whole_file else lines[line - 1 :]),
        source_hash,
    )


def collect_source_context(
    source, file_path: str, *, line: int, related_files=()
) -> str:
    """Read complete runtime modules so imports, class contracts and settings are visible."""
    from pathlib import Path

    from .protocol import _absolute_path

    root = _absolute_path(Path(source).absolute(), "source checkout")
    digest = source_fingerprint(root)
    primary = _read_site(root, file_path, line, digest, whole_file=True)
    related = [
        _read_site(root, path, 1, digest, whole_file=True) for path in related_files
    ]
    if source_fingerprint(root) != digest:
        raise ValueError("source changed while reading context")
    return json.dumps(
        {
            "opened_site": primary.to_dict(),
            "related_sites": [site.to_dict() for site in related],
        },
        sort_keys=True,
        ensure_ascii=False,
    )


class ResearchProposalResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    mechanism: str = Field(min_length=1)
    conditions: list[str] = Field(min_length=1)
    intervention: str = Field(min_length=1)
    expected_effect: str = Field(min_length=1)
    alternative: str = Field(min_length=1)
    falsification: str = Field(min_length=1)
    scope_recommendation: list[str] = Field(min_length=1)
    revision_intents: list[str] = Field(min_length=2, max_length=2)


def propose_research(
    *, inference, source_context: str, evidence: DevEvidence
) -> ResearchProposal:
    if not isinstance(evidence, DevEvidence):
        raise ValueError("typed DEV evidence required")
    if not evidence.baseline_results:
        raise ValueError("checked baseline required")
    from .protocol import FrozenSourceSite, canonical_digest, _unique_object

    if evidence.proposal_id is not None or evidence.active_revision_id is not None:
        raise ValueError("planner requires preproposal DEV evidence")
    try:
        context = json.loads(source_context, object_pairs_hook=_unique_object)
        if set(context) == {"opened_site", "related_sites"}:
            site = FrozenSourceSite(**context["opened_site"])
            related = site.related(context["related_sites"])
        else:
            site = FrozenSourceSite(**context)
            related = None
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid source context") from exc
    sources = [r.identity.source_hash for r in evidence.baseline_results]
    sources += [
        r.identity.source_hash
        for pair in evidence.observations
        for r in (pair.stock, pair.patch)
    ]
    if any(value != site.source_hash for value in sources):
        raise ValueError("source context and DEV origin mismatch")
    client = _client(inference, "scout")
    prompt = (
        "Propose one causal runtime intervention; give two revision intents, "
        "conditions, alternative explanation and falsifier.\n"
        + json.dumps(
            {
                "source_context": context,
                "dev_evidence": project_dev_evidence(evidence),
            },
            sort_keys=True,
        )
    )
    response, _ = capture_structured_create(
        client, prompt, ResearchProposalResponse, stage="research_proposal"
    )
    data = response.model_dump()
    for name in (
        "observation",
        "hypothesis",
        "mechanism",
        "intervention",
        "expected_effect",
        "alternative",
        "falsification",
    ):
        if not data[name].strip():
            raise ValueError("empty causal field")
    for name in ("conditions", "scope_recommendation", "revision_intents"):
        if any(not item.strip() for item in data[name]):
            raise ValueError("empty causal field")
        data[name] = tuple(data[name])
    return ResearchProposal(
        study_id=evidence.study_id,
        proposal_id=canonical_digest(
            {"evidence": evidence.hash, "source": context, "proposal": data}
        ),
        protocol_hash=evidence.protocol_hash,
        source_hash=site.source_hash,
        opened_site=site,
        related_sites=related,
        **data,
    )


def _python_site_context(text: str, line: int):
    """Identify the enclosing function and the exact bytes outside its AST span."""
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise ValueError("cannot parse Python at the opened source site") from exc
    functions = []
    statements = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        decorators = getattr(node, "decorator_list", ())
        start = decorators[0].lineno if decorators else node.lineno
        if start <= line <= node.end_lineno:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append((start, node))
            elif not any(
                isinstance(child, ast.stmt) for child in ast.iter_child_nodes(node)
            ):
                # A module-level value can itself be a frozen runtime site.
                statements.append((start, node))
    if functions:
        start, owner = max(functions, key=lambda scope: scope[0])
    elif len(statements) == 1:
        start, owner = statements[0]
    else:
        raise ValueError("opened source site has no unambiguous Python scope")
    # AST columns are UTF-8 byte offsets, including on non-ASCII source lines.
    lines = text.encode("utf-8").splitlines(keepends=True)
    before = b"".join(lines[: start - 1]) + lines[start - 1][: owner.col_offset]
    after = lines[owner.end_lineno - 1][owner.end_col_offset :] + b"".join(
        lines[owner.end_lineno :]
    )
    return start, bool(functions), before, after


def build_revision(
    *,
    source,
    workspace,
    proposal: ResearchProposal,
    revision_id: str,
    inference,
    evidence: DevEvidence,
    diagnosis: DevDiagnosis | None = None,
):
    if revision_id not in {"r1", "r2"}:
        raise ValueError("unknown revision ID")
    _origin(proposal, evidence)
    if revision_id == "r2":
        if (
            not isinstance(diagnosis, DevDiagnosis)
            or (
                diagnosis.study_id,
                diagnosis.proposal_id,
                diagnosis.protocol_hash,
                diagnosis.revision_id,
                diagnosis.evidence_digest,
            )
            != (
                evidence.study_id,
                evidence.proposal_id,
                evidence.protocol_hash,
                "r1",
                evidence.hash,
            )
            or evidence.active_revision_id != "r1"
        ):
            raise ValueError("r2 requires matching r1 diagnosis")
    elif diagnosis is not None or evidence.active_revision_id is not None:
        raise ValueError("r1 requires pre-revision evidence and no diagnosis")
    from pathlib import Path
    import shutil
    import tempfile
    from .protocol import Revision

    source = Path(source).absolute()
    workspace = Path(workspace).absolute()
    site = proposal.opened_site
    if source_fingerprint(source) != proposal.source_hash:
        raise ValueError("source fingerprint mismatch")
    whole_files = proposal.related_sites is not None
    opened = {item.file_path: item for item in (site, *(proposal.related_sites or ()))}
    for item in opened.values():
        if (
            _read_site(
                source,
                item.file_path,
                item.line,
                proposal.source_hash,
                whole_file=whole_files,
            )
            != item
        ):
            raise ValueError("opened source site mismatch")
    origins = [r.identity.source_hash for r in evidence.baseline_results]
    origins += [
        r.identity.source_hash
        for pair in evidence.observations
        for r in (pair.stock, pair.patch)
    ]
    if not origins or any(h != proposal.source_hash for h in origins):
        raise ValueError("DEV source origin mismatch")
    _client(inference, "fixer")
    feedback = render_dev_feedback(evidence, diagnosis)
    run_id = proposal.proposal_id
    destination = workspace / "experiments" / run_id / revision_id
    if destination.exists():
        raise ValueError("revision checkout already exists")
    previous = workspace / "experiments" / run_id / "r1"
    if revision_id == "r2" and not previous.is_dir():
        raise ValueError("r2 requires existing r1 checkout")
    baseline = measure_fedot_tests(source)
    checkout = create_experiment_checkout(
        source, workspace, run_id=run_id, candidate_id=revision_id
    )
    lead = MatchSite(
        channel="research",
        file_path=site.file_path,
        line=site.line,
        why=proposal.hypothesis,
        mechanism=proposal.mechanism,
        proposed_change=proposal.intervention,
        expected_metric_effect=proposal.expected_effect,
        hypothesis_kind="quality",
    )

    def read_related(path, line):
        item = _read_site(source, path, line, proposal.source_hash, whole_file=True)
        if source_fingerprint(source) != proposal.source_hash:
            raise ValueError("source changed while reading additional module")
        opened[item.file_path] = item
        return item.source_text

    def validate_edits(candidate):
        if any(edit.file_path not in opened for edit in candidate.edits):
            raise ValueError("revision changes a file outside the opened source sites")

    candidate = fix_lead(
        checkout,
        lead,
        inference=inference,
        workspace=workspace / revision_id,
        max_edits=None if whole_files else 1,
        **(
            {"read_source": read_related, "validate_edits": validate_edits}
            if whole_files
            else {}
        ),
        feedback=feedback,
        verification=render_proposal(proposal),
        hypothesis_id=proposal.proposal_id,
    )
    if candidate is None or not candidate.edits:
        raise ValueError("Fixer did not produce an applied intervention")
    if whole_files:
        from fedotllm.agents.evolve.execution.patch import apply_patch

        validate_edits(candidate)
        with tempfile.TemporaryDirectory(prefix="fedot-replay-") as temp:
            replay = Path(temp) / "checkout"
            shutil.copytree(
                source,
                replay,
                ignore=shutil.ignore_patterns(
                    ".git", "__pycache__", ".venv", ".pytest_cache"
                ),
            )
            if source_fingerprint(replay) != proposal.source_hash:
                raise ValueError("source fingerprint mismatch during patch replay")
            if not apply_patch(replay, candidate) or source_fingerprint(
                replay
            ) != source_fingerprint(checkout):
                raise ValueError("intervention replay differs from revision checkout")
    else:
        if len(candidate.edits) != 1:
            raise ValueError("Fixer did not produce one applied intervention")
        edit = candidate.edits[0]
        if edit.file_path != site.file_path:
            raise ValueError("revision edit must target the frozen opened source site")
        if edit.file_path.endswith(".py"):
            before = (source / edit.file_path).read_text(encoding="utf-8")
            after = (checkout / edit.file_path).read_text(encoding="utf-8")
            context = _python_site_context(before, site.line)
            if _python_site_context(after, context[0]) != context:
                raise ValueError(
                    "revision changes Python outside the opened source site"
                )
        # The legacy patcher has already applied the edit. Reverse it only on a copy.
        with tempfile.TemporaryDirectory(prefix="fedot-reverse-") as temp:
            reverse = Path(temp) / "checkout"
            shutil.copytree(checkout, reverse)
            target = reverse / edit.file_path
            current = target.read_text(encoding="utf-8")
            if not edit.new_code or current.count(edit.new_code) != 1:
                raise ValueError("intervention cannot be reversed unambiguously")
            target.write_text(
                current.replace(edit.new_code, edit.old_code, 1), encoding="utf-8"
            )
            if source_fingerprint(reverse) != proposal.source_hash:
                raise ValueError("reverse intervention did not restore source")
    checkout_hash = source_fingerprint(checkout)
    if checkout_hash == proposal.source_hash:
        raise ValueError("intervention did not change runtime source")
    if revision_id == "r2" and source_fingerprint(previous) == checkout_hash:
        raise ValueError("duplicate revision patch")
    patch_hash = normalized_patch_hash(
        candidate, proposal.source_hash, checkout=checkout
    )
    first = measure_fedot_tests(checkout)
    _, blocked, _ = confirm_candidate_tests(
        baseline, checkout, first=first, runner=measure_fedot_tests
    )
    if blocked is not None:
        raise ValueError("comparative FEDOT tests failed: " + blocked.reason)
    probe = compare_behavior_probe(source, checkout, candidate.behavior_probe)
    if _behavior_probe_blocks_candidate(probe):
        raise ValueError("behavior probe failed: " + probe["status"])
    return Revision(
        proposal.study_id,
        proposal.proposal_id,
        revision_id,
        proposal.protocol_hash,
        proposal.source_hash,
        patch_hash,
        checkout_hash,
        checkout,
        source,
        "patch",
        candidate,
        opened_files=tuple(opened) if whole_files else None,
    )


def render_proposal(proposal: ResearchProposal) -> str:
    return json.dumps(proposal.to_dict(), sort_keys=True)


def render_dev_feedback(evidence: DevEvidence, diagnosis: DevDiagnosis | None) -> str:
    data = {"dev_evidence": project_dev_evidence(evidence)}
    if diagnosis is not None:
        if (
            diagnosis.study_id,
            diagnosis.proposal_id,
            diagnosis.protocol_hash,
            diagnosis.revision_id,
            diagnosis.evidence_digest,
        ) != (
            evidence.study_id,
            evidence.proposal_id,
            evidence.protocol_hash,
            evidence.active_revision_id,
            evidence.hash,
        ):
            raise ValueError("diagnosis origin mismatch")
        data["diagnosis"] = {
            "outcome": diagnosis.outcome,
            "observations": diagnosis.observations,
            "counterevidence": diagnosis.counterevidence,
            "next_check": diagnosis.next_check,
        }
    return json.dumps(data, sort_keys=True)
