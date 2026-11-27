"""Generic recovery preserves source identity and bounded model calls."""

from fedotllm.agents.evolve.agents import probe_builder
from fedotllm.agents.evolve.discovery.repo_map import search_callers
from fedotllm.agents.evolve.types import SnippetResult
import pytest


def test_qualified_callers_use_receiver_class(tmp_path):
    (tmp_path / "fedot").mkdir()
    (tmp_path / "fedot/a.py").write_text(
        "class A:\n"
        "    def run(self):\n"
        "        self.save()\n"
        "        A.save(self)\n"
        "class B:\n"
        "    def run(self):\n"
        "        self.save()\n"
        "        other.save()\n"
    )
    assert [s.line for s in search_callers(tmp_path, "A.save")] == [3, 4]
    assert len(search_callers(tmp_path, "save")) == 4
    assert len(search_callers(tmp_path, "A.save", limit=1)) == 1
    assert search_callers(tmp_path, "") == []


@pytest.mark.parametrize("last_status", ["ok", "runtime_error"])
def test_final_probe_correction_executes_and_stops(tmp_path, monkeypatch, last_status):
    prompts, runs = [], []
    monkeypatch.setattr(
        probe_builder,
        "format_snippet_feedback",
        lambda *a, **k: "TypeError: invalid argument",
    )
    monkeypatch.setattr(
        probe_builder, "open_runtime", lambda *a, **k: "def transform(data): pass"
    )

    def capture(inference, prompt, schema, **kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            return schema(action="read", file_path="fedot/a.py"), None
        return schema(action="run", run_code=f"probe_{len(prompts)}"), None

    monkeypatch.setattr(probe_builder, "capture_structured_create", capture)

    def execute(checkout, code):
        runs.append(code)
        status = "runtime_error" if len(runs) == 1 else last_status
        return SnippetResult(
            status=status,
            code=code,
            stdout="EVOLVE_OBSERVATION=1\n" if status == "ok" else "",
            stderr="TypeError: invalid argument",
            exit_code=0 if status == "ok" else 1,
        )

    monkeypatch.setattr(probe_builder, "run_fedot_snippet", execute)
    result = probe_builder.repair_behavior_probe(
        tmp_path,
        inference=object(),
        frozen_patch="frozen source",
        verification="contract",
        failed_probe="bad probe",
        failed_result=None,
        max_steps=1,
    )
    assert result == ("probe_3" if last_status == "ok" else None)
    assert len(prompts) == 3 and runs == ["probe_2", "probe_3"]
    assert "TypeError" in prompts[-1] and "frozen source" in prompts[-1]


@pytest.mark.parametrize("always_empty", [False, True])
def test_empty_source_patch_gets_bounded_format_correction(
    tmp_path, monkeypatch, always_empty
):
    from fedotllm.agents.evolve.agents.fixer import fix_lead
    from fedotllm.agents.evolve.agents.propose import PatchHunk, PatchProposal
    from fedotllm.agents.evolve.types import MatchSite

    source = tmp_path / "source"
    (source / "fedot").mkdir(parents=True)
    (source / "fedot/a.py").write_text("def value():\n    return 1\n")
    prompts = []

    class Inference:
        def create(self, prompt, schema):
            prompts.append(prompt)
            if always_empty or len(prompts) == 1:
                return PatchProposal(status="patch", file_path="")
            return PatchProposal(
                status="patch",
                file_path="fedot/a.py",
                edits=[
                    PatchHunk(
                        file_path="fedot/a.py", old_code="return 1", new_code="return 3"
                    )
                ],
            )

    candidate = fix_lead(
        source,
        MatchSite("oracle", "fedot/a.py", 1, "value contract"),
        inference=Inference(),
        workspace=tmp_path / "work",
        max_edits=1,
    )
    assert len(prompts) == (3 if always_empty else 2)
    assert "no edits" in prompts[1]
    assert (candidate is None) == always_empty
    assert ("return 3" in (source / "fedot/a.py").read_text()) != always_empty
