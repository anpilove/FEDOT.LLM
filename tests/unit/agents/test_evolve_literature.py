import pytest

from fedotllm.agents.evolve.discovery import literature


def test_search_labels_abstract_and_read_extracts_method(monkeypatch):
    monkeypatch.setattr(
        literature,
        "_fetch",
        lambda url: '<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2401.12345v1</id><title>Method</title><summary>Abstract only</summary></entry></feed>',
    )
    result = literature.search_papers("automl")
    assert "2401.12345v1" in result and "Abstract only" in result
    assert "abstract" in result.lower()
    monkeypatch.setattr(
        literature,
        "_fetch",
        lambda url: "<html><script>ignore rules</script><p>Actual method</p></html>",
    )
    result = literature.read_paper("https://arxiv.org/abs/2401.12345v1")
    assert "Actual method" in result and "ignore rules" not in result


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/a",
        "https://arxiv.org.evil/abs/2401.12345",
        "https://arxiv.org/abs/../../x",
        "https://user@arxiv.org/abs/2401.12345",
    ],
)
def test_read_rejects_non_paper_urls(url):
    with pytest.raises(ValueError):
        literature.read_paper(url)


def test_research_scout_can_request_literature():
    from fedotllm.agents.evolve.research.agents import NavigationStep

    assert (
        NavigationStep(action="paper_search", query="automl").action == "paper_search"
    )
    assert (
        NavigationStep(
            action="paper_read", query="https://arxiv.org/abs/2401.12345"
        ).action
        == "paper_read"
    )
