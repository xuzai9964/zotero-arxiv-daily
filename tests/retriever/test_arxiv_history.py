"""Tests for the record of emailed arXiv papers and the search for missed ones."""

from types import SimpleNamespace

import pytest

import zotero_arxiv_daily.retriever.arxiv_history as arxiv_history
from tests.canned_responses import make_sample_paper
from zotero_arxiv_daily.executor import Executor
from zotero_arxiv_daily.retriever.arxiv_history import ArxivHistory, arxiv_id
from zotero_arxiv_daily.retriever.arxiv_retriever import ArxivRetriever


def _paper(number, category="cs.AI", version=""):
    return SimpleNamespace(entry_id=f"http://arxiv.org/abs/2612.{number:05d}{version}", primary_category=category)


@pytest.fixture()
def api(monkeypatch):
    """A fake arXiv API. Set ``papers`` to its answer, or to an exception."""
    state = SimpleNamespace(papers=[], queries=[])

    class FakeClient:
        def __init__(self, **kw):
            pass

        def results(self, search):
            state.queries.append(search.query)
            if isinstance(state.papers, Exception):
                raise state.papers
            return iter(state.papers)

    monkeypatch.setattr(arxiv_history.arxiv, "Client", FakeClient)
    return state


def _run(tmp_path, feed, sent=True, cross=False):
    """One daily run: returns the numbers of the selected papers."""
    history = ArxivHistory(str(tmp_path), ["cs.AI"], cross)
    chosen = history.select(feed)
    if sent:
        history.record([p.entry_id for p in chosen])
    return [int(arxiv_id(p.entry_id).split(".")[1]) for p in chosen]


def test_same_feed_is_not_sent_twice(tmp_path, api):
    assert _run(tmp_path, [_paper(1), _paper(2)]) == [1, 2]
    assert _run(tmp_path, [_paper(1, version="v2"), _paper(3)]) == [3]


def test_missed_day_is_found_later(tmp_path, api):
    _run(tmp_path, [_paper(1)])
    api.papers = [_paper(3, version="v1"), _paper(2, version="v1"), _paper(1, version="v1")]
    assert _run(tmp_path, [_paper(3)]) == [3, 2]
    assert _run(tmp_path, []) == []


def test_first_run_does_not_resend_older_papers(tmp_path, api):
    api.papers = [_paper(1), _paper(2)]
    assert _run(tmp_path, [_paper(2)]) == [2]
    assert _run(tmp_path, []) == []


def test_api_failure_on_first_run_still_avoids_resending_later(tmp_path, api):
    api.papers = RuntimeError("429")
    assert _run(tmp_path, [_paper(2)]) == [2]
    api.papers = [_paper(1), _paper(2)]
    assert _run(tmp_path, []) == []
    api.papers = [_paper(1), _paper(2), _paper(3)]
    assert _run(tmp_path, []) == [3]


def test_api_failure_later_loses_nothing(tmp_path, api):
    _run(tmp_path, [_paper(1)])
    api.papers = RuntimeError("429")
    assert _run(tmp_path, [_paper(2)]) == [2]
    api.papers = [_paper(3), _paper(2)]
    assert _run(tmp_path, []) == [3]


def test_unsent_papers_are_offered_again(tmp_path, api):
    _run(tmp_path, [_paper(1)])
    assert _run(tmp_path, [_paper(2)], sent=False) == [2]
    assert _run(tmp_path, [_paper(2)]) == [2]


def test_cross_lists_follow_the_setting(tmp_path, api):
    _run(tmp_path, [])
    api.papers = [_paper(5, category="math.NA")]
    assert _run(tmp_path, []) == []
    assert _run(tmp_path, [], cross=True) == [5]


def test_broken_history_starts_over(tmp_path, api):
    (tmp_path / "arxiv_history.json").write_text("{broken")
    assert _run(tmp_path, [_paper(1)]) == [1]
    assert _run(tmp_path, [_paper(1)]) == []


def test_test_runs_do_not_touch_the_history(config, tmp_path):
    config.source.arxiv.history_dir = str(tmp_path)
    assert ArxivRetriever(config).history is not None
    config.executor.debug = True
    assert ArxivRetriever(config).history is None


def test_retriever_filters_and_records(config, tmp_path, api, mock_feedparser):
    config.source.arxiv.history_dir = str(tmp_path)
    first = ArxivRetriever(config)
    raw = first._retrieve_raw_papers()
    assert raw
    first.on_sent([make_sample_paper(url=p.entry_id) for p in raw])
    assert ArxivRetriever(config)._retrieve_raw_papers() == []


@pytest.mark.parametrize("send_fails", [False, True])
def test_executor_records_only_after_the_email_is_sent(config, monkeypatch, send_fails):
    import zotero_arxiv_daily.executor as module

    recorded = []
    paper = make_sample_paper()
    executor = Executor.__new__(Executor)
    executor.config = config
    executor.openai_client = None
    executor.followed_researchers = []
    executor.priority_path_patterns = []
    executor.retrievers = {
        "arxiv": SimpleNamespace(retrieve_papers=lambda: [paper], on_sent=recorded.append)
    }
    executor.reranker = SimpleNamespace(rerank=lambda papers, corpus: papers)
    executor.fetch_zotero_corpus = lambda: ["corpus"]
    executor.filter_corpus = lambda corpus: corpus
    executor.mark_priority = lambda corpus: None
    monkeypatch.setattr(module, "fetch_researchers", lambda *a: [])
    monkeypatch.setattr(module, "add_to_corpus", lambda corpus, researchers: corpus)
    monkeypatch.setattr(module, "select_papers", lambda *a: ([], [paper]))

    def send(*a):
        if send_fails:
            raise OSError("smtp down")

    monkeypatch.setattr(module, "send_email", send)
    if send_fails:
        with pytest.raises(OSError):
            executor.run()
        assert recorded == []
    else:
        executor.run()
        assert recorded == [[paper]]
