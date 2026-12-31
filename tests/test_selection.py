"""Tests for zotero_arxiv_daily.selection, corpus weighting and the highlighted/other email layout."""

import json
from datetime import datetime

import numpy as np
import pytest

from tests.canned_responses import make_sample_corpus, make_sample_paper
from tests.reranker.test_base_reranker import StubReranker
from zotero_arxiv_daily import selection
from zotero_arxiv_daily.construct_email import render_email
from zotero_arxiv_daily.executor import Executor
from zotero_arxiv_daily.protocol import CorpusPaper


def _papers(n):
    return [make_sample_paper(title=f"P{i}", url=f"http://x/{i}") for i in range(n)]


def _stub_llm(monkeypatch, scores=None, fail_profile=False, fail_judge=False):
    """Replace the LLM. *scores* maps a paper title to its rating; missing titles are left unrated."""
    calls = []

    def fake(client, params, messages):
        calls.append(messages)
        if "reference library" in messages[0]["content"]:
            if fail_profile:
                raise RuntimeError("secret topic")
            return "internal waves"
        if fail_judge:
            return "not json"
        out = []
        for block in messages[1]["content"].split("ID: ")[1:]:
            title = block.split("Title: ")[1].split("\n")[0]
            if title in scores:
                out.append({"id": int(block.split("\n")[0]), "score": scores[title], "reason": f"because {title}"})
        return "```json\n" + json.dumps(out) + "\n```"

    monkeypatch.setattr(selection, "_request_llm", fake)
    return calls


def test_highlights_by_llm_rating_and_lists_the_rest(config, monkeypatch):
    config.selection.highlight_num = 2
    config.selection.judge_num = 4
    _stub_llm(monkeypatch, {"P0": 2, "P1": 6, "P2": 9, "P3": 7})
    top, others = selection.select_papers(None, config, _papers(6), make_sample_corpus())
    assert [p.title for p in top] == ["P2", "P3"]
    assert top[0].reason == "because P2"
    assert [p.title for p in others] == ["P1", "P0", "P4", "P5"]


def test_no_highlight_below_min_relevance(config, monkeypatch):
    _stub_llm(monkeypatch, {"P0": 1, "P1": 4})
    top, others = selection.select_papers(None, config, _papers(2), make_sample_corpus())
    assert top == []
    assert len(others) == 2


@pytest.mark.parametrize("failure", [{"fail_profile": True}, {"fail_judge": True}])
def test_llm_failure_falls_back_to_similarity_order(config, monkeypatch, failure):
    config.selection.highlight_num = 2
    _stub_llm(monkeypatch, {}, **failure)
    top, others = selection.select_papers(None, config, _papers(3), make_sample_corpus())
    assert [p.title for p in top] == ["P0", "P1"]
    assert [p.title for p in others] == ["P2"]


def test_all_judged_papers_are_rated_across_batches(config, monkeypatch):
    _stub_llm(monkeypatch, {f"P{i}": i % 10 for i in range(30)})
    papers = _papers(30)
    selection.select_papers(None, config, papers, make_sample_corpus())
    assert [p.relevance for p in papers] == [i % 10 for i in range(30)]


def test_own_words_are_added_to_inferred_interests(config, monkeypatch):
    config.selection.interests = "no turbulence modelling"
    calls = _stub_llm(monkeypatch, {})
    selection.select_papers(None, config, _papers(1), make_sample_corpus())
    assert "internal waves" in calls[-1][1]["content"]
    assert "no turbulence modelling" in calls[-1][1]["content"]


def test_profile_puts_priority_papers_first(monkeypatch):
    calls = _stub_llm(monkeypatch)
    corpus = make_sample_corpus(3)
    corpus[0].priority = True
    selection.summarize_interests(None, {}, corpus)
    lines = calls[0][1]["content"].split("\n")
    assert "[PRIORITY]" in lines[1] and "Corpus Paper 0" in lines[1]
    assert "topic-0" in lines[1]
    assert "topic-1" not in "".join(lines) and "topic-2" not in "".join(lines)


def test_one_strong_match_is_not_diluted_by_other_topics():
    corpus = make_sample_corpus(20)
    sim = np.full((2, 20), 0.3)
    sim[0] = 0.4
    sim[1, :5] = 0.9
    ranked = StubReranker(sim).rerank(_papers(2), corpus)
    assert ranked[0].title == "P1"
    # Corpus is sorted newest first, so column 0 is paper 19.
    assert ranked[0].related == ["Corpus Paper 19", "Corpus Paper 18", "Corpus Paper 17"]


def test_priority_papers_count_more():
    day = datetime(2026, 1, 1)
    corpus = [CorpusPaper(t, "", day, [], priority=t == "thesis") for t in ("thesis", "other")]
    reranker = StubReranker(np.array([[0.0, 0.8], [0.8, 0.0]]))
    assert [p.title for p in reranker.rerank(_papers(2), corpus)] == ["P1", "P0"]


def test_default_priority_path_matches_thesis_collections(config):
    executor = Executor.__new__(Executor)
    executor.priority_path_patterns = list(config.zotero.priority_path)
    paths = ["Projects/PhD Thesis/Waves/Deep", "Projects/PhD Thesis", "Thesis", "Projects/Master Project", "Archive"]
    corpus = [CorpusPaper(p, "", datetime(2026, 1, 1), [p]) for p in paths]
    executor.mark_priority(corpus)
    assert [c.priority for c in corpus] == [True, True, True, False, False]


def test_email_shows_reason_and_escaped_titles_of_others():
    top = make_sample_paper(score=3.0, relevance=9.0, reason="Ro<1 regime", tldr="ok")
    html = render_email([top], [make_sample_paper(title="Flow at Re<Rec")])
    assert "Ro&lt;1 regime" in html
    assert "Flow at Re&lt;Rec" in html
    assert "</strong> 9.0" in html
    assert "Also new (1)" in html


def test_email_without_highlights_still_lists_papers():
    html = render_email([], [make_sample_paper(title="Only listed")])
    assert "No close match" in html and "Only listed" in html


def test_email_shows_both_tldr_lines_and_gist():
    top = make_sample_paper(score=3.0, tldr="研究 inertial waves 的反射。\n\nStudies inertial wave reflection.")
    html = render_email([top], [make_sample_paper(title="Listed", gist="湍流 <LES>")])
    assert "研究 inertial waves 的反射。<br>" in html
    assert ">Studies inertial wave reflection.</span>" in html
    assert "湍流 &lt;LES&gt;" in html


def test_tldr_prompt_asks_for_second_language_only_when_set(monkeypatch):
    from zotero_arxiv_daily import protocol

    prompts = []
    monkeypatch.setattr(protocol, "_request_llm", lambda c, p, m: prompts.append(m[1]["content"]) or "ok")
    monkeypatch.setattr(
        protocol.tiktoken, "encoding_for_model",
        lambda _: type("E", (), {"encode": lambda self, s: s, "decode": lambda self, t: t})(),
    )
    paper = make_sample_paper()
    paper.generate_tldr(None, {"language": "Chinese", "second_language": "English"})
    paper.generate_tldr(None, {"language": "Chinese", "second_language": None})
    assert "in Chinese" in prompts[0] and "in English in at most" in prompts[0]
    assert "in Chinese" in prompts[1] and "new line" not in prompts[1]


def test_test_run_always_shows_highlights(config, monkeypatch):
    config.executor.debug = True
    _stub_llm(monkeypatch, {"P0": 1, "P1": 4})
    top, others = selection.select_papers(None, config, _papers(2), make_sample_corpus())
    assert [p.title for p in top] == ["P1", "P0"]
    assert others == []
