"""Tests for following researchers through OpenAlex. All names and papers are made up."""

import json

import numpy as np
import pytest
import requests
from loguru import logger

from tests.canned_responses import make_sample_corpus, make_sample_paper
from tests.reranker.test_base_reranker import StubReranker
from zotero_arxiv_daily import researchers, selection
from zotero_arxiv_daily.researchers import Researcher, add_to_corpus, fetch_researchers, same_person


def _work(title, date="2026-05-01", abstract="internal waves"):
    index = {w: [i] for i, w in enumerate(abstract.split())} if abstract else None
    return {"display_name": title, "publication_date": date, "abstract_inverted_index": index}


@pytest.fixture()
def openalex(monkeypatch):
    """Stub OpenAlex with two namesakes, and record the requests."""
    calls = []
    authors = [
        {"id": "https://openalex.org/A1000001", "display_name": "Zoé Le Test", "works_count": 3},
        {"id": "https://openalex.org/A1000002", "display_name": "Zoe Le Test", "works_count": 90},
        {"id": "https://openalex.org/A1000003", "display_name": "Zoe Other", "works_count": 500},
    ]
    works = [
        _work("Tides", "2999-01-01"),
        _work("Wave Beams", abstract=None),
        _work("Wave beams.", "2026-01-01", "beams of waves"),
    ]

    def fake(path, params):
        calls.append((path, params))
        if path == "authors":
            return {"results": authors}
        if path.startswith("authors/"):
            return authors[0]
        return {"results": works}

    monkeypatch.setattr(researchers, "_get", fake)
    return calls


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ("Zoé Le Test", "zoe le test", True),
        ("Z. Le Test", "Zoé Le Test", True),
        ("Zara Le Test", "Zoé Le Test", False),
        ("Zoé Test", "Zoé Le Test", False),
        ("Test", "Z. Test", False),
    ],
)
def test_same_person(a, b, expected):
    assert same_person(a, b) is expected


def test_name_picks_the_matching_profile_with_most_works(config, openalex):
    follow = ["Zoé Le Test"]
    [found] = fetch_researchers(follow, config.researchers)
    assert openalex[-1][1]["filter"].startswith("author.id:A1000002,")
    # The preprint and journal version are merged, and a future issue date is capped.
    assert [p.title for p in found.papers] == ["Tides", "Wave Beams"]
    assert found.papers[1].abstract == "beams of waves"
    assert found.papers[0].added_date.year < 2999
    assert found.papers[0].followed == "Zoe Le Test"


@pytest.mark.parametrize(
    "entry, path",
    [
        ("Zoé A1000001", "authors/A1000001"),
        ("https://openalex.org/a1000001", "authors/A1000001"),
        ("https://orcid.org/0000-0001-2345-678x", "authors/orcid:0000-0001-2345-678X"),
    ],
)
def test_ids_are_used_directly(config, openalex, entry, path):
    follow = [entry]
    assert len(fetch_researchers(follow, config.researchers)) == 1
    assert openalex[0][0] == path


def test_unreadable_entries_are_skipped_without_logging_them(config, openalex, monkeypatch):
    follow = ["Nobody Here", "https://scholar.google.com/citations?user=x", "Zoé Le Test"]
    logs = []
    sink = logger.add(logs.append)
    assert len(fetch_researchers(follow, config.researchers)) == 1

    def fail(path, params):
        raise requests.HTTPError("url with Zoé Le Test")

    monkeypatch.setattr(researchers, "_get", fail)
    assert fetch_researchers(follow, config.researchers) == []
    logger.remove(sink)
    text = "".join(logs)
    assert "researcher 1 was not found" in text and "researcher 2 was not found" in text
    assert "Zo" not in text and "Nobody" not in text and "Wave" not in text


def test_researchers_are_listed_as_zotero_subcollections(config):
    def collection(key, name, parent=False):
        return {"key": key, "data": {"name": name, "parentCollection": parent}}

    collections = [
        collection("a", "follow researchers "),
        collection("b", "Zoé Le Test", "a"),
        collection("c", "Thesis"),
        collection("d", "Waves", "c"),
    ]
    assert researchers.listed_researchers(collections, config.researchers.collection) == ["Zoé Le Test"]
    assert researchers.listed_researchers(collections[2:], config.researchers.collection) == []
    assert researchers.listed_researchers(collections, None) == []


def test_corpus_gets_followed_papers_once(config, openalex):
    follow = ["Zoé Le Test"]
    corpus = make_sample_corpus(2)
    corpus[0].title = "TIDES"
    merged = add_to_corpus(corpus, fetch_researchers(follow, config.researchers))
    assert [c.title for c in merged[2:]] == ["Wave Beams"]
    assert len(corpus) == 2


def test_followed_papers_guide_the_ranking(config, openalex):
    follow = ["Zoé Le Test"]
    config.selection.top_k = 1
    corpus = add_to_corpus(make_sample_corpus(1), fetch_researchers(follow, config.researchers))
    order = sorted(range(3), key=lambda i: corpus[i].added_date, reverse=True)
    sim = np.zeros((2, 3))
    sim[1, order.index(1)] = 0.9
    reranker = StubReranker(sim)
    reranker.config = config
    ranked = reranker.rerank([make_sample_paper(title="A"), make_sample_paper(title="B")], corpus)
    assert ranked[0].title == "B"
    assert ranked[0].related[0] == "Tides (by Zoe Le Test)"


def _judge(monkeypatch, score):
    prompts = []

    def fake(client, params, messages):
        prompts.append(messages)
        if "screen new papers" not in messages[0]["content"]:
            return "summary"
        count = messages[1]["content"].count("ID: ")
        return json.dumps([{"id": i, "score": score, "reason": "r"} for i in range(count)])

    monkeypatch.setattr(selection, "_request_llm", fake)
    return prompts


def test_new_paper_by_followed_researcher_is_always_highlighted(config, monkeypatch, openalex):
    follow = ["Zoé Le Test"]
    config.selection.judge_num = 1
    prompts = _judge(monkeypatch, 1)
    papers = [make_sample_paper(title="Other", authors=["A B"]), make_sample_paper(title="Theirs", authors=["Z. Le Test"])]
    top, others = selection.select_papers(None, config, papers, make_sample_corpus(), fetch_researchers(follow, config.researchers))
    assert [p.title for p in top] == ["Theirs"]
    assert [p.title for p in others] == ["Other"]
    system, user = (m["content"] for m in prompts[-1])
    assert "name that researcher" in system
    assert "Researchers they follow" in user and "Written by followed researcher: Zoe Le Test" in user


def test_prompt_is_unchanged_when_following_nobody(config, monkeypatch):
    prompts = _judge(monkeypatch, 8)
    selection.select_papers(None, config, [make_sample_paper()], make_sample_corpus())
    assert len(prompts) == 2
    assert "follow" not in prompts[-1][0]["content"]


def test_researcher_without_papers_needs_no_summary(monkeypatch):
    prompts = _judge(monkeypatch, 8)
    assert selection.summarize_followed(None, {}, [Researcher("Zoe Le Test")]) is None
    assert prompts == []


def test_papers_matching_only_followed_topics_are_limited(config, monkeypatch):
    def fake(client, params, messages):
        if "screen new papers" not in messages[0]["content"]:
            return "summary"
        return json.dumps([{"id": i, "score": 5 if i == 5 else 7, "followed": i < 5} for i in range(6)])

    monkeypatch.setattr(selection, "_request_llm", fake)
    papers = [make_sample_paper(title=f"P{i}", authors=["A B"]) for i in range(6)]
    papers[4].authors = ["Zoe Le Test"]
    top, others = selection.select_papers(None, config, papers, make_sample_corpus(), [Researcher("Zoe Le Test")])
    # The researcher's own paper is always kept, two topic matches fit, and the reader's own match stays.
    assert len(top) == 4
    assert {"P4", "P5"} <= {p.title for p in top}
    assert len(others) == 2
