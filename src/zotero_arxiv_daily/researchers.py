"""Follow other researchers (for example advisors) through their recent papers on OpenAlex.

Google Scholar has no API and blocks automated reading, so profiles are read from OpenAlex, which
covers journal papers, conference papers, preprints and theses and needs no key at this volume.

Workflow logs can be public, so nothing here logs names, profile IDs or paper titles.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from time import sleep
from typing import Any

import requests
from loguru import logger
from omegaconf import DictConfig

from .protocol import CorpusPaper

API_URL = "https://api.openalex.org"
PAPER_TYPES = "article|preprint|review|book-chapter|dissertation"
ATTEMPTS = 3
RETRY_SECONDS = 5
_OPENALEX_ID = re.compile(r"\bA\d{6,}\b", re.IGNORECASE)
_ORCID = re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b", re.IGNORECASE)


@dataclass
class Researcher:
    name: str
    papers: list[CorpusPaper] = field(default_factory=list)  # newest first; abstract may be empty


def _name_tokens(name: str) -> list[str]:
    plain = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c))
    return re.findall(r"\w+", plain.casefold())


def same_person(a: str, b: str) -> bool:
    """Compare two names, ignoring accents and allowing the first name to be an initial."""
    x, y = _name_tokens(a), _name_tokens(b)
    if len(x) < 2 or len(y) < 2 or x[1:] != y[1:]:
        return x == y and bool(x)
    return x[0] == y[0] or (min(len(x[0]), len(y[0])) == 1 and x[0][0] == y[0][0])


def _title_key(title: str) -> str:
    return " ".join(_name_tokens(title))


def _get(path: str, params: dict[str, Any]) -> dict[str, Any]:
    for attempt in range(ATTEMPTS):
        try:
            response = requests.get(f"{API_URL}/{path}", params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == ATTEMPTS - 1:
                raise
            sleep(RETRY_SECONDS)


def _resolve(entry: str) -> tuple[str, str] | None:
    """Turn one listed entry into (OpenAlex author ID, display name)."""
    if match := _OPENALEX_ID.search(entry):
        author = _get(f"authors/{match.group(0).upper()}", {"select": "id,display_name"})
    elif match := _ORCID.search(entry):
        author = _get(f"authors/orcid:{match.group(0).upper()}", {"select": "id,display_name"})
    elif "://" in entry:
        return None  # e.g. a Google Scholar link, which cannot be read automatically
    else:
        found = _get("authors", {"search": entry, "select": "id,display_name,works_count", "per_page": 25})
        matches = [a for a in found["results"] if same_person(entry, a["display_name"])]
        if not matches:
            return None
        author = max(matches, key=lambda a: a["works_count"])
    return author["id"].rsplit("/", 1)[-1], author["display_name"]


def _abstract(inverted_index: dict[str, list[int]] | None) -> str:
    words = [(i, word) for word, positions in (inverted_index or {}).items() for i in positions]
    return " ".join(word for _, word in sorted(words))


def _recent_papers(author_id: str, lookback_days: int, max_papers: int) -> list[CorpusPaper]:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    works = _get(
        "works",
        {
            # Leaves out datasets, forewords, errata and the like.
            "filter": f"author.id:{author_id},type:{PAPER_TYPES},"
            f"from_publication_date:{now - timedelta(days=lookback_days):%Y-%m-%d}",
            "sort": "publication_date:desc",
            "select": "display_name,publication_date,abstract_inverted_index",
            "per_page": 100,
        },
    )["results"]
    papers: dict[str, CorpusPaper] = {}
    for work in works:
        title = work["display_name"]
        if not title:
            continue
        paper = CorpusPaper(
            title=title,
            abstract=_abstract(work["abstract_inverted_index"]),
            # Journals can give an issue date in the future, which would count as extra recent.
            added_date=min(datetime.strptime(work["publication_date"], "%Y-%m-%d"), now),
            paths=[],
        )
        # A preprint and its journal version share a title; keep the one that has an abstract.
        kept = papers.setdefault(_title_key(title), paper)
        if not kept.abstract:
            kept.abstract = paper.abstract
    return list(papers.values())[:max_papers]


def listed_researchers(collections: list[dict[str, Any]], collection_name: str | None) -> list[str]:
    """Read who to follow from Zotero: the names of the subcollections of *collection_name*."""
    if not collection_name:
        return []
    wanted = collection_name.strip().casefold()
    parents = {c["key"] for c in collections if c["data"]["name"].strip().casefold() == wanted}
    return [c["data"]["name"].strip() for c in collections if c["data"]["parentCollection"] in parents]


def fetch_researchers(entries: list[str], settings: DictConfig) -> list[Researcher]:
    """Load the followed researchers. One that cannot be loaded is skipped, so the email still goes out."""
    researchers = []
    for number, entry in enumerate(entries, start=1):
        try:
            resolved = _resolve(entry)
            if resolved is None:
                logger.warning(f"Followed researcher {number} was not found. Use a full name, ORCID or OpenAlex ID.")
                continue
            author_id, name = resolved
            papers = _recent_papers(author_id, settings.lookback_days, settings.max_papers)
        except Exception as e:
            logger.warning(f"Failed to load followed researcher {number}: {type(e).__name__}")
            continue
        for p in papers:
            p.followed = name
        logger.info(f"Followed researcher {number}: {len(papers)} recent papers")
        researchers.append(Researcher(name, papers))
    return researchers


def add_to_corpus(corpus: list[CorpusPaper], researchers: list[Researcher]) -> list[CorpusPaper]:
    """Return the library plus followed papers that have an abstract and are not in it already."""
    seen = {_title_key(c.title) for c in corpus}
    merged = list(corpus)
    for paper in (p for r in researchers for p in r.papers):
        key = _title_key(paper.title)
        if paper.abstract and key not in seen:
            seen.add(key)
            merged.append(paper)
    return merged
