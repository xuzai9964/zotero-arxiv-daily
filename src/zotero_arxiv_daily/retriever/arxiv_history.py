"""Remember which arXiv papers were emailed, and find papers that earlier runs missed.

The arXiv feed holds only the current day, and it changes at midnight US Eastern time. A job that
starts before midnight one day and after it the next sees one feed twice or skips one. So each run
also asks the arXiv API for the last days' submissions, and leaves out everything already emailed.
"""

import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import arxiv
from arxiv import Result as ArxivResult
from loguru import logger

# Papers usually appear within five days of submission, counting a long weekend.
ANNOUNCEMENT_LAG_DAYS = 5
MAX_LOOKBACK_DAYS = 14
MAX_RESULTS = 400
KEEP_DAYS = 60


def arxiv_id(url: str) -> str:
    """Return the arXiv ID in *url* without its version, so every version counts as one paper."""
    return re.sub(r"v\d+$", "", url.split("/abs/")[-1])


class ArxivHistory:
    def __init__(self, directory: str, categories: list[str], include_cross_list: bool):
        self.path = Path(directory).expanduser() / "arxiv_history.json"
        self.categories = categories
        self.include_cross_list = include_cross_list
        self.sent: dict[str, str] = {}  # arXiv ID -> day it was handled
        self.last_check: datetime | None = None  # None until the API answered once
        self._checked_at: datetime | None = None
        self._baseline: set[str] = set()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
            last_check = data["last_check"] and datetime.fromisoformat(data["last_check"])
            self.sent, self.last_check = dict(data["sent"]), last_check
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning(f"Ignoring unreadable arXiv history: {type(e).__name__}")

    def _recent_submissions(self, now: datetime) -> list[ArxivResult]:
        days = ANNOUNCEMENT_LAG_DAYS + ((now - self.last_check).days + 1 if self.last_check else 1)
        start = now - timedelta(days=min(days, MAX_LOOKBACK_DAYS))
        categories = " OR ".join(f"cat:{c}" for c in self.categories)
        search = arxiv.Search(
            query=f"({categories}) AND submittedDate:[{start:%Y%m%d%H%M} TO {now:%Y%m%d%H%M}]",
            max_results=MAX_RESULTS,
            sort_by=arxiv.SortCriterion.SubmittedDate,
        )
        # The API answers HTTP 429 when busy, so wait long between tries.
        results = list(arxiv.Client(page_size=100, delay_seconds=20, num_retries=5).results(search))
        return [r for r in results if self.include_cross_list or r.primary_category in self.categories]

    def select(self, feed_papers: list[ArxivResult]) -> list[ArxivResult]:
        """Return the papers not emailed yet: from today's feed, then from recent days."""
        now = datetime.now(timezone.utc)
        fresh = [p for p in feed_papers if arxiv_id(p.entry_id) not in self.sent]
        in_feed = {arxiv_id(p.entry_id) for p in feed_papers}
        missed = []
        try:
            recent = self._recent_submissions(now)
            self._checked_at = now
        except Exception as e:
            # The next run looks back further, so nothing is lost.
            logger.warning(f"Could not look for missed arXiv papers: {type(e).__name__}")
            recent = []
        others = {i: p for p in recent if (i := arxiv_id(p.entry_id)) not in in_feed and i not in self.sent}
        if self.last_check is None:
            # Nobody knows which of these were emailed before the history existed, so do not send them again.
            self._baseline = set(others)
        else:
            missed = list(others.values())
        logger.info(
            f"arXiv: {len(fresh)} new papers in the feed, {len(feed_papers) - len(fresh)} already sent, "
            f"{len(missed)} found from earlier days"
        )
        return fresh + missed

    def record(self, urls: list[str]) -> None:
        """Save *urls* as sent. Call it only once the email is out, so that a failed run is repeated."""
        now = datetime.now(timezone.utc)
        oldest = f"{now - timedelta(days=KEEP_DAYS):%Y-%m-%d}"
        sent = {i: day for i, day in self.sent.items() if day >= oldest}
        sent.update(dict.fromkeys(self._baseline | {arxiv_id(u) for u in urls}, f"{now:%Y-%m-%d}"))
        last_check = self._checked_at or self.last_check
        data = {"last_check": last_check and last_check.isoformat(), "sent": sent}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(f".{os.getpid()}.tmp")
            temp.write_text(json.dumps(data))
            os.replace(temp, self.path)
        except OSError as e:
            logger.warning(f"Could not save the arXiv history: {type(e).__name__}")
