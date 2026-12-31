"""Tests for LocalReranker — requires sentence-transformers, marked slow."""

import numpy as np
import pytest

from zotero_arxiv_daily.reranker.local import LocalReranker


@pytest.mark.slow
def test_local_reranker(config, tmp_path):
    config.reranker.local.cache_dir = str(tmp_path)
    reranker = LocalReranker(config)
    score = reranker.get_similarity_score(["hello", "world"], ["ping"])
    assert score.shape == (2, 1)
    # A second run reads the library embedding from the cache and must score the same.
    assert (tmp_path / "library_embeddings.npz").exists()
    np.testing.assert_allclose(reranker.get_similarity_score(["hello", "world"], ["ping"]), score, rtol=1e-5)
