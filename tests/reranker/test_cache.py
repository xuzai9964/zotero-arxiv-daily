"""Tests for the on-disk library embedding cache."""

import numpy as np
import pytest

from zotero_arxiv_daily.reranker.cache import encode_with_cache


@pytest.fixture()
def encoder():
    calls = []

    def encode(texts):
        calls.append(list(texts))
        return np.array([[len(t), ord(t[0])] for t in texts], dtype=np.float32)

    encode.calls = calls
    return encode


def test_only_new_texts_are_encoded_and_order_is_kept(tmp_path, encoder):
    encode_with_cache(["aa", "b"], encoder, str(tmp_path), {"model": "m"})
    out = encode_with_cache(["ccc", "b", "aa", "ccc"], encoder, str(tmp_path), {"model": "m"})
    assert encoder.calls == [["aa", "b"], ["ccc"]]
    assert out.tolist() == [[3, 99], [1, 98], [2, 97], [3, 99]]


def test_changed_settings_are_not_mixed(tmp_path, encoder):
    encode_with_cache(["aa"], encoder, str(tmp_path), {"model": "m"})
    encode_with_cache(["aa"], encoder, str(tmp_path), {"model": "other"})
    assert len(encoder.calls) == 2


def test_removed_texts_are_dropped(tmp_path, encoder):
    encode_with_cache(["aa", "b"], encoder, str(tmp_path), {})
    encode_with_cache(["b"], encoder, str(tmp_path), {})
    with np.load(tmp_path / "library_embeddings.npz") as data:
        assert len(data["keys"]) == 1
    assert len(encoder.calls) == 1


def test_broken_cache_is_rebuilt(tmp_path, encoder):
    (tmp_path / "library_embeddings.npz").write_bytes(b"broken")
    assert encode_with_cache(["aa"], encoder, str(tmp_path), {}).tolist() == [[2, 97]]
    encode_with_cache(["aa"], encoder, str(tmp_path), {})
    assert len(encoder.calls) == 1


def test_no_cache_dir_always_encodes(encoder):
    encode_with_cache(["aa"], encoder, None, {})
    encode_with_cache(["aa"], encoder, None, {})
    assert len(encoder.calls) == 2
