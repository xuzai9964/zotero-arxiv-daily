"""On-disk cache of library embeddings, so that each run only embeds new or edited papers.

Only hashes and vectors are stored, never the text.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
from loguru import logger


def _load(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    try:
        with np.load(path, allow_pickle=False) as data:
            return dict(zip(data["keys"].tolist(), data["vectors"], strict=True))
    except Exception as e:
        logger.warning(f"Ignoring unreadable embedding cache: {type(e).__name__}")
        return {}


def _save(path: Path, keys: list[str], vectors: np.ndarray) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        np.savez(temp, keys=np.array(keys), vectors=vectors)
        os.replace(temp, path)  # atomic, so an interrupted run cannot leave a broken cache
    except OSError as e:
        logger.warning(f"Could not save the embedding cache: {type(e).__name__}")


def encode_with_cache(
    texts: list[str], encode: Callable[[list[str]], Any], cache_dir: str | None, settings: dict
) -> np.ndarray:
    """Return embeddings for *texts*, calling *encode* only for texts not cached under the same *settings*.

    The cache is rewritten to hold exactly *texts*, so removed papers do not pile up.
    """
    if not cache_dir:
        return np.asarray(encode(texts))
    prefix = json.dumps(settings, sort_keys=True)
    keys = [hashlib.sha256(f"{prefix}\0{text}".encode()).hexdigest() for text in texts]
    path = Path(cache_dir).expanduser() / "library_embeddings.npz"
    cached = _load(path)
    # dict, because two papers can share an abstract
    missing = {key: text for key, text in zip(keys, texts) if key not in cached}
    logger.info(f"Embedding {len(missing)} library papers, reusing {len(set(keys)) - len(missing)} from cache")
    if missing:
        cached.update(zip(missing, np.asarray(encode(list(missing.values()))), strict=True))
    if missing or len(cached) > len(set(keys)):
        unique = list(dict.fromkeys(keys))
        _save(path, unique, np.stack([cached[k] for k in unique]))
    return np.stack([cached[k] for k in keys])
