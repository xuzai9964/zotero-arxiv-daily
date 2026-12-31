from abc import ABC, abstractmethod
from omegaconf import DictConfig
from ..protocol import Paper, CorpusPaper
import numpy as np
from typing import Type
class BaseReranker(ABC):
    def __init__(self, config:DictConfig):
        self.config = config

    def rerank(self, candidates:list[Paper], corpus:list[CorpusPaper]) -> list[Paper]:
        corpus = sorted(corpus,key=lambda x: x.added_date,reverse=True)
        weights = self._corpus_weights(corpus)
        sim = self.get_similarity_score([c.abstract for c in candidates], [c.abstract for c in corpus])
        assert sim.shape == (len(candidates), len(corpus))
        # Average only the closest library papers, so one strong match is not diluted by unrelated topics.
        weighted = sim * weights
        top_k = min(self._selection("top_k", 5), len(corpus))
        nearest = np.argsort(-weighted, axis=1)[:, :top_k]
        scores = np.take_along_axis(weighted, nearest, axis=1).mean(axis=1) * 10 # [n_candidate]
        for s,c,idx in zip(scores,candidates,nearest):
            c.score = s
            c.related = [
                corpus[i].title + (f" (by {corpus[i].followed})" if corpus[i].followed else "") for i in idx[:3]
            ]
        candidates = sorted(candidates,key=lambda x: x.score,reverse=True)
        return candidates
    
    def _selection(self, key:str, default):
        return default if self.config is None else self.config.selection.get(key, default)

    def _corpus_weights(self, corpus:list[CorpusPaper]) -> np.ndarray:
        """Weight library papers in (0, 1]: recent and priority papers count more. Expects newest first."""
        half_life = self._selection("recency_half_life_days", 180)
        floor = self._selection("recency_floor", 0.8)
        other = self._selection("non_priority_weight", 0.85)
        age = np.array([(corpus[0].added_date - c.added_date).total_seconds() / 86400 for c in corpus])
        # Without any priority paper the factor would only rescale every score.
        has_priority = any(c.priority for c in corpus)
        priority = np.array([1.0 if c.priority or not has_priority else other for c in corpus])
        # Papers of followed researchers have their own weight instead of the library's.
        followed = 0.8 if self.config is None else self.config.researchers.weight
        priority = np.where([c.followed is not None for c in corpus], followed, priority)
        return (floor + (1 - floor) * 0.5 ** (age / half_life)) * priority

    @abstractmethod
    def get_similarity_score(self, s1:list[str], s2:list[str]) -> np.ndarray:
        raise NotImplementedError

registered_rerankers = {}

def register_reranker(name:str):
    def decorator(cls):
        registered_rerankers[name] = cls
        return cls
    return decorator

def get_reranker_cls(name:str) -> Type[BaseReranker]:
    if name not in registered_rerankers:
        raise ValueError(f"Reranker {name} not found")
    return registered_rerankers[name]