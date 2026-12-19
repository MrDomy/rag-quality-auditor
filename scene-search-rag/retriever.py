"""Поиск по смыслу, по словам или по объединённому рейтингу."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from corpus import Chunk

MODEL_NAME = "intfloat/multilingual-e5-small"
RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
METHODS = ("semantic", "lexical", "hybrid")
RRF_DEPTH = 100
RRF_CONSTANT = 60


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, chunks: list[Chunk], cache_dir: Path, method="semantic"):
        if method not in METHODS:
            raise ValueError(f"Неизвестный метод поиска: {method}")
        self.method = method
        self.chunks = chunks
        if method in ("semantic", "hybrid"):
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(MODEL_NAME)
            self.vectors = self._load_vectors(cache_dir)
        if method in ("lexical", "hybrid"):
            from lexical import BM25
            self.bm25 = BM25([chunk.text for chunk in chunks])

    def _load_vectors(self, cache_dir: Path) -> np.ndarray:
        passages = ["passage: " + chunk.text for chunk in self.chunks]
        digest = hashlib.sha256(MODEL_NAME.encode())
        for passage in passages:
            digest.update(b"\n" + passage.encode("utf-8"))
        path = cache_dir / f"{digest.hexdigest()}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False)

        vectors = self.model.encode(passages, normalize_embeddings=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache_dir, delete=False) as tmp:
            np.save(tmp, vectors, allow_pickle=False)
        Path(tmp.name).replace(path)
        return vectors

    def search(self, question: str, k: int = 5, method=None) -> list[SearchResult]:
        method = method or self.method
        if method not in METHODS or (self.method != "hybrid" and method != self.method):
            raise ValueError("Индекс для выбранного метода не загружен.")
        if not question.strip() or k < 1:
            raise ValueError("Нужны непустой запрос и положительное число результатов.")
        if method == "hybrid":
            semantic = self.search(question, RRF_DEPTH, "semantic")
            lexical = self.search(question, RRF_DEPTH, "lexical")
            return fuse(semantic, lexical)[:k]
        if method == "lexical":
            scores = self.bm25.scores(question)
        else:
            query = self.model.encode("query: " + question.strip(), normalize_embeddings=True)
            scores = self.vectors @ query
        indices = np.argsort(-scores, kind="stable")[:k]
        return [SearchResult(self.chunks[i], float(scores[i])) for i in indices
                if method != "lexical" or scores[i] > 0]


def fuse(semantic, lexical):
    """Reciprocal Rank Fusion. Чем выше место в списках, тем больше вклад."""
    scores = {}
    for ranking in (semantic, lexical):
        for rank, hit in enumerate(ranking[:RRF_DEPTH], 1):
            scores[hit.chunk] = scores.get(hit.chunk, 0.0) + 1 / (RRF_CONSTANT + rank)
    return [SearchResult(chunk, scores[chunk])
            for chunk in sorted(scores, key=scores.get, reverse=True)]


class Reranker:
    def __init__(self):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(RERANKER)

    def rerank(self, question, candidates, k=5):
        if not candidates:
            return []
        pairs = [(question.strip(), hit.chunk.text) for hit in candidates]
        scores = self.model.predict(pairs, batch_size=8, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores).reshape(-1), kind="stable")
        return [SearchResult(candidates[i].chunk, float(scores[i])) for i in order[:k]]
