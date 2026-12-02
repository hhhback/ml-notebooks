"""Exact inner-product FAISS search and the notebook's unweighted voting."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def majority_vote(values: Sequence[int]) -> int:
    """Return the notebook's mode, retaining its set-iteration tie behavior.

    Args:
        values: Neighbor labels, without distance weights.

    Returns:
        ``max(set(values), key=values.count)``. Ties have no added policy.
    """
    labels = list(values)
    if not labels:
        raise ValueError("Cannot vote without neighbors.")
    return int(max(set(labels), key=labels.count))


class FaissIndexer:
    """Wrap IndexIDMap(IndexFlatIP) using corpus row positions as vector IDs."""

    def __init__(self, dimension: int) -> None:
        import faiss

        if dimension < 1:
            raise ValueError("dimension must be positive.")
        self._faiss = faiss
        self._index = faiss.IndexIDMap(faiss.IndexFlatIP(dimension))

    @property
    def dimension(self) -> int:
        """Return the embedding width; the original SBERT produces 768."""
        return int(self._index.d)

    @property
    def size(self) -> int:
        """Return the number of indexed reviews."""
        return int(self._index.ntotal)

    def _matrix(self, values: np.ndarray) -> np.ndarray:
        matrix = np.ascontiguousarray(values, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != self.dimension:
            raise ValueError(f"Expected a matrix with {self.dimension} columns.")
        if not np.isfinite(matrix).all():
            raise ValueError("Vectors must contain only finite values.")
        return matrix

    def build(self, vectors: np.ndarray) -> None:
        """Replace the index with unnormalized vectors in corpus order.

        Args:
            vectors: SBERT embeddings only, without the MLP's length features.
        """
        matrix = self._matrix(vectors)
        if len(matrix) == 0:
            raise ValueError("Cannot build an index from an empty corpus.")
        self._index.reset()
        self._index.add_with_ids(matrix, np.arange(len(matrix), dtype=np.int64))

    def search(self, queries: np.ndarray, k: int = 50) -> tuple[np.ndarray, np.ndarray]:
        """Return descending inner products and corresponding corpus positions.

        Args:
            queries: A two-dimensional matrix with the indexed embedding width.
            k: Number of neighbors; capped at corpus size to avoid FAISS -1 IDs.

        Returns:
            Score and ID matrices, each with shape ``(len(queries), min(k, size))``.
        """
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer.")
        if self.size == 0:
            raise ValueError("Build or load a non-empty index before searching.")
        matrix = self._matrix(queries)
        count = min(int(k), self.size)
        if len(matrix) == 0:
            shape = (0, count)
            return np.empty(shape, np.float32), np.empty(shape, np.int64)
        scores, ids = self._index.search(matrix, count)
        if np.any(ids < 0) or np.any(ids >= self.size):
            raise ValueError("FAISS returned IDs outside the corpus row range.")
        return scores, ids

    def predict(
        self, queries: np.ndarray, labels: Sequence[int], k: int = 50,
    ) -> np.ndarray:
        """Classify each query by the original unweighted neighbor majority."""
        targets = np.asarray(labels)
        if targets.ndim != 1 or len(targets) != self.size:
            raise ValueError("One target is required for every indexed review.")
        if not np.issubdtype(targets.dtype, np.integer):
            raise TypeError("Targets must be integer labels.")
        _, ids = self.search(queries, k)
        return np.asarray(
            [majority_vote(row.tolist()) for row in targets[ids]], dtype=targets.dtype,
        )

    def save(self, path: Path) -> None:
        """Persist the CPU FAISS index at the requested file path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self._index, str(path))

    @classmethod
    def load(cls, path: Path) -> FaissIndexer:
        """Load an inner-product flat index and verify positional ID alignment."""
        import faiss

        index = faiss.read_index(str(path))
        if not isinstance(index, faiss.IndexIDMap):
            raise ValueError("Expected an IndexIDMap index.")
        inner = faiss.downcast_index(index.index)
        if not isinstance(inner, faiss.IndexFlat) or inner.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("Expected an inner-product flat index.")
        ids = faiss.vector_to_array(index.id_map)
        if not np.array_equal(ids, np.arange(index.ntotal, dtype=np.int64)):
            raise ValueError("Index IDs must match consecutive corpus row positions.")
        instance = cls(int(index.d))
        instance._index = index
        return instance
