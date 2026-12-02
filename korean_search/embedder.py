"""Frozen SBERT embeddings and the exact length features from notebook 01."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

DEFAULT_SBERT_MODEL = "jhgan/ko-sroberta-multitask"


def _texts(texts: Sequence[str]) -> list[str]:
    """Validate text without trimming, filling missing values, or coercion."""
    if isinstance(texts, str):
        raise TypeError("Pass a sequence of texts, not a single string.")
    result = list(texts)
    if any(not isinstance(text, str) for text in result):
        raise TypeError("Every text must be a string; missing values are invalid.")
    return result


def korean_jamo_length(text: str) -> int:
    """Reproduce the notebook's decomposition length, including blank finals.

    Args:
        text: Original review. Only this feature applies ``strip()``.

    Returns:
        Three per Hangul syllable, including syllables without a final consonant,
        and one per other character after stripping outer whitespace.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    return sum(3 if "가" <= char <= "힣" else 1 for char in text.strip())


def length_features(texts: Sequence[str]) -> np.ndarray:
    """Return unscaled ``[len(text), korean_jamo_length(text)]`` float32 rows."""
    rows = [(len(text), korean_jamo_length(text)) for text in _texts(texts)]
    return np.asarray(rows, dtype=np.float32).reshape(-1, 2)


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configure the pretrained encoder; no SBERT fine-tuning is performed."""

    model_name: str = DEFAULT_SBERT_MODEL
    device: str | None = None
    batch_size: int = 32
    n_slices: int = 10

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.n_slices < 1:
            raise ValueError("batch_size and n_slices must be positive.")


class SBERTEmbedder:
    """Encode reviews with the notebook model and no extra L2 normalization."""

    def __init__(self, config: EmbeddingConfig = EmbeddingConfig()) -> None:
        from sentence_transformers import SentenceTransformer

        self.config = config
        self.model = SentenceTransformer(config.model_name, device=config.device)
        dimension = self.model.get_sentence_embedding_dimension()
        if dimension is None or dimension < 1:
            raise ValueError("The encoder must expose a sentence embedding dimension.")
        self.dimension = int(dimension)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode every row, preserving order and the notebook's slice boundaries.

        Args:
            texts: Reviews; empty strings are valid and are not modified.

        Returns:
            A contiguous float32 matrix of shape ``(len(texts), dimension)``.
            Unlike the notebook, the final slice includes any remainder.
        """
        corpus = _texts(texts)
        if not corpus:
            return np.empty((0, self.dimension), dtype=np.float32)
        n_slices = min(self.config.n_slices, len(corpus))
        size = len(corpus) // n_slices
        chunks = []
        for part in range(n_slices):
            end = len(corpus) if part == n_slices - 1 else (part + 1) * size
            chunks.append(self.model.encode(
                corpus[part * size:end], batch_size=self.config.batch_size,
                convert_to_numpy=True, normalize_embeddings=False,
                show_progress_bar=False,
            ))
        result = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
        if result.shape != (len(corpus), self.dimension) or not np.isfinite(result).all():
            raise ValueError("Encoder returned an invalid embedding matrix.")
        return result

    def classification_features(self, texts: Sequence[str]) -> np.ndarray:
        """Append the two raw length features to SBERT vectors for the MLP only."""
        corpus = _texts(texts)
        return np.concatenate((self.encode(corpus), length_features(corpus)), axis=1)

    def save(self, path: Path) -> None:
        """Save the encoder snapshot to a caller-selected directory."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path))
