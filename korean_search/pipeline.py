"""SBERT search/MLP pipelines and independent KLUE notebook experiments."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .embedder import EmbeddingConfig, SBERTEmbedder
from .indexer import FaissIndexer


def read_reviews(
    path: Path, text_column: str = "reviews", id_column: str = "id",
) -> pd.DataFrame:
    """Read UTF-8 CSV, preserving text, empty strings, and identifier zeroes."""
    frame = pd.read_csv(
        Path(path).expanduser(), encoding="utf-8-sig", keep_default_na=False,
        dtype={text_column: str, id_column: str},
    )
    review_texts(frame, text_column)
    return frame


def review_texts(frame: pd.DataFrame, column: str = "reviews") -> list[str]:
    """Validate a review column without modifying its contents."""
    if column not in frame:
        raise ValueError(f"Missing review column: {column}")
    texts = frame[column].tolist()
    if any(not isinstance(text, str) for text in texts):
        raise ValueError("Every review must be a string.")
    return texts


def _targets(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame:
        raise ValueError(f"Missing target column: {column}")
    values = pd.to_numeric(frame[column], errors="raise").to_numpy()
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError("Targets must be finite integers.")
    return values.astype(np.int64)


def _new_directory(path: Path) -> Path:
    path = Path(path).expanduser().resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Choose a new or empty artifact directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _manifest(path: Path, kind: str) -> dict[str, Any]:
    value = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if value.get("version") != 1 or value.get("kind") != kind:
        raise ValueError(f"Expected a version-1 {kind} artifact.")
    return value


def _load_embedder(
    path: Path, metadata: dict[str, Any], device: str | None,
) -> SBERTEmbedder:
    if not (path / "sbert").is_dir():
        raise FileNotFoundError(f"Missing encoder snapshot: {path / 'sbert'}")
    config = EmbeddingConfig(**metadata["embedding"])
    return SBERTEmbedder(replace(config, model_name=str(path / "sbert"), device=device))


def write_predictions(
    frame: pd.DataFrame, predictions: Sequence[int], output: Path,
    template: Path | None = None, id_column: str = "id", target_column: str = "target",
) -> pd.DataFrame:
    """Write predictions in input order, optionally using a submission template.

    Args:
        frame: Input reviews in prediction order.
        predictions: One label per input row.
        output: Destination CSV path.
        template: Optional sample submission; IDs must match in the same order.
        id_column: Identifier column to copy or validate.
        target_column: Output prediction column.

    Returns:
        The exact frame written to disk.
    """
    values = np.asarray(predictions)
    if values.ndim != 1 or len(values) != len(frame):
        raise ValueError("Prediction count must match the number of input rows.")
    if template is None:
        result = frame[[id_column]].copy() if id_column in frame else pd.DataFrame(index=frame.index)
    else:
        result = pd.read_csv(
            Path(template).expanduser(), encoding="utf-8-sig", keep_default_na=False,
            dtype={id_column: str},
        )
        if len(result) != len(frame):
            raise ValueError("Submission template and input row counts differ.")
        if id_column not in frame or id_column not in result:
            raise ValueError("Input and submission template must both contain IDs.")
        if result[id_column].astype(str).tolist() != frame[id_column].astype(str).tolist():
            raise ValueError("Submission template IDs differ from input order.")
    result[target_column] = values
    output = Path(output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result


class SearchPipeline:
    """Persist the encoder, FAISS index, and matching corpus as one artifact."""

    def __init__(
        self, embedder: SBERTEmbedder, indexer: FaissIndexer, corpus: pd.DataFrame,
        text_column: str = "reviews", target_column: str = "target", id_column: str = "id",
    ) -> None:
        if len(corpus) != indexer.size or embedder.dimension != indexer.dimension:
            raise ValueError("Encoder, index, and corpus dimensions do not match.")
        self.embedder, self.indexer = embedder, indexer
        self.corpus = corpus.reset_index(drop=True).copy()
        self.text_column, self.target_column, self.id_column = text_column, target_column, id_column
        review_texts(self.corpus, text_column)

    @classmethod
    def build(
        cls, frame: pd.DataFrame, output_dir: Path,
        embedding: EmbeddingConfig = EmbeddingConfig(),
        text_column: str = "reviews", target_column: str = "target", id_column: str = "id",
    ) -> SearchPipeline:
        """Encode reviews and save a flat inner-product index; no model fitting.

        Args:
            frame: Corpus; targets are optional for search and required for kNN.
            output_dir: New or empty artifact directory.
            embedding: Encoder settings matching notebook 02 by default.
            text_column: Corpus text column.
            target_column: Neighbor label column.
            id_column: External identifier column, distinct from FAISS row IDs.

        Returns:
            A ready-to-use search and kNN classification pipeline.
        """
        texts = review_texts(frame, text_column)
        if not texts:
            raise ValueError("The corpus cannot be empty.")
        if target_column in frame:
            _targets(frame, target_column)
        output_dir = _new_directory(output_dir)
        embedder = SBERTEmbedder(embedding)
        vectors = embedder.encode(texts)
        indexer = FaissIndexer(vectors.shape[1])
        indexer.build(vectors)
        pipeline = cls(embedder, indexer, frame, text_column, target_column, id_column)
        embedder.save(output_dir / "sbert")
        indexer.save(output_dir / "index.faiss")
        pipeline.corpus.to_json(output_dir / "corpus.json", orient="table", index=False, force_ascii=False)
        _write_json(output_dir / "manifest.json", {
            "version": 1, "kind": "search", "embedding": asdict(embedding),
            "text_column": text_column, "target_column": target_column, "id_column": id_column,
        })
        return pipeline

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> SearchPipeline:
        """Load the exact saved encoder and corpus; device may change at runtime."""
        path = Path(path).expanduser().resolve()
        metadata = _manifest(path, "search")
        corpus = pd.read_json(path / "corpus.json", orient="table")
        return cls(
            _load_embedder(path, metadata, device), FaissIndexer.load(path / "index.faiss"),
            corpus, metadata["text_column"], metadata["target_column"], metadata["id_column"],
        )

    def search(self, query: str, k: int = 20) -> pd.DataFrame:
        """Return ranked reviews with raw inner products, not cosine scores."""
        scores, ids = self.indexer.search(self.embedder.encode([query]), k)
        neighbors = self.corpus.iloc[ids[0]]
        result = pd.DataFrame({
            "rank": np.arange(1, len(neighbors) + 1), "row_position": ids[0],
            "score": scores[0], "text": neighbors[self.text_column].tolist(),
        })
        if self.id_column in neighbors:
            result["source_id"] = neighbors[self.id_column].tolist()
        if self.target_column in neighbors:
            result["target"] = neighbors[self.target_column].tolist()
        return result

    def predict(self, texts: Sequence[str], k: int = 50) -> np.ndarray:
        """Apply notebook 02's unweighted majority vote over k neighbors."""
        return self.indexer.predict(
            self.embedder.encode(texts), _targets(self.corpus, self.target_column), k,
        )


@dataclass(frozen=True)
class MLPConfig:
    """Notebook 01 defaults for the classifier above frozen SBERT features."""

    epochs: int = 100
    batch_size: int = 128
    learning_rate: float = 1e-4
    validation_split: float = 0.05
    seed: int = 1234

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or not 0 < self.validation_split < 1:
            raise ValueError("Require positive epochs/batch_size and 0 < validation_split < 1.")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")


class MLPPipeline:
    """Notebook 01's dense classifier over SBERT plus two unscaled lengths."""

    def __init__(self, embedder: SBERTEmbedder, model: Any, classes: np.ndarray) -> None:
        self.embedder, self.model, self.classes = embedder, model, classes

    @classmethod
    def train(
        cls, frame: pd.DataFrame, output_dir: Path,
        embedding: EmbeddingConfig = EmbeddingConfig(), config: MLPConfig = MLPConfig(),
        text_column: str = "reviews", target_column: str = "target",
    ) -> MLPPipeline:
        """Train the original MLP and save it with its encoder and label order.

        Args:
            frame: Training reviews and original integer labels.
            output_dir: New or empty artifact directory.
            embedding: Frozen encoder settings.
            config: MLP training settings.
            text_column: Review column name.
            target_column: Rating column name.

        Returns:
            The trained pipeline. Sorted labels reproduce OneHotEncoder order.
        """
        texts = review_texts(frame, text_column)
        labels = _targets(frame, target_column)
        if not 0 < int(len(texts) * (1 - config.validation_split)) < len(texts):
            raise ValueError("MLP requires nonempty training and validation splits.")
        output_dir = _new_directory(output_dir)
        embedder = SBERTEmbedder(embedding)
        features = embedder.classification_features(texts)
        classes, encoded = np.unique(labels, return_inverse=True)
        targets = np.eye(len(classes), dtype=np.float32)[encoded]

        import tensorflow as tf

        tf.keras.utils.set_random_seed(config.seed)
        model = tf.keras.Sequential([
            tf.keras.Input(shape=(features.shape[1],)),
            tf.keras.layers.Dense(2048, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(len(classes), activation="softmax"),
        ])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=config.learning_rate, beta_1=0.9, beta_2=0.999,
                epsilon=1e-7, amsgrad=False,
            ),
            loss="categorical_crossentropy", metrics=["accuracy"],
        )
        history = model.fit(
            features, targets, epochs=config.epochs, batch_size=config.batch_size,
            validation_split=config.validation_split, shuffle=True,
        )
        embedder.save(output_dir / "sbert")
        model.save(str(output_dir / "classifier.keras"))
        _write_json(output_dir / "manifest.json", {
            "version": 1, "kind": "mlp", "embedding": asdict(embedding),
            "classes": classes.tolist(), "training": asdict(config),
            "text_column": text_column, "target_column": target_column,
        })
        _write_json(output_dir / "history.json", {
            name: [float(value) for value in values] for name, values in history.history.items()
        })
        return cls(embedder, model, classes)

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> MLPPipeline:
        """Reload classifier weights and the exact class-index mapping."""
        import tensorflow as tf

        path = Path(path).expanduser().resolve()
        metadata = _manifest(path, "mlp")
        return cls(
            _load_embedder(path, metadata, device),
            tf.keras.models.load_model(str(path / "classifier.keras"), compile=False),
            np.asarray(metadata["classes"], dtype=np.int64),
        )

    def predict(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        """Return original ratings; [1, 2, 4, 5] reproduce the notebook mapping."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        features = self.embedder.classification_features(texts)
        if len(features) == 0:
            return np.empty(0, dtype=np.int64)
        probabilities = self.model.predict(features, batch_size=batch_size, verbose=0)
        return self.classes[np.argmax(probabilities, axis=1)]


@dataclass(frozen=True)
class TransformerConfig:
    """Configure notebook 03–06 training, including their effective defaults."""

    task: str = "sentiment"
    model_name: str = "klue/roberta-large"
    device: str | None = None
    batch_size: int | None = None
    epochs: int | None = None
    learning_rate: float = 5e-5
    validation_split: float = 0.1
    patience: int = 3
    seed: int = 1234
    num_labels: int | None = None
    initial_epochs: int | None = None

    def __post_init__(self) -> None:
        """Reject invalid settings before loading model weights."""
        if self.task not in {"direct", "sentiment", "positive", "negative"}:
            raise ValueError(f"Unknown classification task: {self.task}")
        for name in ("batch_size", "epochs", "num_labels"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.initial_epochs is not None and self.initial_epochs < 0:
            raise ValueError("initial_epochs cannot be negative.")
        if not 0 < self.validation_split < 1 or self.patience < 1:
            raise ValueError("Require 0 < validation_split < 1 and patience >= 1.")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")


def prepare_transformer_labels(
    frame: pd.DataFrame,
    task: str,
    text_column: str = "reviews",
    target_column: str = "target",
) -> pd.DataFrame:
    """Apply the notebooks' label rules without changing review text.

    Args:
        frame: Training rows containing text and integer labels.
        task: One of direct, sentiment, positive, or negative.
        text_column: Review column name.
        target_column: Original rating column name.

    Returns:
        A frame with standardized ``text`` and ``labels`` columns.
    """
    if task not in {"direct", "sentiment", "positive", "negative"}:
        raise ValueError(f"Unknown classification task: {task}")
    if text_column not in frame or target_column not in frame:
        raise ValueError("Training data must contain text and target columns.")
    texts = frame[text_column].tolist()
    if not all(isinstance(text, str) for text in texts):
        raise ValueError("Every review must be a string; missing text is not filled.")
    values = pd.to_numeric(frame[target_column], errors="raise").to_numpy()
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError("Targets must be finite integers.")
    labels = values.astype(np.int64)
    keep = np.ones(len(labels), dtype=bool)
    if task == "sentiment":
        labels = (labels >= 3).astype(np.int64)
    elif task == "positive":
        keep = labels >= 3
        labels = (labels != 4).astype(np.int64)
    elif task == "negative":
        keep = np.isin(labels, [1, 2])
        labels = np.where(labels == 1, 0, 1)
    elif (labels < 0).any():
        raise ValueError("Direct classifier targets must be nonnegative.")
    return pd.DataFrame({"text": texts, "labels": labels}).loc[keep].reset_index(drop=True)


class TransformerClassifier:
    """Train and use the independent KLUE classifiers from notebooks 03–07."""

    @staticmethod
    def train(
        frame: pd.DataFrame,
        output_dir: Path,
        config: TransformerConfig,
        text_column: str = "reviews",
        target_column: str = "target",
    ) -> list[dict[str, Any]]:
        """Train, evaluate without weight updates, and save the final weights.

        Args:
            frame: Raw training rows.
            output_dir: Directory for model, tokenizer, and training history.
            config: Task, optimizer, split, and training settings.
            text_column: Review column name.
            target_column: Original rating column name.

        Returns:
            Epoch records for the initial phase and main training phase.

        Notes:
            Direct defaults to max(label)+1, fixing notebook 03's invalid
            two-logit head for ratings 1, 2, 4, 5. Positive keeps five logits.
            Sentiment runs its original 5-epoch phase, then a fresh optimizer
            for up to 10 epochs. Early stopping retains the final weights.
        """
        data = prepare_transformer_labels(frame, config.task, text_column, target_column)
        if len(data) < 2 or int(np.ceil(len(data) * config.validation_split)) >= len(data):
            raise ValueError("The task needs nonempty training and validation splits.")
        batch_size = config.batch_size if config.batch_size is not None else (
            16 if config.task == "direct" else 32
        )
        epochs = config.epochs if config.epochs is not None else (
            3 if config.task == "direct" else 10
        )
        initial_epochs = config.initial_epochs if config.initial_epochs is not None else (
            5 if config.task == "sentiment" else 0
        )
        num_labels = config.num_labels if config.num_labels is not None else (
            max(2, int(data["labels"].max()) + 1) if config.task == "direct"
            else 5 if config.task == "positive" else 2
        )
        if num_labels < 2 or int(data["labels"].max()) >= num_labels:
            raise ValueError("num_labels must exceed every target and be at least 2.")

        output_dir = _new_directory(output_dir)

        import torch
        from datasets import Dataset
        from torch.utils.data import DataLoader
        from transformers import (
            AutoModelForSequenceClassification, AutoTokenizer,
            DataCollatorWithPadding, get_scheduler,
        )
        from transformers.optimization import AdamW

        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
        device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        splits = Dataset.from_pandas(data, preserve_index=False).train_test_split(
            test_size=config.validation_split, seed=config.seed
        )
        tokenized = splits.map(
            lambda batch: tokenizer(batch["text"], truncation=True),
            batched=True, remove_columns=["text"],
        )
        tokenized.set_format("torch")
        collator = DataCollatorWithPadding(tokenizer=tokenizer)
        loaders = {
            name: DataLoader(rows, shuffle=True, batch_size=batch_size, collate_fn=collator)
            for name, rows in tokenized.items()
        }
        model = AutoModelForSequenceClassification.from_pretrained(
            config.model_name, num_labels=num_labels
        ).to(device)
        history: list[dict[str, Any]] = []
        for phase, phase_epochs in (("initial", initial_epochs), ("main", epochs)):
            if phase_epochs == 0:
                continue
            # Preserve the historical Transformers AdamW update and epsilon.
            optimizer = AdamW(
                model.parameters(), lr=config.learning_rate, betas=(0.9, 0.999),
                eps=1e-6, weight_decay=0.0, correct_bias=True,
                no_deprecation_warning=True,
            )
            scheduler = get_scheduler(
                "linear", optimizer=optimizer, num_warmup_steps=0,
                num_training_steps=phase_epochs * len(loaders["train"]),
            )
            best_loss, bad_epochs = float("inf"), 0
            optimizer.zero_grad()
            for epoch in range(phase_epochs):
                model.train()
                train_losses: list[float] = []
                for batch in loaders["train"]:
                    batch = {key: value.to(device) for key, value in batch.items()}
                    loss = model(**batch).loss
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    train_losses.append(float(loss.item()))

                model.eval()
                valid_losses: list[float] = []
                correct, count = 0, 0
                with torch.no_grad():
                    for batch in loaders["test"]:
                        batch = {key: value.to(device) for key, value in batch.items()}
                        outputs = model(**batch)
                        valid_losses.append(float(outputs.loss.item()))
                        correct += int((outputs.logits.argmax(-1) == batch["labels"]).sum().item())
                        count += int(batch["labels"].numel())
                valid_loss = float(np.mean(valid_losses))
                record = {
                    "phase": phase, "epoch": epoch + 1,
                    "train_loss": float(np.mean(train_losses)),
                    "valid_loss": valid_loss, "valid_accuracy": correct / count,
                }
                if not np.isfinite(record["train_loss"]) or not np.isfinite(valid_loss):
                    raise ValueError("Non-finite loss encountered during training.")
                history.append(record)
                logging.getLogger(__name__).info("%s", record)
                if phase == "main" and config.task != "direct":
                    # The notebook treats equal loss as improvement (delta=0).
                    if valid_loss <= best_loss:
                        best_loss, bad_epochs = valid_loss, 0
                    else:
                        bad_epochs += 1
                    if bad_epochs >= config.patience:
                        break

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(output_dir))
        model.save_pretrained(str(output_dir))
        metadata = {
            "config": asdict(config), "resolved_batch_size": batch_size,
            "resolved_epochs": epochs, "resolved_initial_epochs": initial_epochs,
            "resolved_num_labels": num_labels, "history": history,
        }
        (output_dir / "training.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return history

    @staticmethod
    def predict(
        model_dir: Path,
        texts: Sequence[str],
        batch_size: int = 32,
        device: str | None = None,
    ) -> np.ndarray:
        """Load a saved classifier and return raw argmax indices in input order.

        Args:
            model_dir: Directory containing a saved model and tokenizer.
            texts: Unmodified reviews.
            batch_size: Number of reviews in each inference batch.
            device: Torch device; None selects CUDA when available.

        Returns:
            An int64 array, without converting head indices into ratings.
        """
        if isinstance(texts, str):
            raise TypeError("Pass a sequence of reviews, not a single string.")
        if batch_size <= 0 or not all(isinstance(text, str) for text in texts):
            raise ValueError("Require batch_size > 0 and string reviews.")
        if not len(texts):
            return np.empty(0, dtype=np.int64)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = Path(model_dir).expanduser().resolve()
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Missing model directory: {model_dir}")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
        model.eval()
        predictions: list[int] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = tokenizer(
                    list(texts[start:start + batch_size]), truncation=True,
                    padding=True, return_tensors="pt",
                ).to(device)
                predictions.extend(model(**batch).logits.argmax(-1).cpu().tolist())
        return np.asarray(predictions, dtype=np.int64)

    @staticmethod
    def predict_hierarchy(
        frame: pd.DataFrame,
        sentiment_dir: Path,
        positive_dir: Path,
        negative_dir: Path,
        text_column: str = "reviews",
        id_column: str = "id",
        batch_size: int = 32,
        device: str | None = None,
    ) -> pd.DataFrame:
        """Return notebook 07's three raw heads, including its ``native`` name.

        Args:
            frame: Test rows with identifiers and review text.
            sentiment_dir: Saved sentiment classifier.
            positive_dir: Saved positive classifier.
            negative_dir: Saved negative classifier.
            text_column: Review column name.
            id_column: Identifier column name.
            batch_size: Inference batch size.
            device: Torch device, or automatic selection.

        Returns:
            IDs plus sentimental, positive, and native columns. The source
            contains no rule that combines these heads into a final rating.
        """
        if text_column not in frame or id_column not in frame:
            raise ValueError("Test data must contain text and identifier columns.")
        result = frame[[id_column]].copy()
        texts = frame[text_column].tolist()
        for name, model_dir in (
            ("sentimental", sentiment_dir), ("positive", positive_dir),
            ("native", negative_dir),
        ):
            result[name] = TransformerClassifier.predict(model_dir, texts, batch_size, device)
        return result
