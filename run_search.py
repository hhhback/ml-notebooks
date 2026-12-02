"""Command-line entry point for the seven Korean review notebooks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from korean_search.embedder import DEFAULT_SBERT_MODEL, EmbeddingConfig
from korean_search.pipeline import (
    MLPConfig, MLPPipeline, SearchPipeline, TransformerClassifier, TransformerConfig,
    read_reviews, review_texts, write_predictions,
)


def _path(value: str) -> Path:
    return Path(value).expanduser()


def build_parser() -> argparse.ArgumentParser:
    """Build explicit CLI commands for the independent notebook workflows."""
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--text-column", default="reviews")
    common.add_argument("--target-column", default="target")
    common.add_argument("--id-column", default="id")
    common.add_argument("--device", default=None, help="SBERT/KLUE device: cpu, cuda, cuda:0; default auto")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        return commands.add_parser(name, parents=[common], help=help_text)

    def artifact(p: argparse.ArgumentParser) -> None:
        p.add_argument("--artifact-dir", type=_path, required=True)

    def encoder(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default=DEFAULT_SBERT_MODEL)
        p.add_argument("--embedding-batch-size", type=int, default=32)
        p.add_argument("--n-slices", type=int, default=10)

    def test_input(p: argparse.ArgumentParser, template: bool = True) -> None:
        p.add_argument("--test-csv", type=_path, required=True)
        p.add_argument("--output", type=_path, required=True)
        if template:
            p.add_argument("--sample-submission", type=_path)

    def training(p: argparse.ArgumentParser, mlp: bool = False) -> None:
        p.add_argument("--train-csv", type=_path, required=True)
        p.add_argument("--epochs", type=int, default=100 if mlp else None)
        p.add_argument("--batch-size", type=int, default=128 if mlp else None)
        p.add_argument("--learning-rate", type=float, default=1e-4 if mlp else 5e-5)
        p.add_argument("--validation-split", type=float, default=0.05 if mlp else 0.1)
        p.add_argument("--seed", type=int, default=1234)

    p = command("build", "Build the SBERT + FAISS corpus index (notebook 02)")
    p.add_argument("--train-csv", type=_path, required=True)
    artifact(p)
    encoder(p)

    p = command("search", "Search a saved index with one Korean query")
    artifact(p)
    p.add_argument("--query", required=True)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--output", type=_path, help="Optional result JSON path")

    p = command("predict", "Classify reviews using kNN or a saved MLP")
    artifact(p)
    test_input(p)
    p.add_argument("--method", choices=["knn", "mlp"], default="knn")
    p.add_argument("--top-k", type=int, default=50, help="kNN neighbors")
    p.add_argument("--batch-size", type=int, default=128, help="MLP prediction batch size")

    p = command("train-mlp", "Train SBERT + length-feature MLP (notebook 01)")
    artifact(p)
    encoder(p)
    training(p, mlp=True)

    p = command("train-transformer", "Train a KLUE classifier (notebooks 03-06)")
    artifact(p)
    training(p)
    p.add_argument("--task", choices=["direct", "sentiment", "positive", "negative"], required=True)
    p.add_argument("--model", default="klue/roberta-large")
    p.add_argument("--num-labels", type=int)
    p.add_argument("--initial-epochs", type=int, help="Default: sentiment=5, others=0")
    p.add_argument("--patience", type=int, default=3)

    p = command("predict-transformer", "Return a KLUE head's raw argmax indices")
    test_input(p)
    p.add_argument("--model-dir", type=_path, required=True)
    p.add_argument("--batch-size", type=int, default=32)

    p = command("predict-heads", "Export sentimental/positive/native heads (notebook 07)")
    test_input(p, template=False)
    p.add_argument("--sentiment-dir", type=_path, required=True)
    p.add_argument("--positive-dir", type=_path, required=True)
    p.add_argument("--negative-dir", type=_path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    return parser


def _embedding(args: argparse.Namespace) -> EmbeddingConfig:
    return EmbeddingConfig(
        model_name=args.model, device=args.device,
        batch_size=args.embedding_batch_size, n_slices=args.n_slices,
    )


def run(args: argparse.Namespace) -> None:
    """Execute one parsed command; all data and output paths come from the CLI."""
    if args.command == "search":
        pipeline = SearchPipeline.load(args.artifact_dir, args.device)
        result = pipeline.search(args.query, args.top_k).to_json(
            orient="records", force_ascii=False, indent=2,
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(result, encoding="utf-8")
        print(result)
        return

    training_command = args.command in {"build", "train-mlp", "train-transformer"}
    frame = read_reviews(
        args.train_csv if training_command else args.test_csv,
        args.text_column, args.id_column,
    )
    if args.command == "build":
        SearchPipeline.build(
            frame, args.artifact_dir, _embedding(args), args.text_column,
            args.target_column, args.id_column,
        )
    elif args.command == "train-mlp":
        MLPPipeline.train(
            frame, args.artifact_dir, _embedding(args),
            MLPConfig(
                epochs=args.epochs, batch_size=args.batch_size,
                learning_rate=args.learning_rate, validation_split=args.validation_split,
                seed=args.seed,
            ), args.text_column, args.target_column,
        )
    elif args.command == "train-transformer":
        TransformerClassifier.train(
            frame, args.artifact_dir, TransformerConfig(
                task=args.task, model_name=args.model, device=args.device,
                batch_size=args.batch_size, epochs=args.epochs,
                learning_rate=args.learning_rate, validation_split=args.validation_split,
                patience=args.patience, seed=args.seed, num_labels=args.num_labels,
                initial_epochs=args.initial_epochs,
            ), args.text_column, args.target_column,
        )
    elif args.command == "predict-heads":
        result = TransformerClassifier.predict_hierarchy(
            frame, args.sentiment_dir, args.positive_dir, args.negative_dir,
            args.text_column, args.id_column, args.batch_size, args.device,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False, encoding="utf-8-sig")
    else:
        texts = review_texts(frame, args.text_column)
        if args.command == "predict-transformer":
            predictions = TransformerClassifier.predict(
                args.model_dir, texts, args.batch_size, args.device,
            )
        elif args.method == "knn":
            predictions = SearchPipeline.load(args.artifact_dir, args.device).predict(texts, args.top_k)
        else:
            predictions = MLPPipeline.load(args.artifact_dir, args.device).predict(texts, args.batch_size)
        write_predictions(
            frame, predictions, args.output, args.sample_submission,
            args.id_column, args.target_column,
        )
    destination = args.artifact_dir if training_command else args.output
    logging.info("Saved: %s", destination)


def main() -> None:
    """Parse arguments and report actionable input/dependency errors."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    try:
        run(parser.parse_args())
    except (ValueError, TypeError, OSError, ImportError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
