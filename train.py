import argparse
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from tagging_utils import clean_text, probabilities_to_predictions, select_label_indices


DEFAULT_THRESHOLD_GRID = tuple(np.arange(0.10, 0.71, 0.05))


def parse_tags(tag_string: str) -> list[str]:
    if pd.isna(tag_string):
        return []

    return [tag.strip() for tag in str(tag_string).split(":") if tag.strip()]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    required_cols = {"question", "tags"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["question", "tags"]).copy()
    df["question"] = df["question"].astype(str)
    df["parsed_tags"] = df["tags"].apply(parse_tags)
    df = df[df["parsed_tags"].map(len) > 0].copy()

    if df.empty:
        raise ValueError("No usable rows remain after loading the dataset.")

    return df


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 < args.test_size < 1.0:
        raise ValueError("--test-size must be between 0 and 1.")

    if not 0.0 < args.val_size < 1.0:
        raise ValueError("--val-size must be between 0 and 1.")

    if args.test_size + args.val_size >= 1.0:
        raise ValueError("--test-size + --val-size must be less than 1.")

    if args.min_tag_frequency < 1:
        raise ValueError("--min-tag-frequency must be at least 1.")

    if args.min_labels < 1:
        raise ValueError("--min-labels must be at least 1.")

    if args.max_labels < args.min_labels:
        raise ValueError("--max-labels must be greater than or equal to --min-labels.")


def prune_rare_tags(df: pd.DataFrame, min_tag_frequency: int) -> tuple[pd.DataFrame, dict]:
    all_tags = [tag for tags in df["parsed_tags"] for tag in tags]
    tag_counts = Counter(all_tags)
    kept_tags = {tag for tag, count in tag_counts.items() if count >= min_tag_frequency}

    filtered_df = df.copy()
    filtered_df["parsed_tags"] = filtered_df["parsed_tags"].apply(
        lambda tags: [tag for tag in tags if tag in kept_tags]
    )

    rows_before = len(filtered_df)
    filtered_df = filtered_df[filtered_df["parsed_tags"].map(len) > 0].copy()
    rows_after = len(filtered_df)

    stats = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_dropped": rows_before - rows_after,
        "unique_tags_before": len(tag_counts),
        "unique_tags_after": len(kept_tags),
        "dropped_tag_count": len(tag_counts) - len(kept_tags),
        "singleton_tags_before": sum(1 for count in tag_counts.values() if count == 1),
        "min_tag_frequency": min_tag_frequency,
    }

    if filtered_df.empty:
        raise ValueError(
            "All rows were removed after pruning rare tags. Lower --min-tag-frequency."
        )

    return filtered_df, stats


def print_preprocessing_report(stats: dict) -> None:
    print("\n=== Preprocessing Report ===")
    print(f"Min tag frequency kept:      {stats['min_tag_frequency']}")
    print(f"Rows before pruning:         {stats['rows_before']:,}")
    print(f"Rows after pruning:          {stats['rows_after']:,}")
    print(f"Rows dropped after pruning:  {stats['rows_dropped']:,}")
    print(f"Unique tags before pruning:  {stats['unique_tags_before']:,}")
    print(f"Unique tags after pruning:   {stats['unique_tags_after']:,}")
    print(f"Dropped low-frequency tags:  {stats['dropped_tag_count']:,}")
    print(f"Singleton tags in raw data:  {stats['singleton_tags_before']:,}")


def print_data_report(df: pd.DataFrame) -> None:
    all_tags = [tag for tags in df["parsed_tags"] for tag in tags]
    tag_counts = Counter(all_tags)
    question_lengths = df["question"].str.split().map(len)
    tag_counts_per_row = df["parsed_tags"].map(len)

    print("\n=== Data Report ===")
    print(f"Rows: {len(df):,}")
    print(f"Unique tags: {len(tag_counts):,}")
    print(f"Avg question length: {question_lengths.mean():.2f} words")
    print(f"Avg tags per question: {tag_counts_per_row.mean():.2f}")
    print(f"Median tags per question: {tag_counts_per_row.median():.2f}")
    print(f"Tags appearing once: {sum(1 for count in tag_counts.values() if count == 1):,}")

    print("\nTop 25 tags:")
    for tag, count in tag_counts.most_common(25):
        print(f"  {tag:<40} {count}")


def transform_labels(
    mlb: MultiLabelBinarizer,
    labels: pd.Series,
) -> tuple[np.ndarray, Counter]:
    known_classes = set(mlb.classes_)
    unseen_counter: Counter = Counter()
    filtered_labels: list[list[str]] = []

    for row_labels in labels:
        known_row_labels = []
        for label in row_labels:
            if label in known_classes:
                known_row_labels.append(label)
            else:
                unseen_counter[label] += 1
        filtered_labels.append(known_row_labels)

    return mlb.transform(filtered_labels), unseen_counter


def print_unseen_label_summary(split_name: str, unseen_counter: Counter) -> None:
    total_occurrences = sum(unseen_counter.values())
    unique_labels = len(unseen_counter)

    if unique_labels == 0:
        print(f"{split_name} unseen labels: none")
        return

    top_examples = ", ".join(
        f"{label} ({count})" for label, count in unseen_counter.most_common(10)
    )
    print(
        f"{split_name} unseen labels: {unique_labels} unique / "
        f"{total_occurrences} total occurrences"
    )
    print(f"Top unseen {split_name.lower()} labels: {top_examples}")


def build_model() -> Pipeline:
    word_vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=50000,
        sublinear_tf=True,
    )

    char_vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
    )

    features = FeatureUnion(
        [
            ("word_tfidf", word_vectorizer),
            ("char_tfidf", char_vectorizer),
        ]
    )

    classifier = OneVsRestClassifier(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
        ),
        # Process-based parallelism hits a sparse matrix writeability bug with
        # this environment's NumPy/SciPy/sklearn stack, so keep fits in-process.
        n_jobs=1,
    )

    return Pipeline(
        [
            ("features", features),
            ("classifier", classifier),
        ]
    )


def precision_at_k(y_true: np.ndarray, probabilities: np.ndarray, k: int = 3) -> float:
    scores = []

    for true_row, prob_row in zip(y_true, probabilities):
        top_k = np.argpartition(prob_row, -k)[-k:]
        hits = true_row[top_k].sum()
        scores.append(hits / k)

    return float(np.mean(scores))


def recall_at_k(y_true: np.ndarray, probabilities: np.ndarray, k: int = 3) -> float:
    scores = []

    for true_row, prob_row in zip(y_true, probabilities):
        true_count = true_row.sum()
        if true_count == 0:
            continue

        top_k = np.argpartition(prob_row, -k)[-k:]
        hits = true_row[top_k].sum()
        scores.append(hits / true_count)

    return float(np.mean(scores)) if scores else 0.0


def tune_threshold(
    model: Pipeline,
    X_val: pd.Series,
    y_val: np.ndarray,
    min_labels: int,
    max_labels: int,
) -> tuple[float, float]:
    probabilities = model.predict_proba(X_val)
    best_threshold = DEFAULT_THRESHOLD_GRID[0]
    best_score = -1.0

    for threshold in DEFAULT_THRESHOLD_GRID:
        y_pred = probabilities_to_predictions(
            probabilities,
            threshold=threshold,
            min_labels=min_labels,
            max_labels=max_labels,
        )
        score = f1_score(y_val, y_pred, average="samples", zero_division=0)

        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold, best_score


def evaluate_model(
    model: Pipeline,
    mlb: MultiLabelBinarizer,
    X: pd.Series,
    y_true: np.ndarray,
    threshold: float,
    split_name: str,
    min_labels: int,
    max_labels: int,
    print_full_report: bool = False,
) -> dict:
    probabilities = model.predict_proba(X)
    y_pred = probabilities_to_predictions(
        probabilities,
        threshold=threshold,
        min_labels=min_labels,
        max_labels=max_labels,
    )

    metrics = {
        "split": split_name,
        "threshold": threshold,
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "samples_f1": f1_score(y_true, y_pred, average="samples", zero_division=0),
        "micro_precision": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "micro_recall": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "hamming_loss": hamming_loss(y_true, y_pred),
        "precision_at_3": precision_at_k(y_true, probabilities, k=3),
        "recall_at_3": recall_at_k(y_true, probabilities, k=3),
    }

    print(f"\n=== {split_name} Metrics ===")
    for key, value in metrics.items():
        if key == "split":
            continue
        print(f"{key:<20} {value:.4f}")

    if print_full_report:
        print("\n=== Per-label Classification Report ===")
        print(
            classification_report(
                y_true,
                y_pred,
                target_names=mlb.classes_,
                zero_division=0,
            )
        )

    return metrics


def show_example_predictions(
    model: Pipeline,
    mlb: MultiLabelBinarizer,
    threshold: float,
    questions: list[str],
    min_labels: int,
    max_labels: int,
) -> None:
    probabilities = model.predict_proba(questions)

    print("\n=== Example Predictions ===")

    for question, row in zip(questions, probabilities):
        selected = select_label_indices(
            row,
            threshold=threshold,
            min_labels=min_labels,
            max_labels=max_labels,
        )

        print(f"\nQuestion: {question}")
        for idx in selected[:8]:
            print(f"  {mlb.classes_[idx]:<45} {row[idx]:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default="data/question-tags-sample-data.csv",
        help="Path to CSV file.",
    )
    parser.add_argument(
        "--model-out",
        default="model.joblib",
        help="Where to save the trained model bundle.",
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.20,
        help="Validation size taken from the train+validation portion.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--min-tag-frequency",
        type=int,
        default=2,
        help="Drop labels that appear fewer than this many times in the full dataset.",
    )
    parser.add_argument(
        "--min-labels",
        type=int,
        default=1,
        help="Ensure at least this many labels are predicted for each question.",
    )
    parser.add_argument(
        "--max-labels",
        type=int,
        default=6,
        help="Cap predictions at this many labels per question.",
    )
    parser.add_argument(
        "--full-report",
        action="store_true",
        help="Print the full per-label classification report on the test split.",
    )

    args = parser.parse_args()
    validate_args(args)

    run_started_at = time.time()

    df = load_data(args.data)
    df, preprocessing_stats = prune_rare_tags(df, args.min_tag_frequency)

    print_preprocessing_report(preprocessing_stats)
    print_data_report(df)

    train_val_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        shuffle=True,
    )

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=args.val_size,
        random_state=args.seed,
        shuffle=True,
    )

    X_train = train_df["question"]
    X_val = val_df["question"]
    X_test = test_df["question"]

    y_train_labels = train_df["parsed_tags"]
    y_val_labels = val_df["parsed_tags"]
    y_test_labels = test_df["parsed_tags"]

    mlb = MultiLabelBinarizer()
    y_train = mlb.fit_transform(y_train_labels)
    y_val, unseen_val = transform_labels(mlb, y_val_labels)
    y_test, unseen_test = transform_labels(mlb, y_test_labels)

    print(f"\nTrain rows: {len(train_df):,}")
    print(f"Val rows:   {len(val_df):,}")
    print(f"Test rows:  {len(test_df):,}")
    print(f"Labels seen in train: {len(mlb.classes_):,}")
    print_unseen_label_summary("Validation", unseen_val)
    print_unseen_label_summary("Test", unseen_test)

    model = build_model()
    model.fit(X_train, y_train)

    threshold, threshold_score = tune_threshold(
        model,
        X_val,
        y_val,
        min_labels=args.min_labels,
        max_labels=args.max_labels,
    )
    print(f"\nChosen threshold: {threshold:.2f}")
    print(f"Best validation samples_f1 during tuning: {threshold_score:.4f}")

    val_metrics = evaluate_model(
        model,
        mlb,
        X_val,
        y_val,
        threshold,
        split_name="Validation",
        min_labels=args.min_labels,
        max_labels=args.max_labels,
        print_full_report=False,
    )

    test_metrics = evaluate_model(
        model,
        mlb,
        X_test,
        y_test,
        threshold,
        split_name="Test",
        min_labels=args.min_labels,
        max_labels=args.max_labels,
        print_full_report=args.full_report,
    )

    show_example_predictions(
        model,
        mlb,
        threshold,
        [
            "What is the cost per semester?",
            "How do I apply for financial aid?",
            "I cannot log into my student email account",
            "When is the fall application deadline?",
            "Can international students transfer credits?",
        ],
        min_labels=args.min_labels,
        max_labels=args.max_labels,
    )

    final_mlb = MultiLabelBinarizer()
    y_train_val = final_mlb.fit_transform(train_val_df["parsed_tags"])

    final_model = build_model()
    final_model.fit(train_val_df["question"], y_train_val)

    bundle = {
        "model": final_model,
        "label_binarizer": final_mlb,
        "prediction_config": {
            "threshold": threshold,
            "min_labels": args.min_labels,
            "max_labels": args.max_labels,
        },
        "metadata": {
            "data_path": args.data,
            "seed": args.seed,
            "test_size": args.test_size,
            "val_size": args.val_size,
            "preprocessing": preprocessing_stats,
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "num_training_rows": len(train_val_df),
            "num_labels": len(final_mlb.classes_),
            "validation_unseen_labels": {
                "unique": len(unseen_val),
                "occurrences": int(sum(unseen_val.values())),
            },
            "test_unseen_labels": {
                "unique": len(unseen_test),
                "occurrences": int(sum(unseen_test.values())),
            },
            "training_runtime_seconds": round(time.time() - run_started_at, 2),
        },
    }

    joblib.dump(bundle, args.model_out)
    print(f"\nSaved model to: {args.model_out}")

    metrics_path = Path(args.model_out).with_suffix(".metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(bundle["metadata"], handle, indent=2)

    print(f"Saved metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
