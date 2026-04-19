import argparse
from pathlib import Path

import joblib

from tagging_utils import select_label_indices


def predict_tags(
    question: str,
    model_path: str = "model.joblib",
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    if not question or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    bundle = joblib.load(model_file)
    model = bundle["model"]
    mlb = bundle["label_binarizer"]

    prediction_config = bundle.get("prediction_config", {})
    threshold = float(prediction_config.get("threshold", bundle.get("threshold", 0.30)))
    min_labels = int(prediction_config.get("min_labels", 1))
    max_labels = int(prediction_config.get("max_labels", 6))

    limit = max_labels if top_k is None else max(top_k, min_labels)
    probabilities = model.predict_proba([question])[0]
    selected = select_label_indices(
        probabilities,
        threshold=threshold,
        min_labels=min_labels,
        max_labels=limit,
    )

    return [(mlb.classes_[idx], float(probabilities[idx])) for idx in selected]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True)
    parser.add_argument("--model", default="model.joblib")
    parser.add_argument("--top-k", type=int, default=None)

    args = parser.parse_args()

    predictions = predict_tags(
        question=args.question,
        model_path=args.model,
        top_k=args.top_k,
    )

    print(f"\nQuestion: {args.question}")
    print("\nPredicted tags:")

    for tag, score in predictions:
        print(f"  {tag:<45} {score:.3f}")


if __name__ == "__main__":
    main()
