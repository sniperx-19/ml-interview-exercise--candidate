import re

import numpy as np


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def select_label_indices(
    scores: np.ndarray,
    threshold: float,
    min_labels: int = 1,
    max_labels: int = 6,
) -> np.ndarray:
    selected = np.flatnonzero(scores >= threshold)

    if len(selected) < min_labels:
        selected = np.argpartition(scores, -min_labels)[-min_labels:]

    if len(selected) > max_labels:
        selected = selected[np.argsort(scores[selected])[-max_labels:]]

    return selected[np.argsort(scores[selected])[::-1]]


def probabilities_to_predictions(
    probabilities: np.ndarray,
    threshold: float,
    min_labels: int = 1,
    max_labels: int = 6,
) -> np.ndarray:
    predictions = np.zeros_like(probabilities, dtype=int)

    for row_index, row_scores in enumerate(probabilities):
        selected = select_label_indices(
            row_scores,
            threshold=threshold,
            min_labels=min_labels,
            max_labels=max_labels,
        )
        predictions[row_index, selected] = 1

    return predictions
