"""Scores, the learning curve and the confusion matrix."""

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
)

from tickets_data import LABELS  # noqa: E402


def scores(y_true, y_pred) -> dict:
    """Accuracy and macro F1, which weighs the four queues equally."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, labels=LABELS, average="macro")), 4
        ),
    }


def plot_learning_curve(results: pd.DataFrame, path) -> None:
    """Mean validation accuracy against training size, with the range over seeds."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, rows in results.groupby("method", sort=False):
        stats = rows.groupby("size")["val_accuracy"].agg(["mean", "min", "max"])
        ax.plot(stats.index, stats["mean"], marker="o", label=method)
        ax.fill_between(stats.index, stats["min"], stats["max"], alpha=0.2)
    ax.set_xlabel("training examples")
    ax.set_ylabel("validation accuracy")
    ax.set_title("Learning curve: mean over seeds, band = min to max")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, y_pred, title, path) -> None:
    """Rows are the true queue, columns the predicted queue."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=LABELS, ax=ax, colorbar=False
    )
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
