"""Run every method, size and seed, then the final check: python run_experiments.py"""

import json
import time
from pathlib import Path

import pandas as pd
from transformers.utils import logging

from baselines import fit_most_common, fit_tfidf
from evaluate import plot_confusion, plot_learning_curve, scores
from finetune import MODEL_NAME, SETTINGS, fine_tune, predict
from prepare import SEED, SIZES, load_own_messages, load_splits, sample_training

REPORTS = Path("reports")
MODEL_DIR = Path("model")
SEEDS = [SEED, 7, 2026]

logging.set_verbosity_error()  # hide the long model-loading report


def run_one(method, sample, val, seed, model_name):
    """Train one method on the sample. Returns a predict function and the epoch log."""
    if method == "most_common":
        model = fit_most_common(sample["text"], sample["label"])
        return (lambda texts: list(model.predict(list(texts)))), [], None
    if method == "tfidf":
        model = fit_tfidf(sample["text"], sample["label"], seed)
        return (lambda texts: list(model.predict(list(texts)))), [], None
    model, tokenizer, log = fine_tune(
        sample, val, seed=seed, model_name=model_name, **SETTINGS[method]
    )
    return (
        (lambda texts: predict(model, tokenizer, list(texts))),
        log,
        (model, tokenizer),
    )


def main(sizes=SIZES, seeds=SEEDS, model_name=MODEL_NAME) -> dict:
    REPORTS.mkdir(exist_ok=True)
    train, val, test = load_splits()
    methods = ["most_common", "tfidf", *SETTINGS]
    rows, epochs, kept = [], [], {}

    # 1. The grid: every method sees the same sample and the same validation rows.
    for size in sizes:
        for seed in seeds:
            sample = sample_training(train, size, seed)
            for method in methods:
                start = time.perf_counter()
                predict_fn, log, fitted = run_one(method, sample, val, seed, model_name)
                seconds = time.perf_counter() - start
                val_scores = scores(val["label"], predict_fn(val["text"]))
                rows.append(
                    {
                        "method": method,
                        "size": size,
                        "seed": seed,
                        "val_accuracy": val_scores["accuracy"],
                        "val_macro_f1": val_scores["macro_f1"],
                        "seconds": round(seconds, 1),
                    }
                )
                print(rows[-1])
                epochs += [
                    {"method": method, "size": size, "seed": seed, **r} for r in log
                ]
                if size == max(sizes) and seed == seeds[0]:
                    kept[method] = (predict_fn, fitted)

    results = pd.DataFrame(rows)
    results.to_csv(REPORTS / "results.csv", index=False)
    pd.DataFrame(epochs).to_csv(REPORTS / "epoch_log.csv", index=False)
    plot_learning_curve(results, REPORTS / "learning_curve.png")

    # 2. Choose the final method on validation only: best mean at the largest size.
    largest = results[results["size"] == max(sizes)]
    summary = largest.groupby("method")["val_accuracy"].mean().round(4)
    final = summary.drop(["most_common", "tfidf"]).idxmax()
    print("Mean validation accuracy at the largest size:", summary.to_dict())
    print("Final method, chosen on validation:", final)

    # 3. The test rows, used once: the final method and both baselines.
    final_scores = {"final_method": final, "size": max(sizes), "seed": seeds[0]}
    for method in ["most_common", "tfidf", final]:
        test_pred = kept[method][0](test["text"])
        final_scores[f"test_{method}"] = scores(test["label"], test_pred)
        if method == final:
            plot_confusion(
                test["label"],
                test_pred,
                f"{final} on the test rows",
                REPORTS / "confusion_matrix.png",
            )

    # 4. My own 40 messages, scored once.
    own = load_own_messages()
    for method in ["tfidf", final]:
        own_pred = kept[method][0](own["text"])
        final_scores[f"own_{method}"] = scores(own["label"], own_pred)

    final_scores["val_mean_at_largest_size"] = summary.to_dict()
    (REPORTS / "final.json").write_text(json.dumps(final_scores, indent=2))
    print(json.dumps(final_scores, indent=2))

    # 5. Save the final model and its tokenizer for share.py and the app.
    model, tokenizer = kept[final][1]
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    return final_scores


if __name__ == "__main__":
    main()
