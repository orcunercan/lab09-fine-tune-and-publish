# Lakeshore Ticket Sorter: fine-tuning against a baseline

Model: https://huggingface.co/ORCUNERCAN/lakeshore-ticket-sorter

Space: none, fallback used. A free Hugging Face account can no longer host a
Gradio Space without a paid plan, so the app was run locally from the Hub model
ID and recorded instead: [reports/demo.mp4](reports/demo.mp4).

## What it does

Lakeshore Bike Share sorts its support messages by hand into four queues:
billing, bike_fault, station and account. This project asks whether a model can
suggest the queue, and whether fine-tuning a pretrained model (DistilBERT) is
worth it when only a few hundred labelled messages exist. It compares
fine-tuning with two cheap baselines on the same rows, reports the result
honestly, and publishes the final model with a model card and a demo app.

## How to run it

```
conda env create -f environment.yml
conda activate lab09-fine-tune-and-publish
python run_experiments.py
python share.py
python app.py
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

- `python run_experiments.py` trains every method on every size and seed,
  writes everything in `reports/`, and saves the final model in `model/`. It
  takes about 20 minutes on a laptop CPU, and the first run downloads
  DistilBERT, so it needs an internet connection.
- `model/` is about 250 MB and is ignored by Git. `run_experiments.py`
  recreates it, and `share.py` adds the model card.
- `python app.py` opens the app at http://127.0.0.1:7860. It loads the model
  from the Hub; set `MODEL_ID=model` to use the local copy instead.
- `python publish.py` uploads `model/` to the Hub. Sign in first with
  `hf auth login`. No token is stored in this repository.

## Data and split

`tickets_data.py` (given, committed unchanged in the first commit) makes 1,200
invented messages: 347 bike_fault, 331 station, 277 billing and 245 account.
About one message in eight says nothing about its topic, and about one in ten
mixes two topics, so no model can reach 100%.

The rows are split once, before anything is fitted, into a stratified 60/20/20
split with seed 42: 720 training, 240 validation and 240 test rows.
`sample_training` draws stratified samples of 50, 150 and 300 rows from the
training rows only. The validation rows are used to choose settings and the
final method. The test rows and my own 40 messages are used once, at the end.

## Methods

- **Most common label:** always predicts the most common training queue.
- **TF-IDF + logistic regression:** word and word-pair counts weighted by
  TF-IDF, then logistic regression.
- **DistilBERT, head only:** `distilbert/distilbert-base-uncased` with a new
  four-way head; the body is frozen and only the head trains. Learning rate
  1e-3, 8 epochs.
- **DistilBERT, full:** the same model with every layer trained. Learning rate
  5e-5, 4 epochs.

Both fine-tuning variants use my own training loop with AdamW, batches of 16,
messages truncated at 64 tokens and each batch padded to its longest message by
a data collator. The settings were chosen in one trial run on 150 validation
examples: the head-only model levelled off by epoch 6 and the full model was
still improving at epoch 4, which I kept for time. The training loss and
validation accuracy of every epoch are in `reports/epoch_log.csv`. Every method
in a run sees the same sampled rows and is scored on the same validation rows,
and each run is repeated on seeds 42, 7 and 2026.

## Results

Validation accuracy, mean (min to max) over three seeds:

| Training examples | Most common | TF-IDF | Head only | Full |
|---|---|---|---|---|
| 50 | 0.288 | 0.667 (0.629–0.688) | 0.604 (0.529–0.642) | 0.682 (0.608–0.804) |
| 150 | 0.288 | 0.825 (0.804–0.850) | 0.799 (0.758–0.821) | 0.874 (0.862–0.892) |
| 300 | 0.288 | 0.868 (0.862–0.871) | 0.799 (0.775–0.829) | 0.901 (0.888–0.908) |

![Learning curve](reports/learning_curve.png)

At 50 examples the ranges overlap, so fine-tuning cannot be said to win. From
150 examples on, full fine-tuning is ahead at every seed. Training only the head
never beats TF-IDF. Every run is in `reports/results.csv`.

The full model was chosen as final on validation, then scored once on the test
rows (300 training examples, seed 42):

| Method | Test accuracy | Test macro F1 |
|---|---|---|
| Most common label | 0.292 | 0.113 |
| TF-IDF + logistic regression | 0.838 | 0.837 |
| **DistilBERT, full** | **0.896** | **0.898** |

![Confusion matrix](reports/confusion_matrix.png)

The final scores are in `reports/final.json`, and the findings for the support
lead are in [REPORT.md](REPORT.md).

## Your own 40 messages

I wrote 40 messages myself, ten per queue, in `data/own_messages.csv`, with
short and long messages, spelling slips and topics the generator never uses.
They were scored once, at the end:

| Method | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + logistic regression | 0.725 | 0.732 |
| DistilBERT, full | 0.775 | 0.778 |

Both are about 0.12 lower than on the test rows, so the generated messages,
which repeat a few sentence patterns, flatter both models. The fine-tuned
model kept its lead, but with 40 messages the gap is only two messages.

## Publishing

`share.py` reloads the saved model and writes its model card, with the
headings Intended use, Training data, Results and Limitations, and the
baselines next to the model on the same test rows. `publish.py` uploads it to
https://huggingface.co/ORCUNERCAN/lakeshore-ticket-sorter.

The Space files are in `space/` (`app.py`, `requirements.txt` and a README with
`sdk: gradio` and `app_file: app.py`), but a free account can no longer host a
Gradio Space, so no Space was created. As the fallback, `app.py` was run locally
from the Hub model ID and recorded in `reports/demo.mp4` (87 seconds): it
scores every queue for an example message and for one of my own, and shows a
clear message when the text box is empty.

## Tests

`python -m pytest` runs 15 tests in about a minute:
- the split sizes and no overlap, for three seeds (parametrized)
- the small samples: size, all four labels and training rows only
- TF-IDF beating the most common label
- truncating long messages while keeping the labels
- freezing: only the head is trainable, and head-only training leaves the body
  weights exactly equal to the pretrained ones
- full fine-tuning changing the body weights, and the same seed repeating a run
- memorising eight messages
- a saved model reloading with the same predictions, and the model card headings
- the app scoring every queue with scores that sum to one, and a clear error
  for empty text (parametrized)

## Limitations

- All training text is invented. Real customer messages will be more varied,
  and the scores on them are unknown.
- The test scores come from one seed at one size, and 40 messages of my own are
  too few to measure a small gap.
- The model must pick one of four queues, even for a vague message or one that
  belongs to none of them.
- It reads English only and cuts messages at 64 tokens.
- The settings were chosen in one trial run; a wider search, for example a
  higher learning rate for the head-only model, might change that result.