"""A Gradio app that suggests a queue for a support message: python app.py

It loads the model from the Hub by default. Set MODEL_ID=model to use the local copy.
"""

import os

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "ORCUNERCAN/lakeshore-ticket-sorter")
MAX_LENGTH = 64

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.eval()


def classify(text: str) -> dict[str, float]:
    """A score for every queue, summing to one. Empty text gets a clear message."""
    if not text or not text.strip():
        raise gr.Error("Please type a support message first.")
    batch = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**batch).logits, dim=-1)[0]
    return {model.config.id2label[i]: float(p) for i, p in enumerate(probs)}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=3, label="Support message"),
    outputs=gr.Label(num_top_classes=4, label="Suggested queue"),
    title="Lakeshore ticket sorter",
    description="Suggests a queue for a bike share support message. "
    "Trained on invented messages, so check every suggestion.",
    examples=[
        ["I was charged twice for one ride yesterday."],
        ["The brakes on my bike feel weak."],
        ["The dock at Union Station would not release the bike."],
        ["I cannot reset my password."],
    ],
)

if __name__ == "__main__":
    demo.launch()
