#!/usr/bin/env python3
"""Classify new comments with the saved TakeMeter DistilBERT model."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?", default=None)
    parser.add_argument("--model-dir", default="models/takemeter_distilbert")
    args = parser.parse_args()

    text = args.text or input("Comment: ").strip()
    model_dir = Path(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=192)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    probs = torch.softmax(logits, dim=0)
    pred_id = int(probs.argmax())
    print(f"label: {model.config.id2label[pred_id]}")
    print(f"confidence: {float(probs[pred_id]):.3f}")


if __name__ == "__main__":
    main()
