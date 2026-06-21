#!/usr/bin/env python3
"""Fine-tune DistilBERT and evaluate TakeMeter.

Outputs:
  - outputs/evaluation_results.json
  - outputs/confusion_matrix.csv
  - outputs/wrong_predictions.csv
  - outputs/sample_classifications.csv
  - models/takemeter_distilbert/
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


LABELS = ["analysis", "hot_take", "reaction", "meta_joke"]
ID2LABEL = {i: label for i, label in enumerate(LABELS)}
LABEL2ID = {label: i for i, label in ID2LABEL.items()}


def split_dataset(df: pd.DataFrame, seed: int) -> DatasetDict:
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=df["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["label"],
    )
    return DatasetDict(
        {
            "train": Dataset.from_pandas(train_df.reset_index(drop=True)),
            "validation": Dataset.from_pandas(val_df.reset_index(drop=True)),
            "test": Dataset.from_pandas(test_df.reset_index(drop=True)),
        }
    )


def metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, preds)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/takemeter_rnba_labeled.csv")
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=float, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path("outputs")
    model_dir = Path("models/takemeter_distilbert")
    out_dir.mkdir(exist_ok=True)
    model_dir.parent.mkdir(exist_ok=True)

    df = pd.read_csv(args.data)
    df = df[df["label"].isin(LABELS)].copy()
    df["labels"] = df["label"].map(LABEL2ID)

    dataset = split_dataset(df, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=192)

    tokenized = dataset.map(tokenize, batched=True)
    keep_cols = ["input_ids", "attention_mask", "labels"]
    tokenized = tokenized.remove_columns(
        [col for col in tokenized["train"].column_names if col not in keep_cols]
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir=str(model_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        seed=args.seed,
        logging_steps=10,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=metrics,
    )
    trainer.train()

    predictions = trainer.predict(tokenized["test"])
    logits = predictions.predictions
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    pred_ids = probs.argmax(axis=1)
    true_ids = predictions.label_ids

    y_true = [ID2LABEL[i] for i in true_ids]
    y_pred = [ID2LABEL[i] for i in pred_ids]
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)

    test_original = dataset["test"].to_pandas().reset_index(drop=True)
    test_original["true_label"] = y_true
    test_original["predicted_label"] = y_pred
    test_original["confidence"] = probs.max(axis=1)
    test_original["correct"] = test_original["true_label"] == test_original["predicted_label"]

    wrong = test_original[~test_original["correct"]].copy()
    wrong.to_csv(out_dir / "wrong_predictions.csv", index=False)
    test_original.head(5).to_csv(out_dir / "sample_classifications.csv", index=False)

    with (out_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true_label"] + LABELS)
        for label, row in zip(LABELS, matrix):
            writer.writerow([label] + row.tolist())

    results = {
        "model": args.model,
        "labels": LABELS,
        "hyperparameters": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "max_length": 192,
        },
        "split_sizes": {name: len(dataset[name]) for name in dataset.keys()},
        "label_distribution": df["label"].value_counts().to_dict(),
        "fine_tuned": {
            "accuracy": report["accuracy"],
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
        },
    }
    (out_dir / "evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    trainer.save_model(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
