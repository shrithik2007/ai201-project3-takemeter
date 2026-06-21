#!/usr/bin/env python3
"""Run the required zero-shot Groq baseline on the same deterministic test split.

Set GROQ_API_KEY in the environment before running:
  GROQ_API_KEY=... python scripts/groq_baseline.py
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


LABELS = ["analysis", "hot_take", "reaction", "meta_joke"]
DEFINITIONS = {
    "analysis": "A basketball claim using specific reasoning, evidence, tactical detail, statistics, matchup context, roster construction, or historical comparison.",
    "hot_take": "A bold evaluative claim about a player, team, coach, or trend with little support, weak support, or evidence used mostly as decoration.",
    "reaction": "An immediate emotional response to a game event, result, highlight, injury, officiating call, or news, with little attempt to argue.",
    "meta_joke": "A joke, meme, fanbase/media meta-commentary, sarcasm, or discussion about the thread/community/narrative rather than a direct basketball argument.",
}


def test_split(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    _, temp_df = train_test_split(df, test_size=0.30, random_state=seed, stratify=df["label"])
    _, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed, stratify=temp_df["label"])
    return test_df.reset_index(drop=True)


def classify(text: str, api_key: str, model: str) -> str:
    prompt = (
        "Classify this r/nba comment into exactly one label.\n\n"
        "Labels:\n"
        + "\n".join(f"- {label}: {definition}" for label, definition in DEFINITIONS.items())
        + "\n\nOutput only one label name from this exact list: "
        + ", ".join(LABELS)
        + f"\n\nComment: {text}"
    )
    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 8,
        },
        timeout=30,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"].strip().lower()
    for label in LABELS:
        if content == label or label in content.split():
            return label
    return "unparseable"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/takemeter_rnba_labeled.csv")
    parser.add_argument("--model", default="llama-3.3-70b-versatile")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("Set GROQ_API_KEY before running the baseline.")

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    df = pd.read_csv(args.data)
    test_df = test_split(df, args.seed)

    preds = []
    for idx, row in test_df.iterrows():
        pred = classify(row["text"], api_key, args.model)
        preds.append(pred)
        print(f"{idx + 1}/{len(test_df)} true={row['label']} pred={pred}")
        time.sleep(0.25)

    test_df["groq_prediction"] = preds
    test_df.to_csv(out_dir / "groq_baseline_predictions.csv", index=False)

    parseable = test_df[test_df["groq_prediction"].isin(LABELS)]
    report = classification_report(
        parseable["label"],
        parseable["groq_prediction"],
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )
    results = {
        "model": args.model,
        "parseable_count": int(len(parseable)),
        "unparseable_count": int(len(test_df) - len(parseable)),
        "accuracy": accuracy_score(parseable["label"], parseable["groq_prediction"]),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(parseable["label"], parseable["groq_prediction"], labels=LABELS).tolist(),
    }
    (out_dir / "groq_baseline_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
