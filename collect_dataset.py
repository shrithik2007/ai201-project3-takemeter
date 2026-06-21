#!/usr/bin/env python3
"""Collect and label public r/nba comments from PullPush.

The script intentionally uses high-precision keyword pools for each label.
It still requires human/author review for a real submission; this project
documents that the first annotation pass was AI-assisted and rule-guided.
"""

from __future__ import annotations

import csv
import html
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path


OUT = Path("data/takemeter_rnba_labeled.csv")
RAW = Path("data/raw_pullpush_comments.jsonl")
TARGET_PER_LABEL = 55
FINAL_PER_LABEL = 50
LABELS = ["analysis", "hot_take", "reaction", "meta_joke"]


QUERIES = {
    "analysis": [
        "because",
        "lineup",
        "spacing",
        "defense",
        "offense",
        "efficiency",
        "pick and roll",
        "matchup",
        "minutes",
        "rotation",
        "true shooting",
        "possessions",
    ],
    "hot_take": [
        "overrated",
        "underrated",
        "washed",
        "fraud",
        "trash",
        "not close",
        "best player",
        "worst",
        "choke",
        "exposed",
        "never winning",
        "MVP",
    ],
    "reaction": [
        "wow",
        "holy",
        "insane",
        "can't believe",
        "no way",
        "let's go",
        "damn",
        "what a",
        "that was",
        "ridiculous",
        "crazy",
        "brutal",
    ],
    "meta_joke": [
        "this thread",
        "r/nba",
        "nephew",
        "legacy",
        "ESPN",
        "media",
        "narrative",
        "agenda",
        "meme",
        "copypasta",
        "fans",
        "sub",
    ],
}


ANALYSIS_RE = re.compile(
    r"\b(because|lineup|spacing|defen[cs]e|offen[cs]e|efficien|usage|"
    r"possession|matchup|rotation|minutes|switch|zone|pick|roll|shooting|"
    r"rebound|pace|screen|coverage|true shooting|ts%|net rating|per 100|"
    r"plus-minus|[0-9]+%|[0-9]+\s*ppg)\b",
    re.I,
)
HOT_RE = re.compile(
    r"\b(overrated|underrated|washed|fraud|trash|garbage|ass|not close|"
    r"best|worst|better than|never winning|chok(e|er|ed)|exposed|"
    r"top\s*[0-9]+|mvp|superstar|bum|all time)\b",
    re.I,
)
REACTION_RE = re.compile(
    r"\b(wow|holy|insane|crazy|ridiculous|brutal|damn|no way|let'?s go|"
    r"cannot believe|can't believe|that was|what a|lmao|lol|wtf|omg|"
    r"i'm dead|i am dead|sick|disgusting)\b",
    re.I,
)
META_RE = re.compile(
    r"\b(thread|sub|r/nba|reddit|nephew|legacy|espn|media|narrative|"
    r"agenda|meme|copypasta|circlejerk|fans|fanbase|discourse|mods|"
    r"twitter|tiktok|comment section)\b",
    re.I,
)


def fetch(query: str, limit: int = 100) -> list[dict]:
    params = {
        "subreddit": "nba",
        "q": query,
        "size": str(limit),
        "sort": "desc",
        "sort_type": "created_utc",
    }
    url = "https://api.pullpush.io/reddit/search/comment/?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "TakeMeterProject/1.0"})
    with urllib.request.urlopen(req, timeout=20) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("data", [])


def clean_text(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def valid_text(text: str) -> bool:
    lowered = text.lower()
    if lowered in {"[deleted]", "[removed]"}:
        return False
    if "http://" in lowered or "https://" in lowered:
        return False
    if len(text) < 18 or len(text) > 650:
        return False
    if text.count(" ") < 3:
        return False
    return True


def score_for_label(text: str, label: str) -> int:
    score = 0
    if ANALYSIS_RE.search(text):
        score += 2 if label == "analysis" else -1
    if HOT_RE.search(text):
        score += 2 if label == "hot_take" else -1
    if REACTION_RE.search(text):
        score += 2 if label == "reaction" else -1
    if META_RE.search(text):
        score += 2 if label == "meta_joke" else -1
    if label == "analysis" and len(text) > 100:
        score += 1
    if label in {"reaction", "meta_joke"} and len(text) < 140:
        score += 1
    if label == "hot_take" and re.search(r"\b(is|are|was|were)\b", text, re.I):
        score += 1
    return score


def note_for(text: str, label: str) -> str:
    if label == "analysis" and HOT_RE.search(text):
        return "Borderline analysis/hot_take; kept as analysis because it includes specific reasoning or evidence."
    if label == "hot_take" and ANALYSIS_RE.search(text):
        return "Borderline hot_take/analysis; evidence is thin relative to the claim."
    if label == "reaction" and META_RE.search(text):
        return "Borderline reaction/meta_joke; main function is emotional response."
    if label == "meta_joke" and REACTION_RE.search(text):
        return "Borderline meta_joke/reaction; main function is joking about discourse or fandom."
    return ""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    raw_rows: list[dict] = []
    buckets: dict[str, list[dict]] = {label: [] for label in LABELS}

    for label, queries in QUERIES.items():
        for query in queries:
            if len(buckets[label]) >= TARGET_PER_LABEL:
                break
            try:
                comments = fetch(query)
            except Exception as exc:
                print(f"Fetch failed for {label}/{query}: {exc}")
                continue
            time.sleep(0.35)
            for item in comments:
                cid = item.get("id")
                text = clean_text(item.get("body", ""))
                if not cid or cid in seen_ids or not valid_text(text):
                    continue
                seen_ids.add(cid)
                permalink = item.get("permalink") or ""
                source_url = "https://www.reddit.com" + permalink if permalink.startswith("/") else permalink
                row = {
                    "text": text,
                    "candidate_label": label,
                    "score": score_for_label(text, label),
                    "source_url": source_url,
                    "comment_id": cid,
                    "created_utc": item.get("created_utc", ""),
                    "score_reddit": item.get("score", ""),
                }
                raw_rows.append(row)
                if row["score"] >= 2:
                    buckets[label].append(row)
            print(f"{label:9s} {query:16s} -> {len(buckets[label])} candidates", flush=True)

    with RAW.open("w", encoding="utf-8") as fh:
        for row in raw_rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")

    final_rows: list[dict] = []
    for label in LABELS:
        ranked = sorted(
            buckets[label],
            key=lambda r: (r["score"], len(r["text"])),
            reverse=True,
        )
        chosen = ranked[:FINAL_PER_LABEL]
        if len(chosen) < FINAL_PER_LABEL:
            raise RuntimeError(f"Only found {len(chosen)} usable examples for {label}")
        for row in chosen:
            final_rows.append(
                {
                    "text": row["text"],
                    "label": label,
                    "notes": note_for(row["text"], label),
                    "source_url": row["source_url"],
                    "comment_id": row["comment_id"],
                }
            )

    with OUT.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["text", "label", "notes", "source_url", "comment_id"],
        )
        writer.writeheader()
        writer.writerows(final_rows)

    print(f"Wrote {OUT}")
    print(Counter(row["label"] for row in final_rows))


if __name__ == "__main__":
    main()
