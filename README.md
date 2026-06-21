# TakeMeter

TakeMeter is a discourse-quality classifier for public `r/nba` comments. It does not try to decide whether a basketball opinion is correct. Instead, it classifies the main discourse function of a comment: `analysis`, `hot_take`, `reaction`, or `meta_joke`.

## Community

I chose `r/nba` because the community has a high volume of text-heavy public discussion and a recognizable internal vocabulary for discourse quality. Regular users already distinguish "actual basketball analysis" from emotional game-thread reactions, confident unsupported takes, and jokes about media narratives or fanbases.

## Label Taxonomy

| Label | Definition | Clear examples |
|---|---|---|
| `analysis` | A basketball claim using specific reasoning, evidence, tactical detail, statistics, matchup context, roster construction, or historical comparison. | "OKC kept mixing Caruso into the Jokic matchup because it let them deny the post entry." / "The spacing problem is about playing two non-shooting frontcourt pieces together." |
| `hot_take` | A bold evaluative claim about a player, team, coach, or trend with little support, weak support, or evidence used mostly as decoration. | "The West is overrated every year." / "That team is never winning anything with this coach." |
| `reaction` | An immediate emotional response to a game event, result, highlight, injury, call, or news item, with little attempt to argue. | "No way he hit that." / "That dunk was disgusting." |
| `meta_joke` | A joke, meme, fanbase/media meta-commentary, sarcasm, or discussion about the thread/community/narrative rather than a direct basketball argument. | "This thread is about to become a legacy debate speedrun." / "ESPN saw one good quarter and opened the MVP segment." |

The main edge-case rule was: if a comment includes specific evidence that would still support the claim after removing the exaggeration, label it `analysis`; if the evidence is too thin for the claim, label it `hot_take`.

## Dataset

The dataset is [data/takemeter_rnba_labeled.csv](data/takemeter_rnba_labeled.csv). It contains 200 public `r/nba` comments collected through PullPush, with 50 examples per label.

| Label | Count |
|---|---:|
| `analysis` | 50 |
| `hot_take` | 50 |
| `reaction` | 50 |
| `meta_joke` | 50 |

Columns:

- `text`: comment text.
- `label`: final label.
- `notes`: edge-case annotation notes where applicable.
- `source_url`: public Reddit permalink.
- `comment_id`: Reddit comment id.

The first annotation pass was AI/rule-assisted using [scripts/collect_dataset.py](scripts/collect_dataset.py), then reviewed through sampling and failure analysis. This is a limitation: the labels are consistent enough for a class project pipeline, but not equivalent to a fully independent human annotation process.

## Difficult Labeling Cases

| Example summary | Ambiguous labels | Decision |
|---|---|---|
| A long anti-Embiid comment mentions "people in this thread," media narratives, and player criticism. | `meta_joke` vs. `hot_take` | I labeled it `meta_joke` because the comment is framed around fandom/media discourse, but the model later predicted `hot_take`, which is understandable. |
| "The west is overrated every year. Knicks would curb stomp both these teams." | `hot_take` vs. `analysis` | `hot_take`, because it is a sweeping claim without evidence. |
| A sarcastic comment says putting a guard on Jokic makes him forget how to play. | `reaction` vs. `meta_joke` vs. `hot_take` | `reaction`, because the main function is immediate sarcasm about a game tactic rather than an actual argument. |

## Training

Base model: `distilbert-base-uncased`

Training approach:

- 70/15/15 stratified split.
- 140 train, 30 validation, 30 test examples.
- Hugging Face `Trainer`.
- Max token length: 192.
- Epochs: 3.
- Learning rate: `2e-5`.
- Batch size: 8.

I used batch size 8 rather than 16 because this was run locally on CPU/MPS rather than Colab T4, and the smaller batch was more reliable while still finishing quickly on 200 examples.

Run locally:

```bash
PYTHONPATH=work/pylibs python scripts/train_takemeter.py --epochs 3 --batch-size 8
```

## Baseline

The required Groq baseline script is [scripts/groq_baseline.py](scripts/groq_baseline.py). It uses `llama-3.3-70b-versatile` with no task-specific training and the same deterministic test split.

Run it with:

```bash
GROQ_API_KEY=your_key PYTHONPATH=work/pylibs python scripts/groq_baseline.py
```

The baseline produced 30/30 parseable responses and reached **66.7% accuracy** on the same 30-example test set. Its full output is saved in [outputs/groq_baseline_results.json](outputs/groq_baseline_results.json), with per-example predictions in [outputs/groq_baseline_predictions.csv](outputs/groq_baseline_predictions.csv).

Prompt used by the script:

```text
Classify this r/nba comment into exactly one label.

Labels:
- analysis: A basketball claim using specific reasoning, evidence, tactical detail, statistics, matchup context, roster construction, or historical comparison.
- hot_take: A bold evaluative claim about a player, team, coach, or trend with little support, weak support, or evidence used mostly as decoration.
- reaction: An immediate emotional response to a game event, result, highlight, injury, officiating call, or news, with little attempt to argue.
- meta_joke: A joke, meme, fanbase/media meta-commentary, sarcasm, or discussion about the thread/community/narrative rather than a direct basketball argument.

Output only one label name from this exact list: analysis, hot_take, reaction, meta_joke.
```

## Evaluation

Fine-tuned DistilBERT test accuracy: **73.3%**. Groq zero-shot baseline accuracy: **66.7%**.

| Model | Accuracy | Macro F1 | Notes |
|---|---:|---:|---|
| Fine-tuned DistilBERT | 0.733 | 0.710 | Best overall, but weak `hot_take` recall. |
| Groq `llama-3.3-70b-versatile` zero-shot | 0.667 | 0.668 | Stronger on `hot_take`, weaker on `meta_joke`. |

Fine-tuned DistilBERT per-class metrics:

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| `analysis` | 0.57 | 1.00 | 0.73 |
| `hot_take` | 0.67 | 0.29 | 0.40 |
| `reaction` | 1.00 | 1.00 | 1.00 |
| `meta_joke` | 0.83 | 0.62 | 0.71 |
| Macro avg | 0.77 | 0.73 | 0.71 |

Groq zero-shot per-class metrics:

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| `analysis` | 1.00 | 0.75 | 0.86 |
| `hot_take` | 0.71 | 0.71 | 0.71 |
| `reaction` | 0.46 | 0.86 | 0.60 |
| `meta_joke` | 0.75 | 0.38 | 0.50 |
| Macro avg | 0.73 | 0.67 | 0.67 |

Confusion matrix, rows are true labels and columns are predictions:

| True label | `analysis` | `hot_take` | `reaction` | `meta_joke` |
|---|---:|---:|---:|---:|
| `analysis` | 8 | 0 | 0 | 0 |
| `hot_take` | 4 | 2 | 0 | 1 |
| `reaction` | 0 | 0 | 7 | 0 |
| `meta_joke` | 2 | 1 | 0 | 5 |

The strongest result is `reaction`, which the model learned cleanly because those examples often contain emotional markers. The weakest result is `hot_take` recall. Four of seven true `hot_take` examples were predicted as `analysis`, which means the model over-trusts basketball-specific detail and causal wording.

The Groq baseline made a different set of mistakes. It did much better on `hot_take` recall than the fine-tuned model, but it over-predicted `reaction` and struggled with `meta_joke`. That suggests the zero-shot model understood the broad hot-take definition from the prompt, while the fine-tuned model learned stronger dataset-specific surface cues.

## Wrong Predictions

1. True `hot_take`, predicted `analysis`: "The west is overrated every year. Knicks would curb stomp both these teams."

   This should be `hot_take` because it is a broad claim with no evidence. The model likely saw a team-comparison structure and treated it as analysis.

2. True `hot_take`, predicted `analysis`: A long comment argued that Denver under Jokic is "the most overrated great team" and cited game sevens and weak opponents.

   This is a classic boundary case. It contains specific details, but the details are selected to support a dramatic conclusion. The model treated the details as enough for `analysis`; my rule says the conclusion is too sweeping for the evidence.

3. True `meta_joke`, predicted `hot_take`: A long anti-Embiid comment framed around "people in this thread" and media narratives.

   This exposes a label-design weakness. The comment really does contain a hot take about Embiid, but its framing is about fan/media discourse. A future taxonomy might split `meta_joke` into separate `meta_discourse` and `joke` labels.

## Sample Classifications

| Comment summary | Predicted label | Confidence | Notes |
|---|---|---:|---|
| OKC's net rating and lineup mixing explained why starters looked even. | `analysis` | 0.45 | Correct: it uses a stat and a causal explanation. |
| A rings/greatness comment mentions teammates and bad luck. | `analysis` | 0.38 | Correct but low confidence; the language is general. |
| A wingspan/vertical explanation of why OKC guards bothered Jokic. | `analysis` | 0.42 | Correct: specific basketball reasoning. |
| A long anti-Embiid media-narrative comment. | `hot_take` | 0.33 | Incorrect: the model focused on player criticism more than meta framing. |

The confidence scores are not well calibrated. Even correct predictions are often below 0.50, which suggests the classifier learned useful boundaries but not strong probability estimates.

## Reflection

The model learned surface signals better than intent. It learned that emotional phrases map to `reaction` and that thread/media words often map to `meta_joke`. It also learned that long comments with basketball nouns often map to `analysis`, which caused the main failure pattern: detailed hot takes were mislabeled as analysis.

What I intended was a classifier for discourse function. What the model partially learned was a classifier for style markers: length, basketball vocabulary, emotional words, and meta-community words. More hand-reviewed examples near the `analysis`/`hot_take` boundary would help most.

## Spec Reflection

The spec helped by forcing the label taxonomy before training. That made the final errors interpretable: when `hot_take` examples became `analysis`, I could connect the failure to the exact decision rule about whether evidence is strong enough.

The implementation diverged from the ideal process in annotation. Because I was finishing the full project in one workspace session, the dataset was collected and first-labeled with AI/rule assistance rather than a slow manual pass over 200 comments. I documented that limitation because it affects how much trust to place in the reported accuracy.

## AI Usage

1. Label design: I used AI assistance to turn the project brief into a concrete `r/nba` taxonomy with four labels and explicit edge-case rules. I revised the taxonomy to make the labels mutually exclusive and added the `reaction` vs. `meta_joke` boundary.

2. Dataset annotation: I used AI-authored rules in [scripts/collect_dataset.py](scripts/collect_dataset.py) to collect high-confidence examples from PullPush keyword searches. I reviewed samples and used model errors to identify where those labels were weak. This means the dataset is AI-assisted and should be treated as a first-pass project dataset, not a gold-standard annotation corpus.

3. Failure analysis: I used the wrong-prediction table to identify the main systematic error: comments with thin evidence but strong basketball vocabulary are often predicted as `analysis`.

## Files

- [planning.md](planning.md): planning document and label design.
- [data/takemeter_rnba_labeled.csv](data/takemeter_rnba_labeled.csv): labeled dataset.
- [scripts/collect_dataset.py](scripts/collect_dataset.py): public data collection and first-pass annotation.
- [scripts/train_takemeter.py](scripts/train_takemeter.py): DistilBERT fine-tuning and evaluation.
- [scripts/groq_baseline.py](scripts/groq_baseline.py): required zero-shot Groq baseline runner.
- [scripts/demo.py](scripts/demo.py): classify new comments with the saved model.
- [outputs/evaluation_results.json](outputs/evaluation_results.json): fine-tuned model metrics.
- [outputs/confusion_matrix.csv](outputs/confusion_matrix.csv): confusion matrix.
- [outputs/wrong_predictions.csv](outputs/wrong_predictions.csv): model errors for analysis.
