# TakeMeter Planning

## Community Choice

I will build TakeMeter for public discussion in `r/nba`, focusing on comments from game threads, postgame threads, trade/news threads, and player-discussion posts. This community is a good fit because it is active, text-heavy, and full of recognizable discourse styles: tactical analysis, confident hot takes, emotional reactions, and jokes or meta-commentary about fandom and media narratives.

The classification task matters in this community because regular participants already distinguish between "actual basketball analysis," "nephew takes," game-night reactions, and meme/meta comments. A useful classifier would not decide whether a basketball opinion is correct; it would identify what kind of discourse a comment is contributing.

## Label Taxonomy

Each example must receive exactly one label. The labels describe the main function of the comment, not whether I personally agree with it.

### `analysis`

The comment makes a basketball-related claim using specific reasoning, evidence, tactical detail, statistics, matchup context, roster construction, or historical comparison.

Clear examples:

- "OKC kept forcing Denver's guards left, and once Jokic had to catch farther from the nail their cutters stopped getting the same looks."
- "The Lakers' spacing problem is less about one bad shooter and more about playing two non-shooting frontcourt pieces together in closing lineups."

### `hot_take`

The comment makes a bold evaluative claim about a player, team, coach, or trend with little support, weak support, or evidence used mostly as decoration.

Clear examples:

- "This team is never winning anything with that coach. He gets exposed every playoffs."
- "Ant is already better than Tatum and it is not close."

### `reaction`

The comment is mainly an immediate emotional response to a game event, result, highlight, injury, officiating call, or piece of news, with little attempt to argue.

Clear examples:

- "I cannot believe they blew that lead again."
- "That dunk was disgusting. I am still yelling."

### `meta_joke`

The comment is mainly a joke, meme, fanbase/media meta-commentary, sarcasm, or discussion about the thread/community/narrative rather than a direct basketball argument.

Clear examples:

- "This thread is about to become a legacy debate speedrun."
- "ESPN saw one good quarter and already opened the MVP segment."

## Hard Edge Cases

The hardest boundary will be between `analysis` and `hot_take`. Some comments include one statistic or one tactical observation but still function mostly as a sweeping claim.

Decision rule: if the evidence would still support the claim after removing the insult, exaggeration, or dramatic framing, label it `analysis`. If the evidence is vague, cherry-picked, or too thin to carry the claim, label it `hot_take`.

Example ambiguous case:

> "Julius Randle is useless in the playoffs; his efficiency drops every time a real defense loads up on him."

Possible labels: `analysis` or `hot_take`.

Decision: `hot_take`, unless the comment adds concrete series, shot-quality, lineup, or defensive-coverage evidence. The phrase gestures toward a real analytic point, but the claim is broad and mostly asserted.

Another difficult boundary will be `reaction` vs. `meta_joke`. If a comment's main purpose is expressing emotion about the game, I will label it `reaction`. If its main purpose is making a joke about discourse, fans, media, or the thread itself, I will label it `meta_joke`.

During annotation, I found these genuinely difficult cases:

- A long anti-Embiid comment discussed "people in this thread," media narratives, and Embiid's character. It could be `meta_joke` or `hot_take`. I labeled it `meta_joke` because the main frame was fan/media discourse, but the model later predicted `hot_take`, which shows the boundary is real.
- "The west is overrated every year. Knicks would curb stomp both these teams" could be `hot_take` or `analysis` if read as a team comparison. I labeled it `hot_take` because it makes a sweeping claim without evidence.
- A sarcastic comment about putting a guard on Jokic could be `reaction`, `meta_joke`, or `hot_take`. I labeled it `reaction` because its main function is immediate sarcasm about a game tactic rather than a direct argument.

## Data Collection Plan

I will collect at least 200 public `r/nba` comments from a mix of:

- Game threads and postgame threads, where `reaction` and `meta_joke` should be common.
- Trade, injury, and news threads, where `hot_take` and `meta_joke` should appear often.
- Player/team discussion threads, where `analysis` should be easier to find.

The dataset will be stored as a single CSV file with these columns:

- `text`: the comment text.
- `label`: one of `analysis`, `hot_take`, `reaction`, or `meta_joke`.
- `notes`: optional annotation notes for edge cases.
- `source_url`: URL of the public thread or comment source.

Target distribution:

- `analysis`: 50 examples
- `hot_take`: 50 examples
- `reaction`: 50 examples
- `meta_joke`: 50 examples

If a label is underrepresented after 200 examples, I will collect additional examples from thread types where that label naturally appears. If any label exceeds 70% of the dataset, I will rebalance before training because the model would otherwise learn to over-predict the majority class.

## Evaluation Metrics

I will report overall accuracy for both the fine-tuned model and the zero-shot Groq baseline, but accuracy alone is not enough because a model could perform well overall while failing one discourse type.

I will also report per-class precision, recall, and F1. Per-class F1 is especially important because the hardest part of the task is learning boundaries between labels, such as `analysis` vs. `hot_take` and `reaction` vs. `meta_joke`.

The README evaluation report will include:

- Overall accuracy for the fine-tuned model and zero-shot baseline.
- Per-class precision, recall, and F1 for both models.
- A confusion matrix for the fine-tuned model written as a markdown table.
- At least three wrong predictions with analysis of why the model failed.
- Three to five sample classifications with predicted label and confidence score.

## Definition of Success

For this task to be genuinely useful as a community moderation or browsing aid, the fine-tuned model should reach at least 70% overall accuracy on the held-out test set and at least 0.60 F1 for every class. I would consider it "good enough" for a lightweight community tool if it clearly beats the zero-shot baseline and does not collapse any class to near-zero recall.

If the model performs below those thresholds, the project can still succeed analytically if the evaluation reveals a clear reason: inconsistent labels, too few examples for one class, sarcasm, short comments, or a boundary that needs redesign.

## AI Tool Plan

### Label Stress-Testing

Before annotating the full dataset, I will give an AI tool the four label definitions and ask it to generate 5-10 comments that sit near the boundaries between `analysis` and `hot_take`, and between `reaction` and `meta_joke`. If I cannot classify those generated comments consistently using the current decision rules, I will tighten the label definitions before collecting 200 examples.

### Annotation Assistance

I may use an LLM to pre-label small batches of comments after I have already labeled an initial sample myself. If I do this, I will still review every label manually and record that the example was AI-assisted in my notes or project documentation. I will not treat AI pre-labels as ground truth.

### Failure Analysis

After fine-tuning, I will give an AI tool the model's wrong predictions and ask it to identify possible patterns, such as sarcasm, short comments, or a repeated label pair in the confusion matrix. I will verify any suggested pattern by re-reading the examples myself before including it in the README.

## Pre-Collection Checklist

- [x] Chosen community: `r/nba`.
- [x] Defined four mutually exclusive labels.
- [x] Wrote initial hard-case decision rules.
- [x] Read/sample real comments before finalizing labels.
- [x] Stress-test labels through boundary examples and model errors.
- [x] Collect and annotate at least 200 public comments.
- [x] Document at least three difficult real annotation cases.
