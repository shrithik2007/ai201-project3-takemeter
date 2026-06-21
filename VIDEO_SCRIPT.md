# TakeMeter Demo Video Script

Target length: 3-5 minutes.

## 0:00-0:25 - Intro

"This is TakeMeter, a text classifier for public r/nba comments. The goal is not to judge whether a basketball opinion is true. The goal is to classify what kind of discourse the comment is contributing: analysis, hot take, reaction, or meta joke."

Show `README.md`, especially the label table.

## 0:25-1:00 - Dataset And Labels

"I collected 200 public r/nba comments through PullPush, balanced across four labels with 50 examples each. The hardest boundary was analysis versus hot take. My rule was: if the evidence still supports the claim after removing exaggeration, it is analysis. If the evidence is thin compared with the claim, it is a hot take."

Show `data/takemeter_rnba_labeled.csv`.

## 1:00-1:45 - Run Classifications

Open a terminal and run:

```bash
PYTHONPATH=work/pylibs python scripts/demo.py "OKC kept mixing Caruso into the Jokic matchup because it let them deny the post entry and keep help closer to the nail."
```

Say:

"This is a reasonable analysis prediction because the comment explains a tactical choice and gives a basketball reason."

Run:

```bash
PYTHONPATH=work/pylibs python scripts/demo.py "This thread is about to become a legacy debate speedrun."
```

Say:

"This should be meta_joke because the comment is about the discourse in the thread, not the actual game."

Run:

```bash
PYTHONPATH=work/pylibs python scripts/demo.py "The West is overrated every year. Knicks would stomp both of these teams."
```

Say:

"This one demonstrates a failure mode. I would label it hot_take because it is a broad unsupported claim, but the model tends to over-predict analysis when comments compare teams."

## 1:45-2:45 - Evaluation

Show the Evaluation section of `README.md`.

"On the held-out test set, the fine-tuned DistilBERT model reached 73.3 percent accuracy. Reaction was the cleanest label with perfect F1 on this small test set. Hot take was the weakest label, with recall of 0.29. The confusion matrix shows why: four hot takes were predicted as analysis."

Show the confusion matrix table.

## 2:45-3:35 - Error Analysis

Show `outputs/wrong_predictions.csv`.

"The main pattern is that the model learned style markers more than intent. Long comments with basketball vocabulary and causal language often become analysis, even when the argument is really a dramatic unsupported claim. The anti-Embiid example also shows that meta comments can contain real player criticism, which makes the label boundary messy."

## 3:35-4:10 - Baseline Comparison

Show `scripts/groq_baseline.py`.

"The Groq zero-shot baseline uses llama-3.3-70b-versatile on the exact same deterministic test split. It reached 66.7 percent accuracy, while the fine-tuned DistilBERT model reached 73.3 percent. Groq did better on hot takes, but it over-predicted reaction and struggled with meta jokes."

## 4:10-4:30 - Reflection

"The classifier partly learned the intended discourse categories, but it also learned shortcuts: emotional words, thread words, and basketball-specific vocabulary. The next improvement would be more manually reviewed boundary examples, especially hot takes that contain one stat or one tactical phrase but still function as unsupported claims."
