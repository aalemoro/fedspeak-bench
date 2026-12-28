<p align="center">
  <img src="docs/logo.svg" width="96" alt="fedspeak-bench logo: three bars leaning right, centre and left of an axis">
</p>

# fedspeak-bench

What do language models make of central-bank language? Two questions, kept apart:

- **Reading.** Given a sentence from an FOMC communication, does a classifier call it hawkish, dovish or neutral the way trained human annotators did?
- **Remembering.** Given only a meeting date and no text, does a model already know what the FOMC decided? Where it does, a "forecast" of that decision by the same model is recall, not prediction.

The floor for the reading part, on the 496 test sentences of Shah, Paturi and Chava (2023):

<!-- checked: live -->
```console
$ fedspeak-bench baselines
496 sentences, the test split of gtfintechlab/fomc_communication: 135 dovish, 114 hawkish, 247 neutral

classifier                accuracy              macro F1              weighted F1           unreadable
majority class (neutral)  0.498 [0.454, 0.542]  0.222 [0.207, 0.234]  0.331 [0.281, 0.379]           0
word list (cbdiff 0.1.0)  0.619 [0.575, 0.661]  0.574 [0.524, 0.620]  0.608 [0.562, 0.652]           0

Intervals: 95%; Wilson for accuracy, bootstrap percentile for F1 (2,000 resamples, seed 0).
Majority class: the most frequent label of the train split (1,984 sentences).
Word list: more hawkish than dovish phrases, or the reverse; level or none is neutral. No phrase in 294 of 496 sentences (SHA-256 of the list f4b1a2f18e3b).
```

Any language model scored here has to clear the second line before its score means much. This split happens to be the word list's best of the paper's three: see [Beside the published figures](#beside-the-published-figures), where the paper's figure for zero-shot ChatGPT is also recomputed from the authors' files (0.5868, as published).

## Try it

One command to install, one to run. The second needs no network and no dataset: it scores 24 sentences that ship with the package.

```console
$ pip install git+https://github.com/aalemoro/fedspeak-bench.git
```

<!-- checked: offline -->
```console
$ fedspeak-bench baselines --sample
24 sample sentences written for fedspeak-bench (not from the dataset): 8 dovish, 6 hawkish, 10 neutral

classifier                accuracy              macro F1              weighted F1           unreadable
majority class (neutral)  0.417 [0.245, 0.612]  0.196 [0.115, 0.256]  0.245 [0.072, 0.481]           0
word list (cbdiff 0.1.0)  0.792 [0.595, 0.908]  0.789 [0.585, 0.935]  0.794 [0.620, 0.934]           0

Intervals: 95%; Wilson for accuracy, bootstrap percentile for F1 (2,000 resamples, seed 0).
Majority class: the most frequent label of these same sentences.
Word list: more hawkish than dovish phrases, or the reverse; level or none is neutral. No phrase in 9 of 24 sentences (SHA-256 of the list f4b1a2f18e3b).
```

Those 24 sentences were written for this repository to show the format and exercise the code. They are easier than the real ones, and a score on them says nothing about a classifier: look at the width of the intervals.

## Status

Started on 27 December 2026 and under construction. What exists today:

- the labelled sentences, downloaded on first use and checked against recorded checksums;
- two baselines that need no model: the majority class and a word list;
- accuracy, macro F1 and weighted F1, each with a 95% interval;
- the rule that reads a model's reply as a label, and the replies of ChatGPT that the paper's authors publish, scored with it on the paper's three test splits;
- text and JSON output, tests, CI on Linux and Windows.

**No language model has been run by this project yet**: the only model answers scored so far are those published with the paper in 2023. The remembering part has not been started. The plan is in [ROADMAP.md](ROADMAP.md). Research and education only; nothing here is investment advice.

## Install

Python 3.10 or later, and `git` (pip uses it to fetch the two packages).

```console
$ pip install git+https://github.com/aalemoro/fedspeak-bench.git
```

This also installs [cbdiff](https://github.com/aalemoro/central-bank-diff), whose word list is one of the baselines, from GitHub at a fixed commit. There are no other dependencies: the rest is the standard library.

## Quick start

Download the sentences, and the answers of ChatGPT that the paper's authors publish for their test sentences. This is done once: about 1.2 MB in five files, kept in a cache directory.

<!-- checked: live -->
```console
$ fedspeak-bench fetch
gtfintechlab/fomc_communication at revision 6b0283f55f00

train  1,984 sentences: 515 dovish, 492 hawkish, 977 neutral, 1996 to 2022
      ~/.cache/fedspeak-bench/gtfintechlab/fomc_communication/6b0283f55f0005a6d38d49f271d795c21fccc1a3/train.csv
      SHA-256 3c9ec066b7bbdedc60d553b48e74ae6ca36715b5de2f9000a82e76e909bd76b7 (as recorded)
test     496 sentences: 135 dovish, 114 hawkish, 247 neutral, 1996 to 2022
      ~/.cache/fedspeak-bench/gtfintechlab/fomc_communication/6b0283f55f0005a6d38d49f271d795c21fccc1a3/test.csv
      SHA-256 c4b6a660a3cd67f940f59b1b77fc4d2f1b99e56c94eaf54b9298a37647ecfbac (as recorded)

gtfintechlab/fomc-hawkish-dovish at commit 98646987452b: ChatGPT's answers to the test sentences

split 5768     496 sentences: 129 dovish, 122 hawkish, 245 neutral
      ~/.cache/fedspeak-bench/gtfintechlab/fomc-hawkish-dovish/98646987452b326507479cf641571b33814bb73f/llm_prompt_test_labels/chatgpt_lab-manual-split-combine_5768.csv
      SHA-256 af18836a0aa6d55496d9e7bb7a4867c4562180bd6c28d2c8bb44f56edf3e6e5d (as recorded)
split 78516    496 sentences: 129 dovish, 138 hawkish, 229 neutral
      ~/.cache/fedspeak-bench/gtfintechlab/fomc-hawkish-dovish/98646987452b326507479cf641571b33814bb73f/llm_prompt_test_labels/chatgpt_lab-manual-split-combine_78516.csv
      SHA-256 85ef13aa2d93e4769f7b5b610561374a1583046a1735b2edede6726c1ad1c883 (as recorded)
split 944601   496 sentences: 136 dovish, 115 hawkish, 245 neutral
      ~/.cache/fedspeak-bench/gtfintechlab/fomc-hawkish-dovish/98646987452b326507479cf641571b33814bb73f/llm_prompt_test_labels/chatgpt_lab-manual-split-combine_944601.csv
      SHA-256 55a29e96a287112ff87b4115ad55474d6a99b7b000d1dbcc9c9129f99fd13f08 (as recorded)

Licence: CC BY-NC 4.0. Non-commercial use only; credit the authors:
Shah, Agam, Suvan Paturi, and Sudheer Chava (2023). Trillion Dollar Words: A New Financial Dataset, Task & Market Analysis. Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), 6664-6679. doi:10.18653/v1/2023.acl-long.368
```

Score the baselines (the output at the top of this page), then see where each one goes wrong:

<!-- checked: live -->
```console
$ fedspeak-bench baselines --by-label
496 sentences, the test split of gtfintechlab/fomc_communication: 135 dovish, 114 hawkish, 247 neutral

classifier                accuracy              macro F1              weighted F1           unreadable
majority class (neutral)  0.498 [0.454, 0.542]  0.222 [0.207, 0.234]  0.331 [0.281, 0.379]           0
word list (cbdiff 0.1.0)  0.619 [0.575, 0.661]  0.574 [0.524, 0.620]  0.608 [0.562, 0.652]           0

classifier                label      gold  answered  precision  recall     F1
majority class (neutral)  dovish      135         0      0.000   0.000  0.000
majority class (neutral)  hawkish     114         0      0.000   0.000  0.000
majority class (neutral)  neutral     247       496      0.498   1.000  0.665
word list (cbdiff 0.1.0)  dovish      135        79      0.722   0.422  0.533
word list (cbdiff 0.1.0)  hawkish     114       110      0.491   0.474  0.482
word list (cbdiff 0.1.0)  neutral     247       307      0.638   0.794  0.708

Intervals: 95%; Wilson for accuracy, bootstrap percentile for F1 (2,000 resamples, seed 0).
Majority class: the most frequent label of the train split (1,984 sentences).
Word list: more hawkish than dovish phrases, or the reverse; level or none is neutral. No phrase in 294 of 496 sentences (SHA-256 of the list f4b1a2f18e3b).
```

The word list answers "neutral" 307 times out of 496, and in 294 of those sentences it has nothing to count: it finds no phrase it knows. It reads about two sentences in five. When it does call a sentence dovish it is right 72% of the time, but it finds fewer than half of the dovish sentences; its hawkish calls are right about half the time.

Score a file of your own in the same way. It needs a `sentence` column and a `label` column (0, 1, 2 or `dovish`, `hawkish`, `neutral`):

<!-- checked: offline -->
```console
$ fedspeak-bench baselines --file examples/my-sentences.csv
4 sentences from examples/my-sentences.csv: 1 dovish, 1 hawkish, 2 neutral

classifier                accuracy              macro F1              weighted F1           unreadable
majority class (neutral)  0.500 [0.150, 0.850]  0.222 [0.000, 0.333]  0.333 [0.000, 1.000]           0
word list (cbdiff 0.1.0)  0.750 [0.301, 0.954]  0.778 [0.133, 1.000]  0.750 [0.250, 1.000]           0

Intervals: 95%; Wilson for accuracy, bootstrap percentile for F1 (2,000 resamples, seed 0).
Majority class: the most frequent label of these same sentences.
Word list: more hawkish than dovish phrases, or the reverse; level or none is neutral. No phrase in 1 of 4 sentences (SHA-256 of the list f4b1a2f18e3b).
```

The outputs on this page that come from the dataset were printed by the `Live data` workflow on 27 December 2026. That workflow runs the commands as written and fails when what they print differs from this page.

## Beside the published figures

Shah, Paturi and Chava (2023) report weighted F1 as the mean of three random 80:20 splits (their Table 5, column "Combined-S"). Their repository also holds, for each split, the test sentences with their labels and the reply of ChatGPT-3.5-Turbo to each. That allows two things: recomputing one of the paper's figures from the authors' own files, and scoring the baselines on the same three splits.

<!-- checked: live -->
```console
$ fedspeak-bench published
The test sentences of the paper's three splits, with ChatGPT's answers as its authors publish them
(gtfintechlab/fomc-hawkish-dovish at 98646987452b, llm_prompt_test_labels/)

classifier                    split   sentences  accuracy              weighted F1           unreadable
ChatGPT-3.5-Turbo, zero-shot  5768          496  0.631 [0.588, 0.672]  0.602 [0.555, 0.648]           0
ChatGPT-3.5-Turbo, zero-shot  78516         496  0.597 [0.553, 0.639]  0.570 [0.522, 0.616]           0
ChatGPT-3.5-Turbo, zero-shot  944601        496  0.619 [0.575, 0.661]  0.589 [0.541, 0.635]           0
word list (cbdiff 0.1.0)      5768          496  0.573 [0.529, 0.615]  0.557 [0.510, 0.603]           0
word list (cbdiff 0.1.0)      78516         496  0.577 [0.533, 0.619]  0.561 [0.514, 0.605]           0
word list (cbdiff 0.1.0)      944601        496  0.615 [0.571, 0.657]  0.604 [0.559, 0.648]           0
majority class (neutral)      5768          496  0.494 [0.450, 0.538]  0.327 [0.277, 0.374]           0
majority class (neutral)      78516         496  0.462 [0.418, 0.506]  0.292 [0.246, 0.338]           0
majority class (neutral)      944601        496  0.494 [0.450, 0.538]  0.327 [0.277, 0.374]           0

weighted F1, mean of the three splits    here   paper
majority class (neutral)               0.3150       -
rule-based                                  -  0.5165
ChatGPT-3.5-Turbo, zero-shot           0.5868  0.5868
word list (cbdiff 0.1.0)               0.5739       -
RoBERTa-large, fine-tuned                   -  0.7113

Paper: Shah, Paturi and Chava (2023), Table 5, column Combined-S.
Split 944601 is the one on Hugging Face: 496 of its 496 test sentences are in the published file, 2 of them with another label there.
Against the Hugging Face labels, ChatGPT's answers on split 944601 score 0.589 [0.542, 0.636].
Intervals: 95%; Wilson for accuracy, bootstrap percentile for F1 (2,000 resamples, seed 0).
Majority class: the most frequent label of each split's own test sentences.
```

What this shows:

- **The paper's figure for zero-shot ChatGPT is reproduced**: 0.5868 here, 0.5868 in the paper. The replies are the authors'; reading each reply as a label and scoring it is done here.
- **The word list sits between the paper's two untrained classifiers.** Its mean is 0.574, against 0.5165 for the paper's rule-based dictionary and 0.5868 for zero-shot ChatGPT. ChatGPT is ahead on two splits and the word list on one. The paired comparison below does not separate them on any split; both are well below the fine-tuned model (0.7113).
- **The split on Hugging Face flatters the word list.** It scores 0.604 there, and 0.557 and 0.561 on the other two. The figure at the top of this page is its best of three.
- **The two homes of the data disagree on two labels.** All 496 test sentences of the Hugging Face split are in the published file of seed 944601, two of them with another label. The word list scores 0.608 against one set of labels and 0.604 against the other.

Overlapping intervals do not say whether two classifiers differ, because both answered the same sentences and an easy sentence is easy for both. `--paired` draws the sentences again with both answers and gives an interval for the difference itself:

<!-- checked: live -->
```console
$ fedspeak-bench published --paired
Weighted F1 on the same sentences: ChatGPT-3.5-Turbo, zero-shot minus word list (cbdiff 0.1.0)

split   sentences  ChatGPT  word list  difference
5768          496    0.602      0.557  +0.045 [-0.007, +0.100]
78516         496    0.570      0.561  +0.009 [-0.045, +0.063]
944601        496    0.589      0.604  -0.015 [-0.067, +0.039]

Both answer the same sentences, so the sentences are drawn again with both answers (2,000 resamples, seed 0); the intervals are 95% percentile intervals.
An interval that contains 0 does not separate the two: 0 of 3 splits separate them.
```

A counted word list of 2026 and a general language model of 2023, asked without examples, cannot be told apart on this task with 496 sentences. That is the bar a model has to clear here to show that it reads Fed language better than counting phrases does.

What to keep in mind:

- **Three splits are not three samples.** Each is a random fifth of the same 2,480 sentences, so they overlap. Averaging them is the paper's convention, not a way to narrow the intervals.
- **Two figures are copied.** The rule-based and RoBERTa-large figures come from the paper and were not recomputed.
- **Replies of May 2023.** The paper's calls to `gpt-3.5-turbo` were made on 3 and 4 May 2023 at temperature 0. They say nothing about a model of today.
- **The rule that reads a reply was changed once, after a first result.** Its first version wanted a first line that names one label only. It called 19 of the 1,488 replies unreadable and gave a mean of 0.5821. Every reply in these files opens with a label word, so those 19 name a second label further along the same line, of the kind "NEUTRAL. The sentence is neither hawkish nor dovish". The rule now takes a label that opens the reply and stands alone. The change was made on how replies begin, not on whether they are right, and the figure then matched the paper's.
- **A word list written in 2026.** cbdiff's list was written in December 2026 from the wording of FOMC statements and ECB decisions, which are not in this dataset (it holds minutes, press conferences and speeches). It was never fitted to these sentences or their labels, but it was written with today's knowledge of how the Fed spoke from 1996 to 2022.

## Commands

| Command | What it does |
| --- | --- |
| `fedspeak-bench fetch` | Downloads the dataset's two files and the three files of published answers into the cache, checks their SHA-256 and prints what they hold. |
| `fedspeak-bench baselines` | Scores the majority class and the word list against the human labels. |
| `fedspeak-bench published` | Scores the answers of ChatGPT that the paper's authors publish, and the two baselines, on the paper's three test splits, and sets the means beside the paper's figures. |
| `fedspeak-bench read` | Asks a model held by an Ollama server on this machine for the label of every sentence, and scores its replies beside the two baselines. |
| `fedspeak-bench leaderboard` | Prints the recorded results, best first. Without options these are the files that ship with the package: no network and no model needed. |
| `fedspeak-bench --version` | Prints the version. |

Which sentences, for `baselines` and `read`:

| Option | Meaning |
| --- | --- |
| `--split test\|train\|all` | Which sentences of the dataset. Default: `test`. |
| `--file CSV` | Score a file of your own instead (columns `sentence` and `label`; `year` is optional). |
| `--sample` | Score the 24 sentences that ship with the package. |
| `--limit N` | Only the first N of those sentences. |

Options of `read`:

| Option | Meaning |
| --- | --- |
| `--model NAME` | The model, as `ollama list` names it. Required. |
| `--prompt paper\|definitions` | Which wording of the package to ask in. Default: `paper`. |
| `--prompt-file FILE` | A wording of your own: a text file with `{sentence}` where the sentence goes. |
| `--host ADDRESS` | Where Ollama listens. Default: `$OLLAMA_HOST`, else `127.0.0.1:11434`. Only this machine: another address is refused. |
| `--max-tokens N` | Longest reply, in tokens. Default: 48. |
| `--model-seed N` | Seed sent with every request. Default: 1. |
| `--save DIR` | Also write the answers and the score as a results file in DIR. `baselines` takes it too. |

Options of `leaderboard`:

| Option | Meaning |
| --- | --- |
| `--results DIR` | Read the results files of DIR instead of the package's. |
| `--recompute` | Score every file's answers again against the labels of its sentences (the dataset is downloaded on first use) and fail if a stored figure differs. |

Scores and output, for `baselines`, `published` and `read`:

| Option | Meaning |
| --- | --- |
| `--by-label` | `baselines` only: add precision, recall and F1 of each label. |
| `--paired` | `published` only: print instead how far ChatGPT and the word list are apart on the same sentences. |
| `--resamples N`, `--seed N` | Bootstrap resamples (default 2,000) and seed (default 0) of the F1 intervals. |
| `--json` | Print JSON instead of text. Every command takes it. |

The cache, for every command that reads the dataset:

| Option | Meaning |
| --- | --- |
| `--cache-dir DIR` | Where downloaded files are kept. Default: `$FEDSPEAK_BENCH_CACHE_DIR`, else `$XDG_CACHE_HOME/fedspeak-bench`, else `~/.cache/fedspeak-bench`. |
| `--offline` | Use the cache only; fail if a file is missing. |
| `--refresh` | Download again even if a file is cached. |

Exit status: 0 on success; 1 when the sentences cannot be had or read, when Ollama does not answer or does not hold the model, or when a results file does not hold together; 2 on a usage error.

### JSON

Every command prints everything it knows as JSON, for scripts and for coding agents:

```console
$ fedspeak-bench baselines --sample --json
$ fedspeak-bench published --json
```

The document of `baselines` has `sentences` (where they come from, how many, the count of each label), `classifiers` (for each: `accuracy`, `macro_f1`, `weighted_f1`, each with its `_interval`, the number of `unreadable` answers, and `by_label` with `gold`, `answered`, `correct`, `precision`, `recall`, `f1`) and `intervals` (level, method, resamples, seed). The word list is named by cbdiff's version and by the SHA-256 of the list. The document of `published` has the same scores per classifier and split, the means, the paper's figures and the comparison of the two sets of labels.

## How it works

**The labels.** The paper's annotation guide, in its words: dovish is "any sentence that indicates future monetary policy easing", hawkish "any sentence that would indicate a future monetary policy tightening", neutral "those with mixed sentiment, indicating no change in the monetary policy", together with sentences that are not about the policy stance. Two annotators labelled each sentence. The files store the labels as 0, 1 and 2, in that order.

**The sentences.** 2,480 sentences from FOMC meeting minutes (1,132), press conferences (322) and speeches (1,026), 1996 to 2022. The paper's authors kept sentences that contain a word of the dictionary of Gorodnichenko, Pham and Talavera, and split some of them at words such as "but" and "however"; this is their "Combined-S" set. The files are read from Hugging Face at one fixed revision. A download whose SHA-256 is not the recorded one is not kept, and a cached file that has changed is refused, so that two people who run a command score the same rows.

**Naming a sentence.** A sentence is named by its split and its row (`test:17`). The files' own `index` column restarts for each of the three kinds of document, so the same number occurs more than once.

**The scores.** Accuracy is the share of answers equal to the human label. F1 is computed per label and averaged two ways: *macro* is the plain mean over the three labels, *weighted* weights each label by how often it occurs. The paper reports the weighted figure. The figures follow the definitions of scikit-learn's `f1_score`, and the tests pin them on answers small enough to work out by hand.

**Unreadable answers.** A classifier may fail to give an answer that can be read as one of the three labels. Such an answer is wrong: it stays in every denominator, and its count is printed in the last column. The two baselines always answer, so the column is 0 for now; it is there for the language models.

**The intervals.** For accuracy, the Wilson score interval. For F1, a percentile bootstrap: the answers are drawn again with replacement 2,000 times and the score is recomputed each time. The seed is fixed, so the same input gives the same interval. For the difference between two classifiers on the same sentences, the sentences are drawn again together with both answers, and the difference is recomputed each time.

**Reading a reply.** A model answers in prose, so a rule turns its reply into a label, and the rule is part of the measurement. In order: a label word that opens the reply and stands alone (end of the line or punctuation after it) is the answer; otherwise the first line that is not empty, if it names exactly one label; otherwise the whole reply, if it names exactly one; otherwise the reply is unreadable. "Hawkish or neutral" is unreadable. The rule does not understand negation: "Not hawkish." is read as hawkish. It is in `src/fedspeak_bench/answers.py`, with its tests.

**Majority class.** The most frequent label of the train split (neutral, 977 of 1,984), given as the answer to everything.

**Word list.** [cbdiff](https://github.com/aalemoro/central-bank-diff) counts hawkish and dovish phrases: a term such as "inflation" or "unemployment rate" with a modifier of its topic such as "elevated" or "edged up" in the same clause. The answer is the side with more phrases, and neutral when they are level, which includes finding none.

## Why a second part on remembering

A language model that has read the news up to its training cut-off may know what happened next. Asked to "forecast" from a 2019 text, it can answer from memory. The second part of this benchmark will measure how much of the FOMC's record a model recalls from the date alone, year by year, against its stated cut-off. The papers it builds on, each read before being cited here:

- **Glasserman and Lin (2023)** study trading signals that GPT-3.5 draws from news headlines. They name two problems in backtests that overlap the model's training period: a look-ahead bias, because the model may know the returns that followed, and a distraction effect from what it knows about the company. With company names replaced by a placeholder, the headlines do better in their in-sample period (January 2015 to September 2021); after the model's training data ends, look-ahead bias is no longer a concern.
- **Sarkar and Vafa (2024)** show the bias directly. Given earnings calls from September to November 2019 and asked for the risks of 2020, Llama 2 mentions "COVID-19" in 6.8% of its answers although it was told to use only earlier information (12.2% without that instruction). GPT-4 guesses the year of calls whose dates were removed and recovers many of the removed company names. Their conclusion is that prompting alone does not solve the problem. They recommend models trained only on text from before the period studied and, at the least, reporting results before and after the model's cut-off separately.
- **Lopez-Lira, Tang and Zhu (2025)** find that GPT-4o recalls index levels, macroeconomic figures and the dates of headlines from its training period with high accuracy and recalls nothing after it; that telling the model to respect an earlier cut-off does not stop the recall; and that masking names and dates fails because the model reconstructs them. They conclude that such forecasts can be evaluated only on data after the cut-off.
- **Shah, Paturi and Chava (2023)** note the same issue in their own setting: a random split puts sentences of every year in both train and test. They repeat the exercise with a split by time (train on 1996 to 2019, test on 2020 to 2022) and get 0.7114 against 0.7113.

## Limitations

- **No model has been run here.** The only language-model answers scored are ChatGPT's of May 2023, as the paper's authors publish them. Running open models locally is the next step.
- **One test split.** 496 sentences give intervals about nine points wide. Differences smaller than that between two classifiers are not findings.
- **One reference.** "Right" means agreeing with the labels of one team of annotators, who report agreeing with each other on about 91% of the split sentences before resolving their differences. The neutral class is by its definition a mix of "signals both ways" and "not about the policy stance".
- **Sentences without their context.** A sentence is classified alone. The annotators' guide and the paper's sampling shaped what counts as hawkish; a different guide would give different labels.
- **English, the Federal Reserve, 1996 to 2022.** Nothing here speaks for other central banks, other languages or later years.
- **Which sentences.** `baselines` reads the split on Hugging Face (seed 944601). `published` reads the test sentences of all three splits from the files of ChatGPT's answers. The paper's train files for the other two splits and its breakdown by kind of document are not read.
- **The word list was not written for this.** It was made for policy statements and finds no phrase at all in 294 of the 496 test sentences (1,494 of all 2,480). It ignores negation ("does not expect to raise"), tense and who is speaking; cbdiff's README lists what it misreads.
- **No link to markets.** A score here says how often a classifier agrees with human labels. It says nothing about returns, and nothing here is a trading signal.

## Data sources and licences

- **Sentences and labels**: Shah, Paturi and Chava (2023), published by the authors as the Hugging Face dataset [`gtfintechlab/fomc_communication`](https://huggingface.co/datasets/gtfintechlab/fomc_communication) under **CC BY-NC 4.0**: non-commercial use, with credit. This repository does not contain or redistribute them. They are downloaded to your machine when you run a command, and the tests use rows written for them. If you use the data, cite the paper.
- **ChatGPT's replies to the test sentences**: the same authors' repository [`gtfintechlab/fomc-hawkish-dovish`](https://github.com/gtfintechlab/fomc-hawkish-dovish), folder `llm_prompt_test_labels`, read at one fixed commit. The paper states CC BY-NC 4.0 for its data, models and code. Not stored here either.
- **Word list**: [cbdiff](https://github.com/aalemoro/central-bank-diff), MIT.
- **Sample sentences** (`src/fedspeak_bench/sample.csv`, `examples/my-sentences.csv`): written for this repository, MIT like the code.

The code sends nothing anywhere. Its only network use is the download of those five files, from huggingface.co and raw.githubusercontent.com.

## References

- Glasserman, Paul, and Caden Lin (2023). "Assessing Look-Ahead Bias in Stock Return Predictions Generated By GPT Sentiment Analysis." [arXiv:2309.17322](https://arxiv.org/abs/2309.17322).
- Gorodnichenko, Yuriy, Tho Pham, and Oleksandr Talavera (2023). "The Voice of Monetary Policy." *American Economic Review* 113(2), 548-584. First circulated as [NBER Working Paper 28592](https://www.nber.org/papers/w28592) (2021). Named here because the dataset's sentences were selected with its dictionary; not otherwise used.
- Lopez-Lira, Alejandro, Yuehua Tang, and Mingyin Zhu (2025). "The Memorization Problem: Can We Trust LLMs' Economic Forecasts?" [arXiv:2504.14765](https://arxiv.org/abs/2504.14765).
- Sarkar, Suproteem K., and Keyon Vafa (2024). "Lookahead Bias in Pretrained Language Models." Working paper, Harvard University; the version of 28 June 2024 was read, in the [copy on the NBER conference site](https://conference.nber.org/conf_papers/f205530/f205530.pdf).
- Shah, Agam, Suvan Paturi, and Sudheer Chava (2023). "Trillion Dollar Words: A New Financial Dataset, Task & Market Analysis." *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 6664-6679. [doi:10.18653/v1/2023.acl-long.368](https://doi.org/10.18653/v1/2023.acl-long.368).

## Development

```console
$ git clone https://github.com/aalemoro/fedspeak-bench.git
$ cd fedspeak-bench
$ pip install -e ".[dev]"
$ pytest
```

The tests need no network. CI runs them, and the commands of this page that work offline, on Linux (Python 3.10 and 3.12) and Windows at every push. The commands that download the dataset are run by the `Live data` workflow, started by hand; it also lists what the dataset's two homes hold, so that a change there is seen.

## Licence

MIT. Copyright (c) 2026 Alessandro Gaudio. See [LICENSE](LICENSE). The dataset has its own licence, above.

Built with AI assistance.
