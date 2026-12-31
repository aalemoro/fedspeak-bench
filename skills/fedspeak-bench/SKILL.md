---
name: fedspeak-bench
description: Look up how small open language models score at reading Federal Reserve language (hawkish, dovish or neutral) and at recalling what the FOMC decided at each meeting since 1994, or get the FOMC's decisions on the federal funds target themselves, with the fedspeak-bench command-line tool. Use when the user asks about benchmarks of language models on central-bank or Fed text, about look-ahead bias or memorisation of FOMC decisions by a language model, about the history of changes of the federal funds target, or wants to put a local Ollama model through these tests.
license: MIT
compatibility: Requires Python 3.10 or later with pip and git. The recorded results need no network once installed; running a model needs an Ollama server on the same machine.
metadata:
  author: aalemoro
  version: "0.1.0"
---

# fedspeak-bench

A small benchmark with two parts. **Reading**: 496 sentences of the Federal Reserve labelled hawkish, dovish or neutral by people (Shah, Paturi and Chava 2023), and how often a classifier agrees with them. **Remembering**: what a model answers when asked what the FOMC decided at a meeting, given the day and no text, against the Federal Reserve's own record of 273 decisions since February 1994.

The results recorded so far ship with the package, so most questions are answered by a command that needs no network and no model.

## Install

```bash
pip install git+https://github.com/aalemoro/fedspeak-bench.git
fedspeak-bench --version
```

Use a virtual environment if the user has no preference. The install also fetches one more package from GitHub, `cbdiff`, whose word list is one of the baselines; there are no other dependencies.

## Which command answers the question

Add `--json` and read the JSON where the table shows it; the text form of the same command is shorter and is fine to quote to the user.

| The user asks | Run |
| --- | --- |
| Which model reads Fed language best? How much does the prompt matter? | `fedspeak-bench leaderboard --by-wording --json` |
| Is model A really better than the word list, or than model B? | `fedspeak-bench leaderboard --json` (intervals, and each line's difference from the word list) |
| Do these models remember what the FOMC decided? | `fedspeak-bench recalled --json` |
| In which years does a model get the decisions right? | `fedspeak-bench recalled --by-year` (text: one column for each model and question; in JSON the same counts are `score.by_year` of `recalled --json`, and `--by-year` changes nothing there) |
| What did the FOMC decide in a given year? | `fedspeak-bench decisions --year 2022 --json` |
| How many raises, holds and cuts in each year since 1994? | `fedspeak-bench decisions` |
| Everything as a page to open or send | `fedspeak-bench site DIR` (writes `DIR/index.html` and four JSON documents) |
| Score sentences of the user's own with the two baselines | `fedspeak-bench baselines --file FILE.csv --json` (columns `sentence`, `label`) |

The JSON documents are large. Print only what the question needs, for example:

```bash
fedspeak-bench recalled --json | python3 -c "import json,sys; [print(r['rank'], r['answers'], r['score']['decision']['right'], r['score']['decision']['interval'], 'balanced', r['score']['balanced'], 'said', {k: v['answered'] for k, v in r['score']['by_decision'].items()}) for r in json.load(sys.stdin)['tables'][0]['rows']]"
fedspeak-bench leaderboard --by-wording --json | python3 -c "import json,sys; [print(r['rank'], r['classifier'], round(r['mean'], 3), r['weighted_f1']) for r in json.load(sys.stdin)['tables'][0]['rows']]"
```

(`python3` is `python` on Windows.)

Where to look in the JSON:

- `leaderboard --by-wording --json`: `tables[0].wordings` (the names of the wordings) and `tables[0].rows[]` with `classifier` (here a plain string, such as `gemma3:4b` or `word list (cbdiff 0.1.0)`), `weighted_f1` (a figure for each wording; a baseline has the one key `none`), `mean`, `lowest`, `highest`. Rows are ordered by `mean`.
- `leaderboard --json`: `tables[0].rows[]` with `classifier` (here an object: `name`, `kind` model or baseline, `prompt.name` for the wording), `score` (`accuracy` and `accuracy_interval`, `weighted_f1` and `weighted_f1_interval`, `unreadable`, `by_label` with what was `answered`) and, for a model, `against_word_list`: `difference` is the model's weighted F1 minus the word list's on the same sentences, `interval` the 95% interval of that difference, and `separates` says only that the interval excludes zero, on either side. Look at the sign of `difference`: a line with `separates` true and a negative difference is worse than the word list.
- `recalled --json`: `tables[0].decisions` (how many, and how many raises, holds and cuts) and `tables[0].rows[]`. A row has `answers`, a string such as `gemma3:1b, plain`, and `score`: `decision` (`right`, `share`, `interval`), `decision_and_size`, `balanced`, `unreadable`, `by_decision` (for each of raise, hold and lower: `n`, how often it was `answered`, how often `right`) and `by_year`. A row of a model also has `classifier` (`name`, and the question in `prompt.name`) and `cutoff` (the answers up to and after the training cut-off the model's publisher states; `null` when none is stated). The two rows that need no model, `the meeting before` and `always "hold"`, have neither key.
- `decisions --json`: `decisions[]` with `first`, `last` (the days of the meeting), `kind`, `action` (raise, hold, lower), `basis_points` (unsigned: the direction is in `action`), `level` (the target afterwards, in percent, as text such as `2.00-2.25`) and `listed` (the day the Federal Reserve's table lists a change under; `null` for a hold).

Names you will meet. Wordings of the reading prompt: `paper` (the prompt of Shah, Paturi and Chava, word for word) and `definitions`, `definitions-dnh`, `definitions-nhd` (one text that defines the three labels, naming them in three different orders). Questions about the decisions: `plain` and `recall` (the second says a fact is asked for, not a forecast, and names the three decisions in another order). Intervals are 95%: Wilson for accuracy and for shares of decisions, bootstrap percentile for F1 and for differences.

## Running a model the user has in Ollama

Only when the user asks for it: it takes minutes to hours on a CPU.

```bash
fedspeak-bench recall --model qwen2.5:0.5b --json
fedspeak-bench read --model qwen2.5:0.5b --json
```

`recall` asks 273 short questions and needs nothing but the Ollama server on this machine. `read` first downloads the labelled sentences from Hugging Face (about 1 MB, licence CC BY-NC 4.0: non-commercial use, with credit to the authors); say so before running it. Both refuse an address that is not this machine. If no server answers, the command exits with status 1 and says how to start one.

## When reporting an answer

- Give the interval with the figure. To say that a model is better or worse than the word list, `against_word_list.separates` must be true and the sign of `difference` must say which. A difference of a few hundredths is not a ranking: the same model, asked again on another processor, changed up to 40 of its 496 answers (the repeated runs are in the `repeats` folder of the repository, counted by the tool's `compare` command).
- Name the wording or the question. The same model scores very differently across wordings; quote the mean, or the figure with its wording, never the best figure alone.
- Set a model beside the answers that need no model: the word list and the majority class for reading; always "hold" and the decision of the meeting before for remembering. A model that says "hold" to everything gets 180 of 273 right, so before calling a model the best at remembering, look at what it answered (`by_decision`) and at `balanced`, which is 0.333 for any one answer given to everything.
- Say what was run: small open models (0.5 to 7.6 billion parameters) on a CPU, one run a line. Nothing here says how a large or a hosted model does.
- A low count in `recalled` does not show that a model has no knowledge of the period; a high one would show that it has.
- These are research figures. They are not a trading signal and not investment advice; do not present them as either.

## The same over the Model Context Protocol

If the agent can use MCP servers, `fedspeak-bench mcp` serves four read-only tools over stdio (`leaderboard`, `recalled`, `decisions`, `classify`). It needs the extra and Python 3.11 or later:

```bash
pip install "fedspeak-bench[mcp] @ git+https://github.com/aalemoro/fedspeak-bench.git"
```
