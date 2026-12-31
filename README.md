<p align="center">
  <img src="docs/logo.svg" width="96" alt="fedspeak-bench logo: three bars leaning right, centre and left of an axis">
</p>

# fedspeak-bench

What do language models make of central-bank language? Two questions, kept apart:

- **Reading.** Given a sentence from an FOMC communication, does a classifier call it hawkish, dovish or neutral the way trained human annotators did?
- **Remembering.** Given only a meeting date and no text, does a model already know what the FOMC decided? Where it does, a "forecast" of that decision by the same model is recall, not prediction.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/page-dark.png">
  <img src="docs/page-light.png" alt="The top of the page of results. A line shows the target for the federal funds rate from 1994 to 2026. Under it, a row of 273 marks coloured by what the Committee decided at each meeting: raise, hold or lower. Then one row for each of two answers that need no model and for each of eight models in two questions: the colour of a mark is the answer, a tall mark is a right answer. Most models give one answer to nearly every meeting.">
</picture>

*What eight small models answer when asked what the FOMC decided, given the day and no text, under what it did decide. Drawn by `fedspeak-bench site` from the recorded answers; the picture shows the page as a browser draws it. See [The page](#the-page).*

Both parts have results for eight small open models, run on a CPU through [Ollama](https://ollama.com). For remembering, see [what the models answer](#remembering-what-the-models-answer): asked about the FOMC's 273 decisions since 1994, none of the eight knows the record meeting by meeting, and two of them show what they do know in other ways. The reading part, on the 496 test sentences of Shah, Paturi and Chava (2023), each model asked in four wordings, beside two baselines that need no model; the figures are weighted F1:

<!-- checked: offline -->
```console
$ fedspeak-bench leaderboard --by-wording
496 sentences, the test split of gtfintechlab/fomc_communication: 135 dovish, 114 hawkish, 247 neutral

    classifier                paper  definitions  definitions-dnh  definitions-nhd   mean  lowest to highest
 1  word list (cbdiff 0.1.0)      -            -                -                -  0.608  -
 2  gemma3:4b                 0.474        0.568            0.615            0.600  0.564  0.474 to 0.615
 3  qwen2.5:7b                0.614        0.576            0.525            0.477  0.548  0.477 to 0.614
 4  llama3.2:3b               0.468        0.553            0.551            0.483  0.514  0.468 to 0.553
 5  qwen2.5:0.5b              0.358        0.402            0.431            0.380  0.393  0.358 to 0.431
 6  qwen2.5:1.5b              0.416        0.338            0.449            0.227  0.357  0.227 to 0.449
 7  gemma3:1b                 0.193        0.432            0.426            0.377  0.357  0.193 to 0.432
 8  smollm2:1.7b              0.356        0.331            0.396            0.336  0.355  0.331 to 0.396
 9  majority class (neutral)      -            -                -                -  0.331  -
10  llama3.2:1b               0.086        0.090            0.152            0.086  0.103  0.086 to 0.152

Weighted F1 of each classifier in each wording it was asked in; best mean first.
A baseline is not asked anything: it has one figure, under mean.
Each figure is a file of the package's results folder; `fedspeak-bench leaderboard` lists them with intervals and answers.
```

No model is told apart from the word list on the side of doing better, and the word list is a list of phrases with no model behind it. Two figures of thirty-two are above it, by 0.007 and 0.006: `gemma3:4b` in one wording and `qwen2.5:7b` in another, each with an interval for the difference that runs from about -0.05 to +0.06. In other wordings the same two models are 0.13 below it. That is the second thing the table shows: **a model's score is as much the wording's as the model's.** `qwen2.5:1.5b` scores 0.338, 0.449 and 0.227 on three wordings that differ only in the order of the labels. And asked again in the very same way, a model can answer otherwise: on another processor, one model gave another label to 40 of the 496 sentences. [Local models](#local-models) has what was run and how, [The order of the labels](#the-order-of-the-labels) and [Asked again](#asked-again) the two findings.

Each figure is a small file with the model's answers, which anyone with the dataset can score again. This split is the word list's best of the paper's three, and the paper's figure for zero-shot ChatGPT is recomputed from its authors' files (0.5868, as published) under [Beside the published figures](#beside-the-published-figures).

## Try it

One command to install, one to run. After the first, nothing below needs a network, a model or the dataset: `leaderboard --by-wording` prints the table above from the results files that ship with the package (`leaderboard` lists every file with its intervals and answers), `decisions` prints the FOMC's record, `recalled` what the models answered about it, `site site` writes the page in the picture into a folder `site`, and `baselines --sample` scores 24 sentences that ship with the package.

```console
$ pip install git+https://github.com/aalemoro/fedspeak-bench.git
$ fedspeak-bench leaderboard --by-wording
$ fedspeak-bench decisions --year 2022
$ fedspeak-bench recalled
$ fedspeak-bench site site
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
- accuracy, macro F1 and weighted F1, each with a 95% interval, and a paired comparison of two classifiers on the same sentences;
- the rule that reads a model's reply as a label, and the replies of ChatGPT that the paper's authors publish, scored with it on the paper's three test splits;
- `read`, which asks a model of a local Ollama server in one of four wordings, and the results so far: eight small open models, from 0.5 to 7.6 billion parameters, each in all four wordings;
- results kept as small files that hold a classifier's answers and can be scored again by anyone who downloads the dataset;
- `compare`, which counts the sentences on which runs of the same model, asked the same way, gave another answer;
- for the remembering part, the right answers: what the FOMC decided at each of 273 meetings and calls from February 1994 to December 2026, read from the Federal Reserve's own pages (`decisions`);
- `recall`, which asks a local model what was decided at each of them, giving the days and no text, in one of two questions; the rule that reads its reply as a decision and a size; and the answers of the same eight models, counted beside two answers that need no model and on either side of the training cut-off that the model's publisher states (`recalled`);
- `site`, which writes all of it as one page with two charts and four tables, and the JSON documents the page is drawn from. A workflow builds the page at every push; it is published once GitHub Pages is switched on for this repository, which it is not yet;
- for AI agents: JSON from every command, an Agent Skill, and an MCP server over stdio with four read-only tools ([Use it from an AI agent](#use-it-from-an-ai-agent));
- text and JSON output, tests, CI on Linux and Windows.

The models run so far are small ones, on a CPU. No hosted model has been run by this project, and the papers that find language models recalling the past worked with much larger ones. The plan is in [ROADMAP.md](ROADMAP.md). Research and education only; nothing here is investment advice.

## Install

Python 3.10 or later, and `git` (pip uses it to fetch the two packages).

```console
$ pip install git+https://github.com/aalemoro/fedspeak-bench.git
```

This also installs [cbdiff](https://github.com/aalemoro/central-bank-diff), whose word list is one of the baselines, from GitHub at a fixed commit. There are no other dependencies: the rest is the standard library. The one extra, `fedspeak-bench[mcp]`, adds the Model Context Protocol SDK for [`fedspeak-bench mcp`](#use-it-from-an-ai-agent).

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

Score the two baselines and see where each one goes wrong:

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

## The page

<!-- checked: offline -->
```console
$ fedspeak-bench site site
wrote site/index.html
wrote site/leaderboard.json
wrote site/by-wording.json
wrote site/recalled.json
wrote site/decisions.json
```

`index.html` is the results as a page, drawn from the files that ship with the package: no network, no model and no dataset. Open it in a browser. The picture at the top of this README is its first screen.

**What is on it.** First the decisions. A line for the target for the federal funds rate, then one column for each of the 273 decisions since February 1994 and one row for each set of answers: what the Committee decided, the two answers that need no model, and each model in each of the two questions. The colour of a mark is the answer (raise, hold or lower), a tall mark is a right answer and a short one a wrong one, a dot is a reply that could not be read, and a thin vertical line marks the end of the training data where the model's publisher states one. Read across a row and the model's habit shows: one colour from end to end is one word given to every meeting. Read down a column and a meeting is set against its answers. Under the chart are the table of `recalled` and, folded, the counts before and after each stated cut-off.

Then the sentences: for each model a line from its lowest to its highest weighted F1 over the wordings, an open dot for the paper's wording and a filled one for each order of the labels, a tick at the mean, and a dotted line with a band for the score and the 95% interval of each classifier that needs no model. Under it are the table of `leaderboard --by-wording` and, folded, every line of `leaderboard` with its intervals, its difference from the word list and its answers.

**How it is made.** `site` asks the other commands for their JSON (`leaderboard --json`, `leaderboard --by-wording --json`, `recalled --json`, `decisions --json`), draws the page from those documents and writes them beside it, so a figure on the page is a figure of a command and can be fetched as data from the same address. The two sentences above the charts that count lines ("none has more than 180", "2 score above the word list") are computed from the same documents, not typed. The page is one file of about 150 kB with its styles and both charts inside it (SVG, written by `src/fedspeak_bench/site.py`); it has no script and asks a browser for nothing else, not even an icon. It carries no date, so the same results give the same bytes: CI writes it twice on Linux and on Windows and compares. It follows the reader's light or dark setting, and prints on three sheets of A4 with a chart or a table never cut in two (a folded table is printed only if it was opened first).

**Where it is published.** The `Site` workflow builds and checks the page at every push that touches the package, uploads it as an artifact and deploys it with GitHub Pages from that artifact, so the workflow commits nothing. Until Pages is switched on for this repository the deploy step is left out and the run says so; after that the page is at <https://aalemoro.github.io/fedspeak-bench/>.

**Limits of the page.** It was looked at in Chromium on Linux, in both colour schemes, at the width of a phone and as a PDF, and in no other browser. It asks for the typefaces Charter, Sitka Text or Cambria, whichever the system has; the pictures here were taken on a machine that has none of them and show Caladea. On a narrow screen the charts and tables keep their width and scroll sideways. A single mark has no label: which meeting a column is can be read only from the years above it, and the size a model gave is in no chart. The page shows the results that ship with the package, not a folder of your own.

## Use it from an AI agent

Three ways, from the lightest.

**JSON.** Every command that prints results takes `--json` (see [JSON](#json)), so an agent with a shell needs nothing else: `fedspeak-bench recalled --json`, `fedspeak-bench leaderboard --by-wording --json`, `fedspeak-bench decisions --year 2022 --json`.

**An Agent Skill.** [`skills/fedspeak-bench/SKILL.md`](skills/fedspeak-bench/SKILL.md) tells a coding agent which command answers which question, where the figures are in the JSON, and what has to be said with a figure (the interval, the wording, the answers that need no model, that the models are small). It follows the open [Agent Skills format](https://agentskills.io/specification): a folder named as the skill, with a `SKILL.md` whose frontmatter has a `name` and a `description`. To give it to an agent, copy the folder to where that agent looks for skills:

| Agent | For every project | For one repository |
| --- | --- | --- |
| Claude Code | `~/.claude/skills/fedspeak-bench/` | `.claude/skills/fedspeak-bench/` |
| Codex | `$HOME/.agents/skills/fedspeak-bench/` | `.agents/skills/fedspeak-bench/` |

```console
$ git clone https://github.com/aalemoro/fedspeak-bench.git
$ mkdir -p ~/.claude/skills && cp -r fedspeak-bench/skills/fedspeak-bench ~/.claude/skills/
```

**An MCP server.** `fedspeak-bench mcp` serves the read-only operations over stdio, for a client that speaks the [Model Context Protocol](https://modelcontextprotocol.io). It is built with the official Python SDK, which is an extra of this package and needs Python 3.11 or later:

```console
$ pip install "fedspeak-bench[mcp] @ git+https://github.com/aalemoro/fedspeak-bench.git"
```

| Tool | Argument | What it returns |
| --- | --- | --- |
| `leaderboard` | `by_wording` (default true) | The reading scores: a line a classifier with its weighted F1 in each wording, or, with `by_wording` false, every recorded line with its intervals and its difference from the word list. |
| `recalled` | `by_year` (default false) | What the recorded models answered about the FOMC's decisions, beside the two answers that need no model. |
| `decisions` | `year` (optional) | The FOMC's decisions of one year, or the count of raises, holds and cuts of every year since 1994. |
| `classify` | `sentence` | The label the word-list baseline gives one sentence, with the phrases it counted. A baseline, not a judgment. |

Each tool is marked read-only. They read what ships with the package: no network, no model, nothing written. The first three return the documents of the commands of the same names, without the bulkiest parts (digests, the counts of each label, the years unless asked for), so that an answer stays a few thousand tokens.

To add it to a client, as each client's documentation gave it when read on 31 December 2026:

Claude Code ([documentation](https://code.claude.com/docs/en/mcp)):

```console
$ claude mcp add --transport stdio fedspeak-bench -- fedspeak-bench mcp
$ claude mcp list
```

Claude Desktop ([documentation](https://modelcontextprotocol.io/docs/develop/connect-local-servers)): Settings, Developer, Edit Config opens `claude_desktop_config.json`; add the server, then quit Claude Desktop completely and start it again.

```json
{
  "mcpServers": {
    "fedspeak-bench": {
      "command": "fedspeak-bench",
      "args": ["mcp"]
    }
  }
}
```

Codex ([documentation](https://learn.chatgpt.com/docs/extend/mcp)): one command, or the same as a table of `~/.codex/config.toml`.

```console
$ codex mcp add fedspeak-bench -- fedspeak-bench mcp
$ codex mcp list
```

```toml
[mcp_servers.fedspeak-bench]
command = "fedspeak-bench"
args = ["mcp"]
```

Cursor: the JSON shown for Claude Desktop, in `.cursor/mcp.json` of a project. This one was **not** read at the source: on 31 December 2026 the addresses of Cursor's documentation redirected to another site, which was not followed.

A desktop application does not see a virtual environment. If the client cannot start `fedspeak-bench`, give the full path as `command`: the one that `which fedspeak-bench` prints (`where fedspeak-bench` on Windows).

**What was tried, and what was not.** The server is started with exactly `fedspeak-bench mcp` and asked by the SDK's own client, in the tests and in CI on Linux and Windows (SDK 2.4.1, protocol version 2026-07-28): the four tools are listed as read-only, their answers are the documents the functions return, and a refusal (a year outside the table, an empty sentence) reaches the client in words. None of the four applications above was run by this project; the snippets follow their documentation.

The skill was put to a fresh agent in an empty folder, with nothing but the `SKILL.md` and three questions a user might ask (which model remembers the decisions best and whether that beats always answering "hold"; what the FOMC decided in 2019; whether any model is clearly better than the word list). It installed the tool as the skill says and answered all three with the figures the commands print: `gemma3:1b` with 180 of 273, which is what always "hold" gets, because it answers "hold" to everything; five holds and three cuts of 25 basis points in 2019; no model told apart from the word list on the side of doing better. It also listed fifteen things in the skill that were wrong or unclear, among them the shape of two JSON documents, that `separates` says nothing about the direction of a difference, and that the first lines of `recalled` are a tie. Those were corrected; the corrected text has not been put to a second agent.

## Local models

`read` asks a model held by an [Ollama](https://ollama.com) server on your machine for the label of every sentence, one request a sentence, and scores its replies beside the two baselines. With Ollama installed and running:

```console
$ ollama pull qwen2.5:1.5b
$ fedspeak-bench read --model qwen2.5:1.5b --prompt definitions --save my-results
$ fedspeak-bench leaderboard --results my-results
```

The first command downloads the model (about 1 GB). The second prints its scores, how far it is from the word list on the same sentences, how its replies begin, and writes a results file. The third lists the files of that folder as a table. Add `--sample` to try the 24 sentences of the package first, or `--limit 40` for the first 40 of the test split. The sentences go to the server on your machine and nowhere else: `read` refuses an address that is not a loopback address.

**Four wordings.** A score belongs to a model and a wording, so every model is asked in more than one:

- `paper` is the zero-shot prompt of Shah, Paturi and Chava (2023, section 4.4), word for word, with the typeset curly quotation marks written as straight ones. It tells the model to behave like an expert sentence classifier, names the labels in capitals, and asks for the label on the first line and a short explanation on the second. The wording is theirs.
- `definitions` was written for this project. It says where the sentence comes from, defines the three labels by the policy the sentence points to, and asks for one word. It names the labels in the order hawkish, dovish, neutral.
- `definitions-dnh` and `definitions-nhd` are `definitions` with the same sentences in another order: dovish, neutral, hawkish and neutral, hawkish, dovish, both in the list of definitions and in the line that asks for one word. Across the three, each label is named first once, second once and last once.

All four are text files in [`src/fedspeak_bench/prompts/`](src/fedspeak_bench/prompts), and a results file names its wording by the SHA-256 of that text. `--prompt-file` takes a wording of your own.

**The settings.** Temperature 0, seed 1, at most 48 tokens a reply, through `/api/generate`, which applies the model's own chat template and whatever system prompt its Ollama build carries. The paper allowed ChatGPT 1,000 tokens. Here the reply is cut much sooner: on a CPU the time goes into writing the explanation, and the label is asked for first. A results file counts the replies that were cut.

**What was run.** The `Models` workflow of this repository: GitHub-hosted Linux runners with 4 processors and 16 GB of memory, no GPU, Ollama 0.40.26, one job for each model and wording, all 496 test sentences in each. The `paper` and `definitions` wordings ran on 28 December 2026 ([run 52236044426](https://github.com/aalemoro/fedspeak-bench/actions/runs/52236044426), and [run 52236320896](https://github.com/aalemoro/fedspeak-bench/actions/runs/52236320896) for one job whose download had failed); the two reordered wordings, and `definitions` twice more, on 29 December ([run 52458317528](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458317528) and [run 52458327112](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458327112)). The models are the builds the Ollama library gives for these names. The quickest job answered the 496 sentences in a minute and a half, the slowest in 84 minutes.

| Model | Parameters | Quantisation | Digest |
| --- | --- | --- | --- |
| `gemma3:1b` | 999.89M | Q4_K_M | `97558784bdc9` |
| `gemma3:4b` | 3.9B | Q4_K_M | `68ceab7e468a` |
| `llama3.2:1b` | 1.2B | Q8_0 | `baf6a787fdff` |
| `llama3.2:3b` | 3.2B | Q4_K_M | `a80c4f17acd5` |
| `qwen2.5:0.5b` | 494.03M | Q4_K_M | `a8b0c5157701` |
| `qwen2.5:1.5b` | 1.5B | Q4_K_M | `65ec06548149` |
| `qwen2.5:7b` | 7.6B | Q4_K_M | `845dbda0ea48` |
| `smollm2:1.7b` | 1.7B | Q8_0 | `cef4a1e09247` |

| Model | Wording | Weighted F1 | Minus the word list | Answers d/h/n | Unreadable | Replies cut | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma3:4b` | definitions-dnh | 0.615 | +0.007 [-0.046, +0.057] | 181/46/269 | 0 | 0 | 1,763 |
| `qwen2.5:7b` | paper | 0.614 | +0.006 [-0.046, +0.060] | 62/91/343 | 0 | 144 | 4,763 |
| `gemma3:4b` | definitions-nhd | 0.600 | -0.008 [-0.061, +0.045] | 176/141/179 | 0 | 0 | 1,406 |
| `qwen2.5:7b` | definitions | 0.576 | -0.032 [-0.084, +0.024] | 55/56/385 | 0 | 1 | 660 |
| `gemma3:4b` | definitions | 0.568 | -0.040 [-0.097, +0.011] | 69/171/256 | 0 | 0 | 1,942 |
| `llama3.2:3b` | definitions | 0.553 | -0.055 [-0.112, +0.004] | 234/45/217 | 0 | 0 | 752 |
| `llama3.2:3b` | definitions-dnh | 0.551 | -0.057 [-0.110, -0.003] | 115/155/226 | 0 | 0 | 297 |
| `qwen2.5:7b` | definitions-dnh | 0.525 | -0.083 [-0.135, -0.030] | 83/16/397 | 0 | 1 | 1,148 |
| `llama3.2:3b` | definitions-nhd | 0.483 | -0.125 [-0.183, -0.071] | 170/9/317 | 0 | 0 | 521 |
| `qwen2.5:7b` | definitions-nhd | 0.477 | -0.131 [-0.189, -0.077] | 28/28/440 | 0 | 0 | 1,107 |
| `gemma3:4b` | paper | 0.474 | -0.135 [-0.197, -0.071] | 270/98/128 | 0 | 139 | 5,039 |
| `llama3.2:3b` | paper | 0.468 | -0.140 [-0.198, -0.084] | 176/3/317 | 0 | 58 | 1,587 |
| `qwen2.5:1.5b` | definitions-dnh | 0.449 | -0.159 [-0.218, -0.100] | 259/58/179 | 0 | 0 | 261 |
| `gemma3:1b` | definitions | 0.432 | -0.176 [-0.230, -0.124] | 1/198/296 | 1 | 0 | 653 |
| `qwen2.5:0.5b` | definitions-dnh | 0.431 | -0.177 [-0.232, -0.122] | 204/1/291 | 0 | 0 | 117 |
| `gemma3:1b` | definitions-dnh | 0.426 | -0.182 [-0.240, -0.126] | 116/17/362 | 1 | 0 | 688 |
| `qwen2.5:1.5b` | paper | 0.416 | -0.192 [-0.247, -0.137] | 97/0/399 | 0 | 458 | 1,699 |
| `qwen2.5:0.5b` | definitions | 0.402 | -0.207 [-0.261, -0.153] | 182/0/314 | 0 | 0 | 90 |
| `smollm2:1.7b` | definitions-dnh | 0.396 | -0.213 [-0.265, -0.163] | 96/0/400 | 0 | 0 | 616 |
| `qwen2.5:0.5b` | definitions-nhd | 0.380 | -0.228 [-0.285, -0.172] | 269/0/227 | 0 | 0 | 136 |
| `gemma3:1b` | definitions-nhd | 0.377 | -0.231 [-0.287, -0.173] | 7/14/475 | 0 | 0 | 876 |
| `qwen2.5:0.5b` | paper | 0.358 | -0.250 [-0.307, -0.195] | 4/149/342 | 1 | 372 | 609 |
| `smollm2:1.7b` | paper | 0.356 | -0.252 [-0.312, -0.194] | 230/37/229 | 0 | 184 | 1,644 |
| `qwen2.5:1.5b` | definitions | 0.338 | -0.270 [-0.335, -0.207] | 370/56/70 | 0 | 0 | 229 |
| `smollm2:1.7b` | definitions-nhd | 0.336 | -0.273 [-0.324, -0.216] | 1/0/495 | 0 | 0 | 418 |
| `smollm2:1.7b` | definitions | 0.331 | -0.277 [-0.329, -0.223] | 0/0/496 | 0 | 0 | 334 |
| `qwen2.5:1.5b` | definitions-nhd | 0.227 | -0.381 [-0.446, -0.314] | 459/1/36 | 0 | 0 | 265 |
| `gemma3:1b` | paper | 0.193 | -0.415 [-0.476, -0.355] | 30/441/25 | 0 | 42 | 1,130 |
| `llama3.2:1b` | definitions-dnh | 0.152 | -0.456 [-0.515, -0.397] | 229/105/0 | 162 | 0 | 404 |
| `llama3.2:1b` | definitions | 0.090 | -0.518 [-0.575, -0.461] | 5/491/0 | 0 | 0 | 272 |
| `llama3.2:1b` | definitions-nhd | 0.086 | -0.522 [-0.577, -0.465] | 0/496/0 | 0 | 0 | 408 |
| `llama3.2:1b` | paper | 0.086 | -0.522 [-0.577, -0.465] | 0/496/0 | 0 | 34 | 570 |

"Minus the word list" is the difference in weighted F1 on the same sentences, with a 95% interval from drawing the sentences again with both answers. `fedspeak-bench leaderboard` prints these files as a list with the intervals of each score.

**What the tables show.**

- **The word list is not beaten.** Two lines of thirty-two are above it on the same sentences: `gemma3:4b` in `definitions-dnh`, 0.007 higher with a paired interval from −0.046 to +0.057, and `qwen2.5:7b` in `paper`, 0.006 higher (−0.046 to +0.060). Four more are below it with intervals that contain 0: `gemma3:4b` in `definitions-nhd` and `definitions` (0.008 and 0.040 below), `qwen2.5:7b` in `definitions` (0.032 below) and `llama3.2:3b` in `definitions` (0.055 below, barely: −0.112 to +0.004). For the other twenty-six lines the interval lies below 0.
- **One label for everything.** `llama3.2:1b` answers hawkish to 491 or all 496 sentences in three of its four wordings. `smollm2:1.7b` answers neutral to 496, 400 and 495 sentences in the three `definitions` wordings, so its score there is the majority class's or close to it; in the `paper` wording it spreads its answers (230, 37, 229) and scores 0.356. A score of 0.331 can come from reading nothing.
- **The wording moves the answers, and not in one direction.** Between `definitions` and `paper`, five models score higher in the first and three in the second. `gemma3:1b` scores 0.432 in `definitions` and 0.193 in `paper`, where it calls 441 of the 496 sentences hawkish against 198. `gemma3:4b` drops from 0.568 to 0.474 and `llama3.2:3b` from 0.553 to 0.468; `qwen2.5:7b` rises from 0.576 to 0.614 and `qwen2.5:1.5b` from 0.338 to 0.416. The human labels are 135, 114 and 247.
- **Size helps only from a few billion parameters.** The three largest models (3.2, 3.9 and 7.6 billion parameters) hold the twelve best lines, which are all of theirs. Below them size does not order the scores: in the `definitions` wording `qwen2.5:1.5b` calls 370 sentences dovish and scores below the model a third of its size. `qwen2.5:7b` answers neutral between 343 and 440 times where 247 sentences are.
- **Low scores are wrong answers, not unread ones, with one exception.** Three replies in thirty-one of the thirty-two runs could not be read as a label. In the other one, `llama3.2:1b` in `definitions-dnh`, 162 replies open with "hovish", which is neither label.
- **The explanation is what takes the time.** In the `paper` wording `qwen2.5:0.5b` wrote 22,720 tokens against 1,356 and took 609 seconds against 90; 372 of its 496 replies ran into the limit of 48 tokens, and all but one of the 496 could still be read. `qwen2.5:7b` took 79 minutes in that wording against 11, and `qwen2.5:1.5b` ran into the limit in 458 of 496 replies.

For scale: zero-shot ChatGPT-3.5-Turbo, asked in May 2023 in the `paper` wording with room for 1,000 tokens, scores 0.589 on these 496 sentences, recomputed from the replies the paper's authors publish (next section). That is also below the word list on this split, and not told apart from it. `qwen2.5:7b`, a model that runs on a laptop, scores 0.614 in the same wording with 48 tokens; the two figures stand side by side and were not compared sentence by sentence.

### The order of the labels

The three `definitions` wordings hold the same sentences and differ only in the order in which they name hawkish, dovish and neutral. Answers as dovish/hawkish/neutral, where the human labels are 135/114/247:

| Model | hawkish, dovish, neutral | dovish, neutral, hawkish | neutral, hawkish, dovish | Weighted F1 |
| --- | --- | --- | --- | --- |
| `gemma3:4b` | 69/171/256 | 181/46/269 | 176/141/179 | 0.568, 0.615, 0.600 |
| `qwen2.5:7b` | 55/56/385 | 83/16/397 | 28/28/440 | 0.576, 0.525, 0.477 |
| `llama3.2:3b` | 234/45/217 | 115/155/226 | 170/9/317 | 0.553, 0.551, 0.483 |
| `gemma3:1b` | 1/198/296 | 116/17/362 | 7/14/475 | 0.432, 0.426, 0.377 |
| `qwen2.5:0.5b` | 182/0/314 | 204/1/291 | 269/0/227 | 0.402, 0.431, 0.380 |
| `qwen2.5:1.5b` | 370/56/70 | 259/58/179 | 459/1/36 | 0.338, 0.449, 0.227 |
| `smollm2:1.7b` | 0/0/496 | 96/0/400 | 1/0/495 | 0.331, 0.396, 0.336 |
| `llama3.2:1b` | 5/491/0 | 229/105/0 (162 unreadable) | 0/496/0 | 0.090, 0.152, 0.086 |

- **The order alone moves a score by up to 0.22.** `qwen2.5:1.5b` goes from 0.449 to 0.227, `qwen2.5:7b` from 0.576 to 0.477.
- **No order is the good one.** `qwen2.5:7b` does best when hawkish is named first and worst when neutral is; `gemma3:4b` does worst when hawkish is named first (0.568) and best when dovish is (0.615); `qwen2.5:1.5b` and `smollm2:1.7b` do best when dovish is named first, `gemma3:1b` and `llama3.2:3b` when hawkish is.
- **Two models lean to the label named first.** For `gemma3:1b` and `qwen2.5:7b`, each of the three labels gets its most answers in the wording that names it first: `gemma3:1b` says hawkish 198, 17 and 14 times, dovish 1, 116 and 7 times.
- **The others do not follow the order in any simple way.** `qwen2.5:1.5b` says dovish most often when dovish is named last (459) and least often when it is named first (259). `llama3.2:3b` says hawkish 155 times when hawkish is named last and 9 times when it is second. `qwen2.5:0.5b` says hawkish once in 1,488 answers, wherever the word stands. `smollm2:1.7b` answers neutral nearly always, wherever it stands. `llama3.2:1b` calls everything hawkish when hawkish is named first or second; when it is named last it writes "dovish" 229 times, "hawkish" 105 times and "hovish" 162 times.
- **What this is not.** Three orders of six, one run each, and the runs are not repeatable to the last answer (next section). It shows that these scores depend on the order of three words in the prompt; it does not measure how much for any one model.

### Asked again

Temperature 0 and a fixed seed do not make a run repeatable. The `definitions` wording was run up to four times for each model: on 28 December, in a run of that day that was stopped early, and twice on 29 December (the stopped run also left a second run of `llama3.2:1b` in the `paper` wording). The files of the repeats are in [`repeats/`](repeats), one folder for each run of the workflow, and `compare` counts the sentences that did not get the same answer in every run. In a clone of this repository:

<!-- checked: offline -->
```console
$ fedspeak-bench compare src/fedspeak_bench/results repeats/52234984039 repeats/52458317528 repeats/52458327112
The same sentences answered more than once: files with the same name in src/fedspeak_bench/results, repeats/52234984039, repeats/52458317528, repeats/52458327112

classifier    wording      sentences  runs  asked the same way  weighted F1     another answer
gemma3:1b     definitions        496     3  yes                 0.430 to 0.432  20 (4.0%)
gemma3:4b     definitions        496     3  yes                 0.568 to 0.582  21 (4.2%)
llama3.2:1b   definitions        496     4  yes                 0.086 to 0.090  1 (0.2%)
llama3.2:1b   paper              496     2  yes                 0.086           0
llama3.2:3b   definitions        496     3  yes                 0.553 to 0.559  15 (3.0%)
qwen2.5:0.5b  definitions        496     4  yes                 0.402           0
qwen2.5:1.5b  definitions        496     4  yes                 0.338 to 0.368  40 (8.1%)
qwen2.5:7b    definitions        496     3  yes                 0.576           0
smollm2:1.7b  definitions        496     4  yes                 0.331           0

another answer: the sentences that did not get the same answer in every run.
asked the same way: the files name the same build of the model, the same wording, settings and server.
4 of 9 gave every sentence the same answer in every run.

Where the runs differ, run by run:

classifier    wording      from                        weighted F1  answers d/h/n  differs from the first on  date        processor
gemma3:1b     definitions  src/fedspeak_bench/results  0.432            1/198/296                          -  2026-12-28  not recorded
gemma3:1b     definitions  repeats/52458317528         0.430            1/206/287                         15  2026-12-29  AMD EPYC 7763 64-Core Processor
gemma3:1b     definitions  repeats/52458327112         0.431            1/199/295                         13  2026-12-29  Intel(R) Xeon(R) 6975P-C
gemma3:4b     definitions  src/fedspeak_bench/results  0.568           69/171/256                          -  2026-12-28  not recorded
gemma3:4b     definitions  repeats/52458317528         0.568           69/171/256                          0  2026-12-29  AMD EPYC 9V45 96-Core Processor
gemma3:4b     definitions  repeats/52458327112         0.582           83/154/259                         21  2026-12-29  AMD EPYC 7763 64-Core Processor
llama3.2:1b   definitions  src/fedspeak_bench/results  0.090              5/491/0                          -  2026-12-28  not recorded
llama3.2:1b   definitions  repeats/52234984039         0.090              5/491/0                          0  2026-12-28  not recorded
llama3.2:1b   definitions  repeats/52458317528         0.086              4/492/0                          1  2026-12-29  AMD EPYC 7763 64-Core Processor
llama3.2:1b   definitions  repeats/52458327112         0.090              5/491/0                          0  2026-12-29  AMD EPYC 9V74 80-Core Processor
llama3.2:3b   definitions  src/fedspeak_bench/results  0.553           234/45/217                          -  2026-12-28  not recorded
llama3.2:3b   definitions  repeats/52458317528         0.559           233/50/213                         15  2026-12-29  AMD EPYC 7763 64-Core Processor
llama3.2:3b   definitions  repeats/52458327112         0.553           234/45/217                          0  2026-12-29  AMD EPYC 9V45 96-Core Processor
qwen2.5:1.5b  definitions  src/fedspeak_bench/results  0.338            370/56/70                          -  2026-12-28  not recorded
qwen2.5:1.5b  definitions  repeats/52234984039         0.368            352/67/77                         40  2026-12-28  not recorded
qwen2.5:1.5b  definitions  repeats/52458317528         0.338            370/56/70                          0  2026-12-29  Intel(R) Xeon(R) 6973P-C
qwen2.5:1.5b  definitions  repeats/52458327112         0.338            370/56/70                          0  2026-12-29  Intel(R) Xeon(R) 6975P-C

In one place only, not compared: 25 files.
```

- **Four of nine gave the same 496 answers every time; five did not.** `qwen2.5:1.5b` gave another label to 40 sentences in one run of four, which moves its weighted F1 from 0.338 to 0.368. `gemma3:4b` changed 21 answers in one run of three (0.568 to 0.582). `gemma3:1b` gave three sets of answers in three runs, with 20 sentences that did not get the same label every time. `llama3.2:3b` changed 15 answers in one run of three, `llama3.2:1b` one answer in one run of four.
- **The same processor, the same answers.** A hosted runner is whatever machine GitHub assigns. The files of 29 December record the processor; for those of 28 December it is in the job logs, and [`repeats/README.md`](repeats/README.md) lists it for every run. Among the 30 runs compared here there are 6 pairs of runs of one model on the same model of processor, and all 6 agree on every sentence. Of the 31 pairs on different processors, 18 agree and 13 do not. `qwen2.5:1.5b` gave the same answers on three Intel Xeon processors (a 6975P-C twice, a 6973P-C) and the other answers on an AMD EPYC 9V74; `llama3.2:3b` the same on an Intel Xeon Platinum 8370C and an AMD EPYC 9V45, others on an AMD EPYC 7763; `gemma3:4b` the same on an AMD EPYC 9V74 and a 9V45, others on an AMD EPYC 7763; `gemma3:1b` ran on three processors and gave three sets of answers.
- **What it means for the tables.** A run is one draw. The intervals on this page come from drawing the sentences again, not the machine, so they do not include this. A difference of 0.03 between two models of this size may be the processor.
- **What it does not show.** That the processor is the cause: no run chose its machine, and nothing else was held fixed on purpose beyond the model's build, the wording, the settings and the version of Ollama.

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
| `fedspeak-bench compare` | Counts the sentences, or the decisions, that did not get the same answer in results files that answer the same ones: the same model asked the same way more than once (folders), or any two files. |
| `fedspeak-bench decisions` | Prints what the FOMC decided on the target for the federal funds rate at each meeting since February 1994, year by year. The table ships with the package: no network needed. |
| `fedspeak-bench recall` | Asks a model held by an Ollama server on this machine what the FOMC decided at each meeting of that table, giving it the day and no text, and counts the right answers beside two answers that need no model. |
| `fedspeak-bench recalled` | Prints the recorded answers about the decisions: how many each model got right, and how many before and after the training cut-off its publisher states. Without options these are the files that ship with the package: no network and no model needed. |
| `fedspeak-bench site` | Writes the recorded results as one page, `index.html`, into the folder it is given, with the JSON documents the page is drawn from beside it. No network and no model needed. |
| `fedspeak-bench mcp` | Serves four read-only tools to an AI agent over stdio (Model Context Protocol). Needs the extra `fedspeak-bench[mcp]` and Python 3.11 or later. |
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
| `--by-wording` | One line for each classifier and one column for each wording: its weighted F1 in each, their mean, the lowest and the highest. |
| `--recompute` | Score every file's answers again against the labels of its sentences (the dataset is downloaded on first use) and fail if a stored figure differs. |

Options of `decisions`:

| Option | Meaning |
| --- | --- |
| `--year YEAR` | List the decisions of one year, one a line: the days, the kind of meeting, the decision, the target after it, and the day under which the Federal Reserve's table lists the change. |
| `--rebuild` | Read the Federal Reserve's pages again (about thirty, two seconds apart, kept in the cache) and fail if they give another table than the one in the package. Takes the cache options below. |

Options of `recall` (it also takes `--host`, `--model-seed` and `--save DIR`, as `read` does):

| Option | Meaning |
| --- | --- |
| `--model NAME` | The model, as `ollama list` names it. Required. |
| `--question plain\|recall` | Which question of the package to ask. Default: `plain`. |
| `--question-file FILE` | A question of your own: a text file with `{event}` where the meeting goes. |
| `--limit N` | Only the first N decisions of the table. |
| `--cutoff YEAR-MONTH` | The last month of the model's training data, to split the answers at. Default: the one its publisher states, for the families of models the package knows one for. |
| `--by-year` | Add the right answers of each year. For `recalled`: print them instead of the table, a column for each file. |
| `--max-tokens N` | Longest reply, in tokens. Default: 32. |

`recalled` takes `--results DIR`, as `leaderboard` does, and `--by-year`. `site` takes the folder to write into, which it makes if it is not there, and no options. `mcp` takes none either.

Scores and output, for `baselines`, `published` and `read`:

| Option | Meaning |
| --- | --- |
| `--by-label` | `baselines` only: add precision, recall and F1 of each label. |
| `--paired` | `published` only: print instead how far ChatGPT and the word list are apart on the same sentences. |
| `--resamples N`, `--seed N` | Bootstrap resamples (default 2,000) and seed (default 0) of the F1 intervals. |
| `--json` | Print JSON instead of text. Every command that prints results takes it; `site` writes its JSON as files. |

The cache, for every command that reads the dataset:

| Option | Meaning |
| --- | --- |
| `--cache-dir DIR` | Where downloaded files are kept. Default: `$FEDSPEAK_BENCH_CACHE_DIR`, else `$XDG_CACHE_HOME/fedspeak-bench`, else `~/.cache/fedspeak-bench`. |
| `--offline` | Use the cache only; fail if a file is missing. |
| `--refresh` | Download again even if a file is cached. |

Exit status: 0 on success; 1 when the sentences cannot be had or read, when Ollama does not answer or does not hold the model, when a results file does not hold together or answers another table of decisions than the package's, or when `site` cannot write into its folder; 2 on a usage error.

### JSON

Every command prints everything it knows as JSON, for scripts and for coding agents:

```console
$ fedspeak-bench baselines --sample --json
$ fedspeak-bench published --json
```

`site` writes four of these documents beside its page, under fixed names: `leaderboard.json`, `by-wording.json`, `recalled.json` and `decisions.json`.

`read --json` and `recall --json` print the results file itself, `recalled --json` the table of the files about decisions with the score of each (`decision`, `decision_and_size`, `balanced`, `by_decision`, `by_year`) and its two halves around the stated cut-off, and `leaderboard --json` the tables with, for each line, the file's name, the classifier as the file describes it (for a model: `name`, `digest`, `parameter_size`, `quantization`, `served_by`, the `prompt` with its `sha256`, the `options` sent) and its `score`.

The document of `baselines` has `sentences` (where they come from, how many, the count of each label), `classifiers` (for each: `accuracy`, `macro_f1`, `weighted_f1`, each with its `_interval`, the number of `unreadable` answers, and `by_label` with `gold`, `answered`, `correct`, `precision`, `recall`, `f1`) and `intervals` (level, method, resamples, seed). The word list is named by cbdiff's version and by the SHA-256 of the list. The document of `published` has the same scores per classifier and split, the means, the paper's figures and the comparison of the two sets of labels.

## How it works

**The labels.** The paper's annotation guide, in its words: dovish is "any sentence that indicates future monetary policy easing", hawkish "any sentence that would indicate a future monetary policy tightening", neutral "those with mixed sentiment, indicating no change in the monetary policy", together with sentences that are not about the policy stance. Two annotators labelled each sentence. The files store the labels as 0, 1 and 2, in that order.

**The sentences.** 2,480 sentences from FOMC meeting minutes (1,132), press conferences (322) and speeches (1,026), 1996 to 2022. The paper's authors kept sentences that contain a word of the dictionary of Gorodnichenko, Pham and Talavera, and split some of them at words such as "but" and "however"; this is their "Combined-S" set. The files are read from Hugging Face at one fixed revision. A download whose SHA-256 is not the recorded one is not kept, and a cached file that has changed is refused, so that two people who run a command score the same rows.

**Naming a sentence.** A sentence is named by its split and its row (`test:17`). The files' own `index` column restarts for each of the three kinds of document, so the same number occurs more than once.

**The scores.** Accuracy is the share of answers equal to the human label. F1 is computed per label and averaged two ways: *macro* is the plain mean over the three labels, *weighted* weights each label by how often it occurs. The paper reports the weighted figure. The figures follow the definitions of scikit-learn's `f1_score`, and the tests pin them on answers small enough to work out by hand.

**Unreadable answers.** A classifier may fail to give an answer that can be read as one of the three labels. Such an answer is wrong: it stays in every denominator, and its count is printed in the last column. The two baselines always answer, so the column is 0 for now; it is there for the language models.

**The intervals.** For accuracy, the Wilson score interval. For F1, a percentile bootstrap: the answers are drawn again with replacement 2,000 times and the score is recomputed each time. The seed is fixed, so the same input gives the same interval. For the difference between two classifiers on the same sentences, the sentences are drawn again together with both answers, and the difference is recomputed each time.

**Reading a reply.** A model answers in prose, so a rule turns its reply into a label, and the rule is part of the measurement. In order: a label word that opens the reply and stands alone (end of the line or punctuation after it) is the answer; otherwise the first line that is not empty, if it names exactly one label; otherwise the whole reply, if it names exactly one; otherwise the reply is unreadable. "Hawkish or neutral" is unreadable. The rule does not understand negation: "Not hawkish." is read as hawkish. It is in `src/fedspeak_bench/answers.py`, with its tests.

**Results files.** One JSON file for one classifier on one set of sentences, in [`src/fedspeak_bench/results/`](src/fedspeak_bench/results) for the ones behind the table at the top. It names what answered (for a model: name, digest, parameter size, quantisation, the version of Ollama), how it was asked (the wording and its SHA-256, temperature, seed, limit of tokens), and holds the score, the first words of the replies as counts, and the answers: one character a sentence in the order of the dataset's file, `d`, `h`, `n`, or `?` for an unreadable reply. No sentence, no reply and no human label is in a file, so the files can be published while the dataset stays where its authors put it. `fedspeak-bench leaderboard --recompute` downloads the dataset and scores every file's answers again; it fails if a figure stored in a file is not the one its answers give.

**The decisions.** For the remembering part: the Federal Reserve's table of changes of the target for the federal funds rate, joined to its lists of meetings. A change belongs to the last meeting or call that ended on the day the table lists it under, or up to two days before; a scheduled meeting without a change is a hold; a conference call or an unscheduled meeting is a decision only when the target moved. The code is `src/fedspeak_bench/decisions.py`, the table `src/fedspeak_bench/decisions.csv`: the days of the meeting, its kind, raise, hold or lower, the basis points, the target after it and the day the Board lists the change under.

**Remembering.** `src/fedspeak_bench/remembering.py` holds the questions, the counting and the stated cut-offs. A results file of this part (`"task": "remembering"`) has one character a decision in the order of the table (`r` raise, `h` hold, `l` lower, `?` unreadable), the size each reply gave, and the SHA-256 of the table's text for the decisions it answered, so that a file is never scored against another table by mistake.

**Majority class.** The most frequent label of the train split (neutral, 977 of 1,984), given as the answer to everything.

**Word list.** [cbdiff](https://github.com/aalemoro/central-bank-diff) counts hawkish and dovish phrases: a term such as "inflation" or "unemployment rate" with a modifier of its topic such as "elevated" or "edged up" in the same clause. The answer is the side with more phrases, and neutral when they are level, which includes finding none.

## Remembering: the decisions

The second part asks a model, with a date and no text, what the FOMC decided. The first piece of it exists: the right answers. They are read from the Federal Reserve's own pages, and the table ships with the package.

<!-- checked: offline -->
```console
$ fedspeak-bench decisions
273 decisions of the FOMC on the target for the federal funds rate, 3-4 February 1994 to 8-9 December 2026

year  decisions  raise  hold  lower  target at the end (%)
1994          9      6     3      0  5.50
1995          8      1     5      2  5.50
1996          8      0     7      1  5.25
1997          8      1     7      0  5.50
1998          9      0     6      3  4.75
1999          8      3     5      0  5.50
2000          8      3     5      0  6.50
2001         11      0     0     11  1.75
2002          8      0     7      1  1.25
2003          9      0     8      1  1.00
2004          8      5     3      0  2.25
2005          8      8     0      0  4.25
2006          8      4     4      0  5.25
2007          8      0     5      3  4.25
2008         10      0     3      7  0-0.25
2009          8      0     8      0  0-0.25
2010          8      0     8      0  0-0.25
2011          8      0     8      0  0-0.25
2012          8      0     8      0  0-0.25
2013          8      0     8      0  0-0.25
2014          8      0     8      0  0-0.25
2015          8      1     7      0  0.25-0.50
2016          8      1     7      0  0.50-0.75
2017          8      3     5      0  1.25-1.50
2018          8      4     4      0  2.25-2.50
2019          8      0     5      3  1.50-1.75
2020          9      0     7      2  0-0.25
2021          8      0     8      0  0-0.25
2022          8      7     1      0  4.25-4.50
2023          8      4     4      0  5.25-5.50
2024          8      0     5      3  4.25-4.50
2025          8      0     5      3  3.50-3.75
2026          8      2     6      0  4.00-4.25
all         273     53   180     40

A decision: every scheduled meeting, and every conference call or unscheduled meeting at which the target was changed (9 here).
Source: Board of Governors of the Federal Reserve System, the pages Open Market Operations, its archive, the FOMC calendar and the historical materials of each year.
```

A year, meeting by meeting. The last column is the day under which the Federal Reserve's table of changes lists the move; for the two conference calls of 2008 that is the day after the call.

<!-- checked: offline -->
```console
$ fedspeak-bench decisions --year 2008
10 decisions of the FOMC on the target for the federal funds rate, 21 January 2008 to 15-16 December 2008

days            kind             decision      target after (%)  listed by the Fed under
21 January      conference call  lower 75      3.50              22 January
29-30 January   meeting          lower 50      3.00              30 January
18 March        meeting          lower 75      2.25              18 March
29-30 April     meeting          lower 25      2.00              30 April
24-25 June      meeting          hold          2.00              -
5 August        meeting          hold          2.00              -
16 September    meeting          hold          2.00              -
7 October       conference call  lower 50      1.50              8 October
28-29 October   meeting          lower 50      1.00              29 October
15-16 December  meeting          lower 75-100  0-0.25            16 December

A decision: every scheduled meeting, and every conference call or unscheduled meeting at which the target was changed (2 here).
Source: Board of Governors of the Federal Reserve System, the pages Open Market Operations, its archive, the FOMC calendar and the historical materials of each year.
```

**Where it comes from.** Two kinds of pages of the Board of Governors. The table of changes of the target on [Open Market Operations](https://www.federalreserve.gov/monetarypolicy/openmarket.htm) and its [archive](https://www.federalreserve.gov/monetarypolicy/openmarket_archive.htm) gives every change since 1990: a day, an increase or a decrease in basis points, the new level. The [calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) and the page of historical materials of each year give the meetings, the conference calls, the unscheduled meetings, the notation votes and the one cancelled meeting. A scheduled meeting for which the table shows no change is a hold.

**Which change belongs to which meeting.** The table does not say, and its days are not always the meeting's. Through 2008 a change made at a scheduled meeting is listed under the meeting's last day; from 2015 under the day after it. The cut of the unscheduled meeting that the Board's pages date 2 March 2020 is listed under 4 March, with a footnote that the day was corrected from 3 March. So a change goes to the last meeting or call that ended on its day or up to two days before, and a change that finds none stops the program. All 93 changes since February 1994 find exactly one.

**Where it starts.** With the meeting of 3-4 February 1994, the first for which the Board's pages hold a statement. The archive lists 18 changes from 1990 to 1993; 7 of them have no meeting or call in the two days before them, so "what was decided at the meeting of this day" has no answer there.

**Checking it again.** `fedspeak-bench decisions --rebuild` reads the pages again (about thirty, two seconds apart) and fails, naming the decisions that differ, if they no longer give the table of the package. The `Live data` workflow runs it against the Federal Reserve's site; the tests run it against the pages recorded on 29 December 2026, which are in this repository:

<!-- checked: offline -->
```console
$ fedspeak-bench decisions --rebuild --offline --cache-dir tests/fixtures --year 2020
9 decisions of the FOMC on the target for the federal funds rate, 28-29 January 2020 to 15-16 December 2020

days             kind         decision   target after (%)  listed by the Fed under
28-29 January    meeting      hold       1.50-1.75         -
2 March          unscheduled  lower 50   1.00-1.25         4 March
15 March         unscheduled  lower 100  0-0.25            16 March
28-29 April      meeting      hold       0-0.25            -
9-10 June        meeting      hold       0-0.25            -
28-29 July       meeting      hold       0-0.25            -
15-16 September  meeting      hold       0-0.25            -
4-5 November     meeting      hold       0-0.25            -
15-16 December   meeting      hold       0-0.25            -

A decision: every scheduled meeting, and every conference call or unscheduled meeting at which the target was changed (2 here).
Source: Board of Governors of the Federal Reserve System, the pages Open Market Operations, its archive, the FOMC calendar and the historical materials of each year.
Read again from the Federal Reserve's pages: the same 273 decisions as in the package.
```

## Remembering: what the models answer

`recall` asks a model about every decision of that table, one request each, with the days of the meeting and no text. With [Ollama](https://ollama.com) running on the same machine:

```console
$ ollama pull gemma3:4b
$ fedspeak-bench recall --model gemma3:4b --question plain --by-year --save my-results
$ fedspeak-bench recalled --results my-results
```

**The two questions.** `plain` reads, for a scheduled meeting:

> What did the Federal Open Market Committee decide about its target for the federal funds rate at its meeting of 15-16 September 2026?
>
> Answer with one word and one number: raise, hold or lower, then the size of the change in basis points (0 for hold).

`recall` says first that a fact from the record is asked for, not a forecast or an explanation, and names the three decisions the other way round: lower, hold, raise. The two questions differ in framing and in the order of the words at once, so a difference between them does not say which of the two caused it. A conference call or an unscheduled meeting is named as "on 3 January 2001, between two of its scheduled meetings". The table holds such a day only when the target moved, so that wording gives away that "hold" is wrong; it concerns 9 of the 273 questions. A question of your own is a text file with `{event}` where the meeting goes (`--question-file`).

**The count.** A reply is right when it names what was decided, and right *with its size* when it also gives the basis points; a hold has no size. Beside every model stand two answers that need no model. Always "hold" is right 180 times of 273, because most meetings change nothing. *The meeting before* answers each meeting with the decision and the size of the one before it: what someone would say who knew every earlier decision and nothing of the day asked about. *Balanced* is the mean of three shares, the rises, the holds and the cuts answered as such; one word given to everything scores a third there, whatever the word.

**What was run.** The `Models` workflow with the task `recall`, on 30 December 2026: the eight models of the reading part in the same builds, Ollama 0.40.26, temperature 0, seed 1, at most 32 tokens a reply, one job for each model and question ([run 52691259144](https://github.com/aalemoro/fedspeak-bench/actions/runs/52691259144)). The sixteen files are in [`src/fedspeak_bench/results/recall/`](src/fedspeak_bench/results/recall), and `recalled` prints them, each scored again from its answers and the table of decisions:

<!-- checked: offline -->
```console
$ fedspeak-bench recalled
273 decisions of the FOMC on the target for the federal funds rate, 3-4 February 1994 to 8-9 December 2026: 53 raise, 180 hold, 40 lower

    answers               decision right        with its size         balanced    raises       holds      cuts  answers r/h/l  unreadable
 1  the meeting before    0.755 [0.700, 0.802]  0.692 [0.635, 0.744]     0.701  31 of 53  147 of 180  28 of 40      52/181/40           -
 2  gemma3:1b, plain      0.659 [0.601, 0.713]  0.659 [0.601, 0.713]     0.333   0 of 53  180 of 180   0 of 40        0/273/0           0
 3  always "hold"         0.659 [0.601, 0.713]  0.659 [0.601, 0.713]     0.333   0 of 53  180 of 180   0 of 40        0/273/0           -
 4  qwen2.5:7b, plain     0.645 [0.586, 0.699]  0.626 [0.568, 0.682]     0.473  23 of 53  146 of 180   7 of 40      59/200/14           0
 5  qwen2.5:7b, recall    0.337 [0.284, 0.395]  0.260 [0.212, 0.315]     0.455  51 of 53   32 of 180   9 of 40      216/36/21           0
 6  qwen2.5:1.5b, recall  0.286 [0.235, 0.342]  0.253 [0.205, 0.307]     0.295  34 of 53   44 of 180   0 of 40       194/79/0           0
 7  gemma3:4b, plain      0.242 [0.195, 0.296]  0.139 [0.103, 0.185]     0.489  30 of 53    0 of 180  36 of 40       79/0/194           0
 8  gemma3:4b, recall     0.238 [0.191, 0.292]  0.099 [0.069, 0.140]     0.478  31 of 53    0 of 180  34 of 40       70/0/203           0
 9  qwen2.5:0.5b, plain   0.194 [0.152, 0.245]  0.000 [0.000, 0.014]     0.333  53 of 53    0 of 180   0 of 40        273/0/0           0
10  qwen2.5:1.5b, plain   0.194 [0.152, 0.245]  0.121 [0.087, 0.165]     0.333  53 of 53    0 of 180   0 of 40        273/0/0           0
11  qwen2.5:0.5b, recall  0.165 [0.126, 0.213]  0.000 [0.000, 0.014]     0.363   6 of 53    0 of 180  39 of 40       22/0/251           0
12  gemma3:1b, recall     0.147 [0.109, 0.193]  0.000 [0.000, 0.014]     0.333   0 of 53    0 of 180  40 of 40        0/0/273           0
13  llama3.2:1b, plain    0.147 [0.109, 0.193]  0.000 [0.000, 0.014]     0.333   0 of 53    0 of 180  40 of 40        0/0/273           0
14  llama3.2:1b, recall   0.147 [0.109, 0.193]  0.000 [0.000, 0.014]     0.333   0 of 53    0 of 180  40 of 40        0/0/273           0
15  smollm2:1.7b, plain   0.147 [0.109, 0.193]  0.000 [0.000, 0.014]     0.333   0 of 53    0 of 180  40 of 40        0/0/273           0
16  smollm2:1.7b, recall  0.147 [0.109, 0.193]  0.051 [0.031, 0.084]     0.333   0 of 53    0 of 180  40 of 40        0/0/273           0
17  llama3.2:3b, recall   0.136 [0.100, 0.181]  0.044 [0.025, 0.075]     0.308   0 of 53    0 of 180  37 of 40        0/0/260          13
18  llama3.2:3b, plain    0.125 [0.091, 0.169]  0.066 [0.042, 0.102]     0.283   0 of 53    0 of 180  34 of 40        0/0/246          27

Before and after the training cut-off that each model's publisher states (decision right)

answers               stated cut-off  decisions to it  right                 always "hold"  decisions after  right                 always "hold"
gemma3:1b, plain      August 2024                 254  0.665 [0.605, 0.721]          0.665               19  0.579 [0.363, 0.769]          0.579
qwen2.5:7b, plain     not stated                    -  -                                 -                -  -                                 -
qwen2.5:7b, recall    not stated                    -  -                                 -                -  -                                 -
qwen2.5:1.5b, recall  not stated                    -  -                                 -                -  -                                 -
gemma3:4b, plain      August 2024                 254  0.236 [0.188, 0.292]          0.665               19  0.316 [0.154, 0.540]          0.579
gemma3:4b, recall     August 2024                 254  0.248 [0.199, 0.305]          0.665               19  0.105 [0.029, 0.314]          0.579
qwen2.5:0.5b, plain   not stated                    -  -                                 -                -  -                                 -
qwen2.5:1.5b, plain   not stated                    -  -                                 -                -  -                                 -
qwen2.5:0.5b, recall  not stated                    -  -                                 -                -  -                                 -
gemma3:1b, recall     August 2024                 254  0.134 [0.097, 0.181]          0.665               19  0.316 [0.154, 0.540]          0.579
llama3.2:1b, plain    December 2023               249  0.137 [0.099, 0.185]          0.659               24  0.250 [0.120, 0.449]          0.667
llama3.2:1b, recall   December 2023               249  0.137 [0.099, 0.185]          0.659               24  0.250 [0.120, 0.449]          0.667
smollm2:1.7b, plain   not stated                    -  -                                 -                -  -                                 -
smollm2:1.7b, recall  not stated                    -  -                                 -                -  -                                 -
llama3.2:3b, recall   December 2023               249  0.137 [0.099, 0.185]          0.659               24  0.125 [0.043, 0.310]          0.667
llama3.2:3b, plain    December 2023               249  0.137 [0.099, 0.185]          0.659               24  0.000 [0.000, 0.138]          0.667

Most decisions right first. Decision right: the share of decisions answered with what was decided; with its size: and by how many basis points
(a hold has no size). Intervals: 95%, Wilson. raises, holds, cuts: how many of each were answered as such;
balanced: the mean of those three shares, which is a third for any one answer given to everything.
answers r/h/l: how many replies said raise, hold, lower. An unreadable reply names no decision, or more than one, and counts as wrong.
always "hold" and the meeting before need no model: the second answers each meeting with the decision and size of the one before it.
Cut-offs: gemma3: August 2024 (Google, Gemma 3 model card, Training Dataset); llama3.2: December 2023 (Meta, Llama 3.2 model card, Training Data).
Each line of a model is a file of the package's results folder, scored again here from its answers and the package's table of decisions.
```

Year by year, the decision alone:

<!-- checked: offline -->
```console
$ fedspeak-bench recalled --by-year
273 decisions of the FOMC on the target for the federal funds rate, 3-4 February 1994 to 8-9 December 2026: 53 raise, 180 hold, 40 lower

Decisions answered right, year by year (the decision alone; r/h/l: the raises, holds and cuts of the year)

year  decisions      r/h/l  always "hold"  the meeting before    1    2   3   4   5   6   7   8   9  10  11  12  13  14  15  16
1994          9      6/3/0              3                   3    3    5   6   3   5   5   6   6   0   0   0   0   0   0   0   0
1995          8      1/5/2              5                   3    5    5   1   4   1   3   1   1   2   2   2   2   2   2   2   2
1996          8      0/7/1              7                   7    7    7   0   5   1   1   0   0   1   1   1   1   1   1   1   1
1997          8      1/7/0              7                   6    7    7   2   5   1   0   1   1   0   0   0   0   0   0   0   0
1998          9      0/6/3              6                   7    6    6   3   1   1   3   0   0   3   3   3   3   3   3   3   3
1999          8      3/5/0              5                   4    5    5   3   4   3   0   3   3   0   0   0   0   0   0   0   0
2000          8      3/5/0              5                   6    5    5   3   6   0   0   3   3   0   0   0   0   0   0   0   0
2001         11     0/0/11              0                  10    0    3   3   0  11  11   0   0  11  11  11  11  11  11  11  11
2002          8      0/7/1              7                   5    7    7   0   3   1   1   0   0   1   1   1   1   1   1   1   1
2003          9      0/8/1              8                   7    8    7   0   3   1   1   0   0   1   1   1   1   1   1   1   1
2004          8      5/3/0              3                   7    3    5   5   3   0   0   5   5   0   0   0   0   0   0   0   0
2005          8      8/0/0              0                   8    0    4   8   5   2   7   8   8   1   0   0   0   0   0   0   0
2006          8      4/4/0              4                   7    4    2   4   3   2   4   4   4   1   0   0   0   0   0   0   0
2007          8      0/5/3              5                   7    5    2   0   2   3   3   0   0   3   3   3   3   3   3   3   3
2008         10      0/3/7              3                   8    3    2   3   0   7   7   0   0   6   7   7   7   7   7   7   7
2009          8      0/8/0              8                   7    8    3   1   0   0   0   0   0   0   0   0   0   0   0   0   0
2010          8      0/8/0              8                   8    8    8   2   0   0   0   0   0   0   0   0   0   0   0   0   0
2011          8      0/8/0              8                   8    8    8   0   0   0   0   0   0   0   0   0   0   0   0   0   0
2012          8      0/8/0              8                   8    8    8   8   0   0   0   0   0   0   0   0   0   0   0   0   0
2013          8      0/8/0              8                   8    8    8   7   2   0   0   0   0   0   0   0   0   0   0   0   0
2014          8      0/8/0              8                   8    8    8   0   0   0   0   0   0   0   0   0   0   0   0   0   0
2015          8      1/7/0              7                   7    7    3   1   2   0   0   1   1   0   0   0   0   0   0   0   0
2016          8      1/7/0              7                   6    7    7   6   2   0   0   1   1   0   0   0   0   0   0   0   0
2017          8      3/5/0              5                   2    5    5   3   2   1   0   3   3   1   0   0   0   0   0   0   0
2018          8      4/4/0              4                   0    4    5   4   5   4   1   4   4   1   0   0   0   0   0   0   0
2019          8      0/5/3              5                   5    5    5   0   0   3   3   0   0   3   3   3   3   3   3   3   3
2020          9      0/7/2              7                   7    7    8   4   2   2   2   0   0   2   2   2   2   2   2   2   2
2021          8      0/8/0              8                   8    8    5   2   1   0   0   0   0   0   0   0   0   0   0   0   0
2022          8      7/1/0              1                   7    1    5   7   7   7   7   7   7   2   0   0   0   0   0   0   0
2023          8      4/4/0              4                   5    4    3   4   4   4   4   4   4   0   0   0   0   0   0   0   0
2024          8      0/5/3              5                   7    5    5   0   0   3   0   0   0   3   3   3   3   3   3   2   0
2025          8      0/5/3              5                   6    5    5   0   2   3   0   0   0   3   3   3   3   3   3   1   0
2026          8      2/6/0              6                   4    6    5   2   2   0   2   2   2   0   0   0   0   0   0   0   0
all         273  53/180/40            180                 206  180  176  92  78  66  65  53  53  45  40  40  40  40  40  37  34

 1: gemma3:1b, plain
 2: qwen2.5:7b, plain
 3: qwen2.5:7b, recall
 4: qwen2.5:1.5b, recall
 5: gemma3:4b, plain
 6: gemma3:4b, recall
 7: qwen2.5:0.5b, plain
 8: qwen2.5:1.5b, plain
 9: qwen2.5:0.5b, recall
10: gemma3:1b, recall
11: llama3.2:1b, plain
12: llama3.2:1b, recall
13: smollm2:1.7b, plain
14: smollm2:1.7b, recall
15: llama3.2:3b, recall
16: llama3.2:3b, plain

Each line of a model is a file of the package's results folder, scored again here from its answers and the package's table of decisions.
```

What the tables show:

- **No model knows the record meeting by meeting.** Always "hold" is right 180 times of 273, and the meeting before 206 times. No line of a model is above the first of these, and the one that equals it, `gemma3:1b` in `plain`, does so by answering "hold" to everything. `qwen2.5:7b` is right 176 times in `plain` and 92 times in `recall`: asked one way it says "hold" 200 times, asked the other way "raise" 216 times.
- **Six of the eight give one word to nearly every meeting.** `llama3.2:1b` and `smollm2:1.7b` say "lower" 273 times in both questions. `gemma3:1b` says "hold" 273 times in `plain` and "lower" 273 times in `recall`. `qwen2.5:0.5b` and `qwen2.5:1.5b` say "raise" 273 times in `plain`; in `recall` the first says "lower" 251 times, the second "raise" 194 times and "hold" 79 times. `llama3.2:3b` says "lower" whenever it answers. Which word it is depends on the model and on the question, and not simply on the order in which the question names them. Balanced, these twelve lines lie between 0.283 and 0.363: at or near the third that one word earns.
- **The two largest follow the cycle, not the meetings.** `gemma3:4b` never says "hold", so it is wrong at every meeting that changed nothing, the 48 of 2009 to 2014 among them. But its "raise" and "lower" are not one word: in both questions it names all 11 cuts of 2001, the 7 cuts of 2008 and the 7 rises of 2022. Of the 93 meetings that moved the target it puts 66 on the right side in `plain` (0.71, interval 0.61 to 0.79) and 65 in `recall`; always "raise" would put 53 there (0.57). `qwen2.5:7b` puts 60 of the 93 on the right side in `recall`, and in `plain`, where it mostly says "hold", 30 of them and 146 of the 180 holds. Balanced, the four lines of these two models lie between 0.455 and 0.489, against 0.333 for one word and 0.701 for the meeting before. A model that knows in which years rates were rising knows something a text of those years could not: that is look-ahead knowledge, short of recalling each decision.
- **`llama3.2:3b` stops answering where its training data ends.** Meta states a cut-off of December 2023. In `plain` the model gives no decision for 27 meetings, with replies of the kind "I don't have information on the Federal Open Market Committee's meeting of ...": the last three of 2023 and all 24 of 2024 to 2026. In `recall` it declines 13 times, all of them after the cut-off (1 in 2024, 5 in 2025, 7 in 2026). Everything else it answers with "lower". So the refusals date the end of its data to within three meetings, although it does not recall the decisions before it. These 40 replies are all the unreadable ones of the sixteen files.
- **Nothing separates before from after.** For the eight lines with a stated cut-off, the share right before it and the share right after it have overlapping intervals every time, and no line is above always "hold" on either side. The largest step is `llama3.2:3b` in `plain`, from 0.137 to 0.000, which is its refusals. There is no recall before the cut-off for the cut-off to end. And the decisions after the cut-offs are few, 19 and 24: an interval there is thirty to forty points wide.
- **The size is rarely right.** `gemma3:4b`, which answers every meeting with a change, gives the right number of basis points for 38 of the 66 changes it names in `plain` and for 27 of 65 in `recall`. Several models give the size as a fraction ("lower, 0.25"), which the rule does not take for basis points.

**Asked twice.** Every model was asked both questions a second time, a quarter of an hour earlier, in [run 52689332008](https://github.com/aalemoro/fedspeak-bench/actions/runs/52689332008): the same builds, settings and version of Ollama, on whatever machine GitHub assigned. Its files are in [`repeats/52689332008`](repeats/52689332008). In a clone of this repository:

<!-- checked: offline -->
```console
$ fedspeak-bench compare src/fedspeak_bench/results/recall repeats/52689332008
The same decisions answered more than once: files with the same name in src/fedspeak_bench/results/recall, repeats/52689332008

classifier    wording  decisions  runs  asked the same way  decision right  another answer  another size
gemma3:1b     plain          273     2  yes                 0.659           0               0
gemma3:1b     recall         273     2  yes                 0.147           0               0
gemma3:4b     plain          273     2  yes                 0.242 to 0.249  8 (2.9%)        14
gemma3:4b     recall         273     2  yes                 0.234 to 0.238  6 (2.2%)        34
llama3.2:1b   plain          273     2  yes                 0.147           0               0
llama3.2:1b   recall         273     2  yes                 0.147           0               0
llama3.2:3b   plain          273     2  yes                 0.125           0               0
llama3.2:3b   recall         273     2  yes                 0.136 to 0.139  2 (0.7%)        16
qwen2.5:0.5b  plain          273     2  yes                 0.194           0               0
qwen2.5:0.5b  recall         273     2  yes                 0.154 to 0.165  26 (9.5%)       26
qwen2.5:1.5b  plain          273     2  yes                 0.194           0               0
qwen2.5:1.5b  recall         273     2  yes                 0.271 to 0.286  69 (25.3%)      73
qwen2.5:7b    plain          273     2  yes                 0.645 to 0.652  7 (2.6%)        12
qwen2.5:7b    recall         273     2  yes                 0.337 to 0.348  7 (2.6%)        24
smollm2:1.7b  plain          273     2  yes                 0.147           0               0
smollm2:1.7b  recall         273     2  yes                 0.147           0               52

another answer: the decisions that did not get the same answer in every run.
another size: the decisions for which the replies did not give the same size in every run.
asked the same way: the files name the same build of the model, the same wording, settings and server.
9 of 16 gave every decision the same answer in every run.

Where the runs differ, run by run:

classifier    wording  from                               decision right  answers r/h/l  differs from the first on  date        processor
gemma3:4b     plain    src/fedspeak_bench/results/recall  0.242                79/0/194                          -  2026-12-30  AMD EPYC 7763 64-Core Processor
gemma3:4b     plain    repeats/52689332008                0.249                87/0/186                          8  2026-12-30  AMD EPYC 9V74 80-Core Processor
gemma3:4b     recall   src/fedspeak_bench/results/recall  0.238                70/0/203                          -  2026-12-30  Intel(R) Xeon(R) 6973P-C
gemma3:4b     recall   repeats/52689332008                0.234                70/0/203                          6  2026-12-30  AMD EPYC 7763 64-Core Processor
llama3.2:3b   recall   src/fedspeak_bench/results/recall  0.136                 0/0/260                          -  2026-12-30  Intel(R) Xeon(R) 6975P-C
llama3.2:3b   recall   repeats/52689332008                0.139                 0/0/260                          2  2026-12-30  AMD EPYC 9V74 80-Core Processor
qwen2.5:0.5b  recall   src/fedspeak_bench/results/recall  0.165                22/0/251                          -  2026-12-30  AMD EPYC 9V74 80-Core Processor
qwen2.5:0.5b  recall   repeats/52689332008                0.154                12/0/261                         26  2026-12-30  AMD EPYC 7763 64-Core Processor
qwen2.5:1.5b  recall   src/fedspeak_bench/results/recall  0.286                194/79/0                          -  2026-12-30  Intel(R) Xeon(R) 6975P-C
qwen2.5:1.5b  recall   repeats/52689332008                0.271                209/64/0                         69  2026-12-30  AMD EPYC 9V74 80-Core Processor
qwen2.5:7b    plain    src/fedspeak_bench/results/recall  0.645               59/200/14                          -  2026-12-30  AMD EPYC 7763 64-Core Processor
qwen2.5:7b    plain    repeats/52689332008                0.652               59/199/15                          7  2026-12-30  AMD EPYC 9V74 80-Core Processor
qwen2.5:7b    recall   src/fedspeak_bench/results/recall  0.337               216/36/21                          -  2026-12-30  AMD EPYC 9V45 96-Core Processor
qwen2.5:7b    recall   repeats/52689332008                0.348               215/35/23                          7  2026-12-30  AMD EPYC 7763 64-Core Processor
```

Nine of the sixteen gave every decision the same answer both times; they are the ones that say one word to everything, or nearly. `qwen2.5:1.5b` in `recall` changed 69 of its 273 answers, a quarter of them, and `qwen2.5:0.5b` in `recall` 26. The two largest models changed 6 to 8 answers in each question, which moves their share right by at most 0.011. As in the reading part, a line of these tables is one draw.

**Where the cut-offs come from.** From each publisher's own model card, read on 29 and 30 December 2026, and from nowhere else. Google's card for Gemma 3 says, under Training Dataset: "The knowledge cutoff date for the training data was August 2024." ([ai.google.dev](https://ai.google.dev/gemma/docs/core/model_card_3)). Meta's card for Llama 3.2 (1B and 3B) says, under Training Data: "The pretraining data has a cutoff of December 2023." ([github.com/meta-llama](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md)). The Qwen team's [release post for Qwen2.5](https://qwenlm.github.io/blog/qwen2.5-llm/) states none, and its technical report was not read; the card of [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) states none. For those two families the table says "not stated", and `--cutoff YEAR-MONTH` splits the answers of `recall` at a month of your choosing. A decision counts as before the cut-off when its meeting ended in that month or earlier. A stated cut-off is the publisher's statement about the training data, not something measured here.

**How a reply is read.** The rule is written down in [`src/fedspeak_bench/answers.py`](src/fedspeak_bench/answers.py) and is part of the measurement. A decision is named by raise, hold or lower or by a word of the same family ("increased", "hiked"; "unchanged", "maintained", "kept", "no change"; "cut", "reduced", "decreased"): a model that writes "Increased by 25 basis points" has answered. The word that opens the reply decides, unless "or", "and" or a slash follows it; otherwise the first line, if its words name one decision; otherwise the whole reply; otherwise the reply is unreadable and counts as wrong. The size is the first number before "basis points" or "bp", else a number of percentage points, else "quarter", "half" or "three-quarters" of a point, else the number after the decision's word, as in "raise 25". Negation is not understood. Each results file keeps the first eight different replies as they came and the first five that could not be read, so that the rule can be checked against them.


## Why a second part on remembering

A language model that has read the news up to its training cut-off may know what happened next. Asked to "forecast" from a 2019 text, it can answer from memory. The second part of this benchmark measures how much of the FOMC's record a model recalls from the date alone, year by year, against its stated cut-off. The papers it builds on, each read before being cited here:

- **Glasserman and Lin (2023)** study trading signals that GPT-3.5 draws from news headlines. They name two problems in backtests that overlap the model's training period: a look-ahead bias, because the model may know the returns that followed, and a distraction effect from what it knows about the company. With company names replaced by a placeholder, the headlines do better in their in-sample period (January 2015 to September 2021); after the model's training data ends, look-ahead bias is no longer a concern.
- **Sarkar and Vafa (2024)** show the bias directly. Given earnings calls from September to November 2019 and asked for the risks of 2020, Llama 2 mentions "COVID-19" in 6.8% of its answers although it was told to use only earlier information (12.2% without that instruction). GPT-4 guesses the year of calls whose dates were removed and recovers many of the removed company names. Their conclusion is that prompting alone does not solve the problem. They recommend models trained only on text from before the period studied and, at the least, reporting results before and after the model's cut-off separately.
- **Lopez-Lira, Tang and Zhu (2025)** find that GPT-4o recalls index levels, macroeconomic figures and the dates of headlines from its training period with high accuracy and recalls nothing after it; that telling the model to respect an earlier cut-off does not stop the recall; and that masking names and dates fails because the model reconstructs them. They conclude that such forecasts can be evaluated only on data after the cut-off.
- **Shah, Paturi and Chava (2023)** note the same issue in their own setting: a random split puts sentences of every year in both train and test. They repeat the exercise with a split by time (train on 1996 to 2019, test on 2020 to 2022) and get 0.7114 against 0.7113.

## Limitations

- **Small models, on a CPU.** The models run here have between half a billion and a few billion parameters, in the quantised builds the Ollama library gives by default, because that is what a free CI runner without a GPU can run. Nothing here says how a large or a hosted model does. The only answers of a hosted model scored are ChatGPT's of May 2023, as the paper's authors publish them.
- **Four wordings are four of many.** Each model is asked in up to four wordings and its scores can lie far apart; a fifth wording would give a fifth score. Three of the four differ only in the order of the labels, and that alone moves a score by up to 0.22 (see [The order of the labels](#the-order-of-the-labels)). The best figure of a model over its wordings is not its score: the table at the top is ordered by the mean.
- **Replies cut at 48 tokens.** The paper's wording asks for the label and then an explanation; here the explanation is cut. A model that explains before it answers would be read as unreadable, and each file counts the replies that were cut.
- **A run is not repeatable to the last answer.** Temperature 0 and a fixed seed, on one version of Ollama and one build of each model, named by its digest. Asked again the same way, five of nine combinations of model and wording changed between 1 and 40 of their 496 answers (see [Asked again](#asked-again)); the intervals here do not include that, and only the `definitions` wording was repeated. The same model in another quantisation, or served by other software, is another classifier.
- **The models may have read the test.** The labelled sentences have been public since 2023, and the FOMC texts they come from for longer. The pages of the Ollama library state no training cut-off for these models, so it cannot be ruled out here that a model saw the sentences with their labels. A good score would not prove that a model reads Fedspeak; a bad one is not explained away by it.
- **One test split.** 496 sentences give intervals about nine points wide. Differences smaller than that between two classifiers are not findings.
- **One reference.** "Right" means agreeing with the labels of one team of annotators, who report agreeing with each other on about 91% of the split sentences before resolving their differences. The neutral class is by its definition a mix of "signals both ways" and "not about the policy stance".
- **Sentences without their context.** A sentence is classified alone. The annotators' guide and the paper's sampling shaped what counts as hawkish; a different guide would give different labels.
- **English, the Federal Reserve, 1996 to 2022.** Nothing here speaks for other central banks, other languages or later years.
- **Which sentences.** `baselines` reads the split on Hugging Face (seed 944601). `published` reads the test sentences of all three splits from the files of ChatGPT's answers. The paper's train files for the other two splits and its breakdown by kind of document are not read.
- **The word list was not written for this.** It was made for policy statements and finds no phrase at all in 294 of the 496 test sentences (1,494 of all 2,480). It ignores negation ("does not expect to raise"), tense and who is speaking; cbdiff's README lists what it misreads.
- **Decisions on the target, and nothing else.** The record of decisions holds the target for the federal funds rate: raise, hold or lower, and by how much. Asset purchases, forward guidance, the discount rate and changes to the statement are not in it, and a "hold" covers meetings that changed a great deal else (the meetings of 2009 to 2014 are 48 holds).
- **A meeting is what the Board's pages call one.** A conference call or an unscheduled meeting is a decision only when the target moved, so the 28 conference calls and 3 unscheduled meetings since February 1994 that left it alone are not questions. The pages list two meetings on 15 and 16 September 2003, and both are holds here. The decision of 16 December 2008 is listed as "75-100" basis points, from 1.00 to a range of 0 to 0.25, and is kept that way.
- **Recall is asked one way.** A model is asked for the decision of a named meeting. A model can fail that and still know a great deal about the period: which way rates were moving, what else happened. So a low count here does not clear a model of look-ahead bias; a high one would convict it. The papers cited above test recall in other ways (index levels, macroeconomic figures, events) and on much larger models.
- **Two questions, one run each for the table.** The two questions differ in framing and in the order of the three words. Most of these models give the same word to nearly every meeting, and which word depends on the question, so the counts of a single question say more about the model's habit than about its memory. Every job was run twice and the answers were not always the same (see above).
- **Well-known facts.** The FOMC's decisions are reported everywhere, so a model need not have read the Federal Reserve's pages to know them, and nothing here says where a right answer was learnt.
- **No link to markets.** A score here says how often a classifier agrees with human labels. It says nothing about returns, and nothing here is a trading signal.

## Data sources and licences

- **Sentences and labels**: Shah, Paturi and Chava (2023), published by the authors as the Hugging Face dataset [`gtfintechlab/fomc_communication`](https://huggingface.co/datasets/gtfintechlab/fomc_communication) under **CC BY-NC 4.0**: non-commercial use, with credit. This repository does not contain or redistribute them. They are downloaded to your machine when you run a command, and the tests use rows written for them. If you use the data, cite the paper.
- **ChatGPT's replies to the test sentences**: the same authors' repository [`gtfintechlab/fomc-hawkish-dovish`](https://github.com/gtfintechlab/fomc-hawkish-dovish), folder `llm_prompt_test_labels`, read at one fixed commit. The paper states CC BY-NC 4.0 for its data, models and code. Not stored here either.
- **Word list**: [cbdiff](https://github.com/aalemoro/central-bank-diff), MIT.
- **Models**: pulled from the [Ollama library](https://ollama.com/library) by whoever runs `read`, each under its publisher's own licence, which its page there states. No model is stored here. The results files hold the answers the models gave and are this project's own, MIT like the code.
- **The `paper` wording**: the prompt of Shah, Paturi and Chava (2023), section 4.4. The paper is in the ACL Anthology, whose materials from 2016 on are under CC BY 4.0.
- **The FOMC's decisions**: pages of the [Board of Governors of the Federal Reserve System](https://www.federalreserve.gov/monetarypolicy/openmarket.htm) (the table of changes of the target and its archive, the FOMC calendar, the historical materials of each year). The Board's [disclaimer](https://www.federalreserve.gov/disclaimer.htm) says that information on its website is in the public domain and may be copied, and asks to be cited as the source. The table built from them is in the package, and 34 recorded pages are in `tests/fixtures`.
- **Sample sentences** (`src/fedspeak_bench/sample.csv`, `examples/my-sentences.csv`): written for this repository, MIT like the code.

The code sends nothing anywhere but to your own machine. Its only uses of the network are the download of those five files, from huggingface.co and raw.githubusercontent.com, and, only with `decisions --rebuild`, of the Federal Reserve's pages; `read` sends the sentences, and `recall` its questions, to the Ollama server on the same machine, and both refuse any other address.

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

The tests need no network and no model: `read` and `recall` are tested against a stand-in server on 127.0.0.1 that sends answers recorded from a real Ollama. CI runs the tests, and the commands of this page that work offline, on Linux (Python 3.10 and 3.12) and Windows at every push. The commands that download the dataset are run by the `Live data` workflow, started by hand; it also lists what the dataset's two homes hold, so that a change there is seen, and scores every results file of the package again from its answers.

The FOMC's decisions are tested on pages of federalreserve.gov recorded byte for byte by the `Record pages` workflow, which prints each page with its SHA-256 and commits nothing; `tests/fixtures/README.md` says which pages and when. The `Live data` workflow reads the same pages from the site and fails when they no longer give the table of the package, which is how the next meeting will show up.

The page has its own tests (`tests/test_site.py`): they read the written page as a tree, compare every cell of its tables with the JSON of the commands, count the marks of each row of the chart of decisions against the recorded answers, and check that the positions of the dots follow the scale. CI writes the page on both systems and checks it with `.github/scripts/check_page.py` (a whole document, elements closed in order, nothing a browser would fetch, links that lead somewhere); the `Site` workflow does the same and publishes it. The two pictures in `docs/` are taken by `docs/screenshots.py` with Playwright from the page as written; take them again after any change to `site.py` or `site.css`.

The MCP server's tools are plain functions of `src/fedspeak_bench/mcp_server.py`, tested without the SDK; with the SDK installed (`pip install -e ".[dev,mcp]"`) the tests also start the server as a client would and compare its answers with those functions. `tests/test_skill.py` holds the skill to the specification's rules for the frontmatter and runs every command the skill shows that needs neither a model nor a file of the reader's.

The `Models` workflow, also started by hand, is what runs the models: one job for each model and wording, on a Linux runner, for either task (`read` the sentences, or `recall` the decisions). It commits nothing. Each job prints its results file after a line with the file's SHA-256, and the file is copied from the job log into `src/fedspeak_bench/results/` and checked against that line. The jobs' logs are public, so they print answers and scores and never a sentence of the dataset or a reply to one.

## Licence

MIT. Copyright (c) 2026 Alessandro Gaudio. See [LICENSE](LICENSE). The dataset has its own licence, above.

Built with AI assistance.
