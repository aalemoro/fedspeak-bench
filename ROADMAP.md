# Roadmap

Two parts. **Reading**: do language models label sentences from FOMC communications the way human annotators did? **Remembering**: do they already know what the FOMC decided on a given day, so that a "forecast" of it is recall?

## Reading

- [x] The three labels and the scores: accuracy with a Wilson interval, macro and weighted F1 with bootstrap intervals, unreadable answers counted as wrong
- [x] The sentences of Shah, Paturi and Chava (2023), downloaded at run time from where the authors publish them, checked against a recorded checksum and never committed here (CC BY-NC 4.0)
- [x] Two baselines: the majority class, and the word list of [cbdiff](https://github.com/aalemoro/central-bank-diff)
- [x] The baselines beside the figures published in the paper (rule-based, zero-shot ChatGPT, fine-tuned RoBERTa-large), copied from its Table 5, with what differs in data, split and metric written down
- [x] The answers of ChatGPT that the paper's authors publish sentence by sentence, scored here on their three test splits, so that one published figure is recomputed and not only copied (0.5868, as published)
- [x] The paper's other two test splits (seeds 5768 and 78516), read from those files, so that the baselines are averaged the way the paper averages
- [x] The rule that reads a model's reply as a label or as unreadable, with tests on replies written by hand
- [x] A paired comparison of two classifiers on the same sentences (bootstrap of the difference), since overlapping intervals do not settle which is better
- [x] Small open models run locally through Ollama in a workflow started by hand, on a CPU runner: model name, digest, quantisation, prompts and seed recorded with every result
- [x] At least two wordings of the prompt for every model; refusals and unreadable answers counted, never dropped
- [x] The same wording with the three labels named in each of three orders, every label first once, second once and last once: the order alone moves a score by up to 0.22
- [ ] The paper's wording with the paper's own limit of 1,000 tokens, on a model small enough to afford it, to see what the cut at 48 tokens costs
- [ ] The same model in another quantisation, to see how much of a score is the build
- [x] Every model run more than once on purpose in one wording, and `compare` to count the sentences on which runs differ: five of nine combinations changed between 1 and 40 of 496 answers, never between two runs on the same model of processor
- [ ] The repeats extended to the other wordings, and enough runs for each model to give a score with the spread between runs beside it
- [ ] Scores by source (minutes, press conferences, speeches) and by year, where the sample allows it
- [ ] Hosted models, only when a key is present as a repository secret

## Remembering

- [x] What the FOMC decided at each meeting, read from the Federal Reserve's own pages (raise, hold or lower, and by how much), with tests on recorded pages: 273 decisions from February 1994 to December 2026, and `decisions --rebuild` to check the table against the pages again
- [x] The question put to a model with the days of a meeting and no text, in two wordings (`recall`); the reply read as a decision and a size by a documented rule, with tests on replies written by hand
- [x] Right answers by year and on either side of the training cut-off the model's publisher states, with intervals, beside two answers that need no model (`recalled`): eight small local models, none of which knows the record meeting by meeting
- [x] Every model asked twice, and `compare` reading the files of this part too
- [x] The look-ahead problem explained from the papers this builds on, each read before being cited
- [ ] A third question that keeps the framing of one and the order of words of the other, to tell the two apart
- [ ] The direction of the changes as a figure of its own: of the 93 meetings at which the target moved, how many a model puts on the right side
- [ ] Larger models: the papers that find recall worked with models far larger than these (a hosted model needs a key as a repository secret)

## Results and reach

- [x] Result tables committed as small files of this project's own making (never by a workflow), each with what produced it, and scored again from their answers by `leaderboard --recompute`
- [x] The leaderboard turned on its side (`leaderboard --by-wording`): a line a model, a column a wording
- [x] A static page of the results (`site`), drawn from the JSON of the other commands: built and checked by a workflow at every push and deployed with GitHub Pages through artifact deployment, so that the workflow commits nothing. Published once Pages is switched on for the repository
- [ ] The page seen in Safari and Firefox; a label for a single mark of the chart of decisions (which meeting, what size the model gave); a page for a results folder of the reader's own
- [x] Use from an AI agent: JSON from every command, an MCP server over stdio for the read-only operations (`mcp`, four tools), and an Agent Skill tested by a fresh agent in an empty folder
- [ ] The MCP server tried in the applications themselves (Claude Code, Claude Desktop, Codex, Cursor), and Cursor's configuration read at the source; the corrected skill put to a second agent; `recalled --by-year --json`, which today prints the same document as without `--by-year`
- [x] A logo, and a README whose shown outputs are compared with the commands (offline ones by the tests, the dataset's by the `Live data` workflow)
- [x] Pictures made by the real code: the page, with the chart of the decisions and each model's answers meeting by meeting, and the chart of the reading scores by wording
- [ ] Method notes and limitations in `docs/`
