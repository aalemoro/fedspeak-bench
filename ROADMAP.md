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
- [ ] A wording that names the three labels in another order: both wordings name hawkish first, and a small model that answers hawkish to nearly every sentence may be answering the order
- [ ] The paper's wording with the paper's own limit of 1,000 tokens, on a model small enough to afford it, to see what the cut at 48 tokens costs
- [ ] The same model in another quantisation, to see how much of a score is the build
- [ ] Every model run more than once on purpose: at temperature 0 one model gave another label to 40 of 496 sentences on another runner
- [ ] Scores by source (minutes, press conferences, speeches) and by year, where the sample allows it
- [ ] Hosted models, only when a key is present as a repository secret

## Remembering

- [ ] What the FOMC decided at each meeting, read from the Federal Reserve's own pages (raise, hold or lower, and by how much), with tests on recorded pages
- [ ] The question put to a model with a date and no text, in at least two wordings; answers read by a documented rule
- [ ] Share of right answers by year, set against the training cut-off the model's publisher states, with intervals
- [ ] The look-ahead problem explained from the papers this builds on, each read before being cited

## Results and reach

- [x] Result tables committed as small files of this project's own making (never by a workflow), each with what produced it, and scored again from their answers by `leaderboard --recompute`
- [ ] A static leaderboard page, built from those tables and published with GitHub Pages through artifact deployment
- [ ] Use from an AI agent: JSON from every command, an MCP server over stdio for the read-only operations, and an Agent Skill
- [x] A logo, and a README whose shown outputs are compared with the commands (offline ones by the tests, the dataset's by the `Live data` workflow)
- [ ] Pictures made by the real code: the leaderboard page, a chart of recall by year
- [ ] Method notes and limitations in `docs/`
