# Roadmap

Two parts. **Reading**: do language models label sentences from FOMC communications the way human annotators did? **Remembering**: do they already know what the FOMC decided on a given day, so that a "forecast" of it is recall?

## Reading

- [x] The three labels and the scores: accuracy with a Wilson interval, macro and weighted F1 with bootstrap intervals, unreadable answers counted as wrong
- [ ] The sentences of Shah, Paturi and Chava (2023), downloaded at run time from where the authors publish them, checked against a recorded checksum and never committed here (CC BY-NC 4.0)
- [ ] Two baselines: the majority class, and the word list of [cbdiff](https://github.com/aalemoro/central-bank-diff)
- [ ] The baselines beside the figures published in the paper (rule-based, zero-shot ChatGPT, fine-tuned RoBERTa-large), with every difference in data, split and metric written down
- [ ] Small open models run locally through Ollama in a workflow started by hand, on a CPU runner: model name, digest, quantisation, prompts and seed recorded with every result
- [ ] At least two wordings of the prompt for every model; refusals and unreadable answers counted, never dropped
- [ ] Scores by source (minutes, press conferences, speeches) and by year, where the sample allows it
- [ ] Hosted models, only when a key is present as a repository secret

## Remembering

- [ ] What the FOMC decided at each meeting, read from the Federal Reserve's own pages (raise, hold or lower, and by how much), with tests on recorded pages
- [ ] The question put to a model with a date and no text, in at least two wordings; answers read by a documented rule
- [ ] Share of right answers by year, set against the training cut-off the model's publisher states, with intervals
- [ ] The look-ahead problem explained from the papers this builds on, each read before being cited

## Results and reach

- [ ] Result tables committed as small files of this project's own making (never by a workflow), each with what produced it
- [ ] A static leaderboard page, built from those tables and published with GitHub Pages through artifact deployment
- [ ] Use from an AI agent: JSON from every command, an MCP server over stdio for the read-only operations, and an Agent Skill
- [ ] A logo, pictures made by the real code, and a README whose every command is run in CI
- [ ] Method notes and limitations in `docs/`
