# The same question, asked again

Results files of runs that repeat a run whose file is in `src/fedspeak_bench/results`: the same build of the model, the same wording, settings and version of Ollama, on whatever machine GitHub assigned to the job. One folder for each run of the `Models` workflow, named by the run's number. Each file was taken from its job's log and checked against the SHA-256 printed there.

```console
$ fedspeak-bench compare src/fedspeak_bench/results repeats/52234984039 repeats/52458317528 repeats/52458327112
```

| Folder | Run | What it is |
| --- | --- | --- |
| `52234984039` | [28 December 2026](https://github.com/aalemoro/fedspeak-bench/actions/runs/52234984039) | A run that was stopped after five of its jobs had finished; the run that replaced it is the one in the package |
| `52458317528` | [29 December 2026](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458317528) | The `definitions` wording again, beside the two reordered wordings (whose files are in the package) |
| `52458327112` | [29 December 2026](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458327112) | The `definitions` wording once more |
| `52689332008` | [30 December 2026](https://github.com/aalemoro/fedspeak-bench/actions/runs/52689332008) | The second part: the eight models asked what the FOMC decided at each meeting, in both questions, for the first time. The run that followed it a quarter of an hour later is the one in `src/fedspeak_bench/results/recall`; its files also keep the first replies |

The files about decisions, in `repeats/52689332008`, repeat the files of `src/fedspeak_bench/results/recall`. They are compared with the same command, apart from the files about sentences:

```console
$ fedspeak-bench compare src/fedspeak_bench/results/recall repeats/52689332008
```

Both runs of that part record the processor in each file (`run.processor`), and `compare` prints it for the runs that differ.

## Which processor answered

This table is about the files of the reading part.


The files written from 29 December on record the processor (`run.processor`). The files of 28 December do not; for them the processor is the line "4 processors: ..." that the step "The machine, and what the server says of itself and of the model" printed in the job's log. The last column counts the sentences that got another answer than in the file of the package.

| Model | Wording | Day | Run | File in | Processor | Read from | Differs from the package's on |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma3:1b` | definitions | 28 Dec | [52236044426](https://github.com/aalemoro/fedspeak-bench/actions/runs/52236044426) | `src/fedspeak_bench/results` | AMD EPYC 9V74 80-Core Processor | the job's log | 0 |
| `gemma3:1b` | definitions | 29 Dec | [52458317528](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458317528) | `repeats/52458317528` | AMD EPYC 7763 64-Core Processor | the file | 15 |
| `gemma3:1b` | definitions | 29 Dec | [52458327112](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458327112) | `repeats/52458327112` | Intel(R) Xeon(R) 6975P-C | the file | 13 |
| `gemma3:4b` | definitions | 28 Dec | [52236044426](https://github.com/aalemoro/fedspeak-bench/actions/runs/52236044426) | `src/fedspeak_bench/results` | AMD EPYC 9V74 80-Core Processor | the job's log | 0 |
| `gemma3:4b` | definitions | 29 Dec | [52458317528](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458317528) | `repeats/52458317528` | AMD EPYC 9V45 96-Core Processor | the file | 0 |
| `gemma3:4b` | definitions | 29 Dec | [52458327112](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458327112) | `repeats/52458327112` | AMD EPYC 7763 64-Core Processor | the file | 21 |
| `llama3.2:1b` | definitions | 28 Dec | [52236044426](https://github.com/aalemoro/fedspeak-bench/actions/runs/52236044426) | `src/fedspeak_bench/results` | AMD EPYC 9V74 80-Core Processor | the job's log | 0 |
| `llama3.2:1b` | definitions | 28 Dec | [52234984039](https://github.com/aalemoro/fedspeak-bench/actions/runs/52234984039) | `repeats/52234984039` | AMD EPYC 9V74 80-Core Processor | the job's log | 0 |
| `llama3.2:1b` | definitions | 29 Dec | [52458317528](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458317528) | `repeats/52458317528` | AMD EPYC 7763 64-Core Processor | the file | 1 |
| `llama3.2:1b` | definitions | 29 Dec | [52458327112](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458327112) | `repeats/52458327112` | AMD EPYC 9V74 80-Core Processor | the file | 0 |
| `llama3.2:1b` | paper | 28 Dec | [52236044426](https://github.com/aalemoro/fedspeak-bench/actions/runs/52236044426) | `src/fedspeak_bench/results` | AMD EPYC 7763 64-Core Processor | the job's log | 0 |
| `llama3.2:1b` | paper | 28 Dec | [52234984039](https://github.com/aalemoro/fedspeak-bench/actions/runs/52234984039) | `repeats/52234984039` | AMD EPYC 9V45 96-Core Processor | the job's log | 0 |
| `llama3.2:3b` | definitions | 28 Dec | [52236044426](https://github.com/aalemoro/fedspeak-bench/actions/runs/52236044426) | `src/fedspeak_bench/results` | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz | the job's log | 0 |
| `llama3.2:3b` | definitions | 29 Dec | [52458317528](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458317528) | `repeats/52458317528` | AMD EPYC 7763 64-Core Processor | the file | 15 |
| `llama3.2:3b` | definitions | 29 Dec | [52458327112](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458327112) | `repeats/52458327112` | AMD EPYC 9V45 96-Core Processor | the file | 0 |
| `qwen2.5:0.5b` | definitions | 28 Dec | [52236044426](https://github.com/aalemoro/fedspeak-bench/actions/runs/52236044426) | `src/fedspeak_bench/results` | AMD EPYC 9V45 96-Core Processor | the job's log | 0 |
| `qwen2.5:0.5b` | definitions | 28 Dec | [52234984039](https://github.com/aalemoro/fedspeak-bench/actions/runs/52234984039) | `repeats/52234984039` | AMD EPYC 9V45 96-Core Processor | the job's log | 0 |
| `qwen2.5:0.5b` | definitions | 29 Dec | [52458317528](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458317528) | `repeats/52458317528` | INTEL(R) XEON(R) PLATINUM 8573C | the file | 0 |
| `qwen2.5:0.5b` | definitions | 29 Dec | [52458327112](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458327112) | `repeats/52458327112` | AMD EPYC 9V74 80-Core Processor | the file | 0 |
| `qwen2.5:1.5b` | definitions | 28 Dec | [52236044426](https://github.com/aalemoro/fedspeak-bench/actions/runs/52236044426) | `src/fedspeak_bench/results` | Intel(R) Xeon(R) 6975P-C | the job's log | 0 |
| `qwen2.5:1.5b` | definitions | 28 Dec | [52234984039](https://github.com/aalemoro/fedspeak-bench/actions/runs/52234984039) | `repeats/52234984039` | AMD EPYC 9V74 80-Core Processor | the job's log | 40 |
| `qwen2.5:1.5b` | definitions | 29 Dec | [52458317528](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458317528) | `repeats/52458317528` | Intel(R) Xeon(R) 6973P-C | the file | 0 |
| `qwen2.5:1.5b` | definitions | 29 Dec | [52458327112](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458327112) | `repeats/52458327112` | Intel(R) Xeon(R) 6975P-C | the file | 0 |
| `qwen2.5:7b` | definitions | 28 Dec | [52236044426](https://github.com/aalemoro/fedspeak-bench/actions/runs/52236044426) | `src/fedspeak_bench/results` | AMD EPYC 9V45 96-Core Processor | the job's log | 0 |
| `qwen2.5:7b` | definitions | 29 Dec | [52458317528](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458317528) | `repeats/52458317528` | AMD EPYC 9V74 80-Core Processor | the file | 0 |
| `qwen2.5:7b` | definitions | 29 Dec | [52458327112](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458327112) | `repeats/52458327112` | AMD EPYC 9V45 96-Core Processor | the file | 0 |
| `smollm2:1.7b` | definitions | 28 Dec | [52236320896](https://github.com/aalemoro/fedspeak-bench/actions/runs/52236320896) | `src/fedspeak_bench/results` | AMD EPYC 9V45 96-Core Processor | the job's log | 0 |
| `smollm2:1.7b` | definitions | 28 Dec | [52234984039](https://github.com/aalemoro/fedspeak-bench/actions/runs/52234984039) | `repeats/52234984039` | AMD EPYC 9V74 80-Core Processor | the job's log | 0 |
| `smollm2:1.7b` | definitions | 29 Dec | [52458317528](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458317528) | `repeats/52458317528` | INTEL(R) XEON(R) PLATINUM 8573C | the file | 0 |
| `smollm2:1.7b` | definitions | 29 Dec | [52458327112](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458327112) | `repeats/52458327112` | AMD EPYC 7763 64-Core Processor | the file | 0 |
