# Cloud-Supervised Local Language Models on Long Clinical Records

TCSS 600 Independent Study, University of Washington Tacoma, Autumn 2026.
Aayush Modi. Advisor: Prof. Wei Cai.

This repository holds the code, the rules fixed before each analysis, and the result files of my independent study. It describes the final state of the study (December 2026).

**In one paragraph.** A small language model runs locally as a worker and reads long patient records from the LongHealth benchmark; a cloud model (`gemini-3.8-flash`) supervises it without reading the full record: it sees the question, the options and the worker's short findings with their supporting quotes. I tested whether this comes close to the cloud model reading the whole record alone, and at what cost. With the 4B worker on my laptop it did not: on the 91 questions that need the record, the supervised 4B system scored 48 and 49 against cloud alone's 82. With the 27B worker on a lab workstation, the gap mostly closed, and in a single exploratory run 27B reading the whole record in one call, with no cloud call at all, scored 77. Together these results are consistent with one bottleneck, as this pipeline poses the task: whether the local worker reads the record completely and correctly.

## Contents

1. [Questions and answers](#questions-and-answers)
2. [Key results](#key-results)
3. [Reproduce every results table](#reproduce-every-results-table)
4. [How the study was run](#how-the-study-was-run)
5. [Rules fixed before the data](#rules-fixed-before-the-data)
6. [Corrections and limitations](#corrections-and-limitations)
7. [Repository layout](#repository-layout)
8. [Running the experiments](#running-the-experiments)
9. [Reporting rule and benchmark text](#reporting-rule-and-benchmark-text)

## Questions and answers

| question | status | answer |
|---|---|---|
| **Question A** (primary from November 5; RQ2 of my proposal): do the supervised arms, plan once and check every step, with the 4B worker, come within 10 points of cloud alone on the 91 record-dependent questions, and at what cost? | answered | No. Both 4B arms were worse than cloud alone (more than 36 points below), at about a tenth of its cloud cost. |
| **Question B** (exploratory; RQ1): does the worker's log-prob signal pick the steps worth reviewing? | cannot be judged | Under the pre-registered rule, the signal is judged only if reviewing every step beats plan once. It did not, with either worker, so there was nothing for the signal to save. |
| **27B worker** (exploratory; RQ3): what changes with a stronger worker? | answered descriptively | The supervised 27B arms were inconclusive on the 91 and close on all 200. 27B needed far fewer redos than 4B. 27B alone reading the whole record in one call (Option A) was not detectably different from the supervised 27B arms. |

Question A became primary on November 5, when the oracle, the agreement signal, the random controls and the Holm tests were paused with my advisor's agreement; MinionS was dropped with his permission on November 13. The rule files below record each change.

## Key results

Evaluation set: 20 patients and 200 questions, of which the 91 record-dependent questions are the primary set. Each record is padded with two other patients' records (N = 2). Supervisor `gemini-3.8-flash`; one run per arm; graded against LongHealth's gold answers by the strict JSON rule. Each cell is a count of correct answers.

| arm | 4B, of 91 | 27B, of 91 | 4B, of 200 | 27B, of 200 |
|---|---|---|---|---|
| cloud alone (whole record, no worker) | 82 | 82 | 184 | 184 |
| plan once | 48 (worse) | 74 (inconclusive) | 138 | 175 |
| check every step | 49 (worse) | 75 (inconclusive) | 139 | 175 |
| triggered log-prob (exploratory) | 46 | 76 | 137 | 177 |
| local alone, per-chunk vote (no supervisor) | 35 | 56 | 107 | 139 |
| 27B alone, whole record in one call (Option A) | | 77 (inconclusive) | | 178 |

- **Verdicts** (the words in parentheses) follow the rule of my amendment dated November 13 (pushed November 12): an arm is close if the whole 95 percent patient cluster interval of its difference from cloud alone lies above minus 10 points, worse if it lies below, and inconclusive otherwise. They are given for the two primary arms and, as my note of November 23 fixed, for Option A.
- **Option A**, one call over the whole record with no supervisor, was 5.5 points below cloud alone on the 91 (interval minus 10.9 to minus 1.1, so inconclusive) and not detectably different from the three supervised 27B arms (every interval includes 0), with no cloud call. Its 4 cut replies count as wrong; counting them right does not change its verdict.
- **Cost.** Plan once used about a tenth of cloud alone's cloud dollars with either worker. That saves about 2.4 cents per question for minutes of local worker time, which has little practical value.
- **Review.** Across all 200 questions with the 4B worker, check every step made 735 cloud reviews; they rescued 5 answers and broke 4.
- The 27B results are exploratory. The 27B supervised arms come from a run of November 6, before my current guards; no prompt in it was cut.

## Reproduce every results table

One command rebuilds every results table and result number of the final report from the logs and checks the result against the files in `Weekly261202/results/`. It is read-only and calls no model or cloud service. Run it from `Weekly261202/`:

```bash
python rebuild_all.py --logs-root <folder with the logs> --code-root <repository root> \
    --option-a-log <path to whole_record_27b_eval_wr27_eval.jsonl> --out <new folder>
```

What it does:

1. `rebuild_tables.py` checks the SHA-256 of the 18 input files named in `rebuild_manifest.json`, reruns the analysis scripts for the 4B worker, the 27B worker and 27B alone, and requires every fresh result to equal the result file the reports used.
2. `score_option_a.py` checks its code and input hashes, rebuilds the 200 Option A records, regrades every reply, and requires the reported counts to match.
3. Each of the five output files (`tables.md`, `per_question_results.csv`, `input_hashes.txt`, `option_a_results.json`, `option_a_per_question.csv`) must equal the pushed file byte for byte.

Exit code 0 means every results table was reproduced exactly. The report's warmup and lab-hours tables are taken from the warmup logs and from `Weekly261202/lab-machine-log.md`, not rebuilt by this command. It passed every check from a fresh clone on December 6, 2026. The logs themselves are not in the repository, because they contain benchmark text; their names and hashes are in the manifest. `results/tables.md` was written before Option A was scored, so its Option A row reads "not scored yet"; Option A's numbers are in `option_a_results.json`.

The question-level oracle in the final report (post hoc, descriptive) comes from `Weekly261202/oracle_question_level.py`, run from the repository root with `python Weekly261202/oracle_question_level.py`. It reads `results/per_question_results.csv`, uses the same frozen interval function (`analyze_a.compare`), and first reproduces two reported intervals as a check; its output is in `results/oracle_question_level.txt`.

## How the study was run

- **Benchmark.** LongHealth: fictional patient records with five-option questions. 20 warmup questions (one per patient) were used for prompts and thresholds only; 200 evaluation questions (10 per patient) were fixed by hash before any evaluation run.
- **The 91 record-dependent questions.** Given only the question and its options, never the record, the cloud model answered 109 of the 200 correctly in at least 3 of 5 runs. The other 91 need the record and form the primary set, fixed and pushed on November 11, before any arm was scored against it.
- **Workers.** `qwen3:4b` on my laptop (4 GB GPU, context 3,072) and `qwen3.8:27b` on a lab workstation, both through Ollama, temperature 0.
- **Supervisor.** `gemini-3.8-flash`. It writes a plan of steps, may review the worker's findings for a step and ask for one redo, and writes the final answer. It never sees the record.
- **Arms.** Plan once (no review), check every step (every step reviewed), triggered log-prob (only steps with low worker confidence reviewed), local alone (the worker votes over the record piece by piece, no supervisor), cloud alone (the cloud model reads the whole padded record), and Option A (27B reads the whole padded record in one call).
- **Statistics.** Paired comparisons on the same questions, with 95 percent intervals from a bootstrap that resamples whole patients, because questions about one patient share one record.

## Rules fixed before the data

| rule file | what it fixes | in the repository |
|---|---|---|
| `Weekly261028/frozen-rules-2026-10-24.md` | JSON final answers, thinking levels, context windows, padding and the gap decision rule | [ae1af47](https://github.com/Aayush1259/tcss600/commit/ae1af47) |
| `Weekly261104/pre-registration-2026-11-03.md` | the protocols, the analysis, the tests | [06fd446](https://github.com/Aayush1259/tcss600/commit/06fd446), before the evaluation runs |
| `Weekly261104/correction-2026-11-04.md` | the cut prompts and the MinionS replies found on November 4 | [221db95](https://github.com/Aayush1259/tcss600/commit/221db95) |
| `Weekly261111/amendment-2026-11-11-record-dependent.md` | the 91 record-dependent questions as the primary set | [0fe7130](https://github.com/Aayush1259/tcss600/commit/0fe7130) |
| `Weekly261111/amendment-2026-11-13-cloud-alone-and-analysis.md` | cloud alone, failed questions, and how "close" is decided (agreed November 12) | [2fa69d0](https://github.com/Aayush1259/tcss600/commit/2fa69d0) |
| `Weekly261118/amendment-2026-11-14-4b-pipeline.md` (Amendment 2) | the guarded 4B pipeline, its checks, the threshold, scoring and cost | [7c6d7cb](https://github.com/Aayush1259/tcss600/commit/7c6d7cb), before the first 4B evaluation batch |
| `Weekly261125/amendment-2026-11-21-final-scope.md` (Amendment 3) | the final scope: the 27B scoring, the split of the 34 lost questions, 27B alone, the drift check | [209e846](https://github.com/Aayush1259/tcss600/commit/209e846) |
| `Weekly261125/note-2026-11-23-27b-alone.md` | the two 27B alone designs and how they are read | [412bbb3](https://github.com/Aayush1259/tcss600/commit/412bbb3); written before any 27B alone call and pushed after Option B ran, with its rules unchanged |
| `Weekly261125/note-2026-11-25-option-a-rules.md` | Option A's probe, its token count, its halt rules, a second reading and the reply schema | [8ae293c](https://github.com/Aayush1259/tcss600/commit/8ae293c), [733fdcd](https://github.com/Aayush1259/tcss600/commit/733fdcd), [1f69d3c](https://github.com/Aayush1259/tcss600/commit/1f69d3c), [359b0c8](https://github.com/Aayush1259/tcss600/commit/359b0c8), each before the step it governs |
| `Weekly261202/note-2026-12-01-option-a-scoring.md` | which rule applies to Option A's 4 cut replies (Amendment 2), the sensitivity check, what is computed and the checks before any number | [2b8ff0b](https://github.com/Aayush1259/tcss600/commit/2b8ff0b), before any Option A grade |

## Corrections and limitations

- **Week 3 grader.** A matching fix for short gold answers changed the Week 3 scores; I corrected them on October 20 and 21 and pushed the corrections on November 2.
- **Cut prompts and MinionS (found November 4).** Ollama cut long prompts without an error, and the MinionS runner sent each round's jobs as one conversation, so it got one reply per round. The affected results were set aside. From November 13 on, every worker call is guarded: `"truncate": false`, a check of each prompt's token count, a check that the model stays in GPU memory, and a stop on any failed check. The MinionS fix I first named on November 4 was wrong; Amendment 2 records the right one, and MinionS was later dropped.
- **27B alone, Option A.** Its first warmup failed its reply check: with no reply schema the model wrote its reasoning before the JSON answer and many replies hit the 300-token limit. I fixed the reply format in section 6 of the November 25 note before a fresh warmup, which passed every check. No evaluation question had been sent. The 200 evaluation questions ran on November 29 to 30 with no halt and no failed question; 4 of the 200 replies used the whole 2,048-token budget, over the 1 percent limit. Amendment 2 keeps such results in the analysis with the count reported, so I scored Option A with the 4 counted wrong, under a note pushed before any grade. Prof. Cai confirmed this reading on December 3.
- **Paused and dropped items.** The oracle, the agreement signal, the random controls and the Holm tests were paused on November 5; MinionS was dropped under my advisor's permission of November 13. Each is a stated limitation, not a result.
- **Limits of the design.** One run per arm, 20 patients, and a 91-question primary set chosen by the cloud model's misses without the record. The supervised arms' final-answer prompt gives an example letter that cloud alone's prompt does not. The worker never sees the answer options, and the plan is written before the record is read; both are choices of this pipeline, not of supervision itself. The 4B and 27B workers differ in model generation, context and hardware, not only in size.

## Repository layout

Each folder is named after the weekly report it belongs to and runs on its own: modules used across weeks (`grader.py`, `data_loader.py`, `runlog.py`, `cloud_only.py`) are copied into each folder in the version used that week, and later scripts check the frozen ones by SHA-256. The weekly reports themselves are not in the repository.

| folder | week | what it holds |
|---|---|---|
| `Weekly261014/` | Weeks 1 and 2 | Pilot code on the lab machine (`bosgame/`) and on the laptop (`laptop/`), and the lab machine setup log. |
| `Weekly261021/` | Week 3 | The baseline harness (data loader, rule-based grader, run logger), the 27B local-only, cloud-only and 4B chunked baselines, the regrade and hand-check tools, the Week 3 status and the note on the 4B design. |
| `Weekly261028/` | Week 4 | JSON final answers, padding N = 2, the MinionS warmup runners for both workers, the frozen rules of October 24 and the lab machine log. |
| `Weekly261104/` | Week 5 | The pre-registration and its dated correction, the shared-parts pipeline, the evaluation protocols and the paired tests. |
| `Weekly261111/` | Weeks 6 and 7 | The amendments of November 11 and 13, the closed-book script and the script that forms the record-dependent set, cloud alone with its tests, the guarded 4B worker calls and the 4B alone vote. |
| `Weekly261118/` | Week 7 | Amendment 2, the guarded shared-parts runner and its count check, the threshold script, the scorer, 4B alone on the evaluation set, the analysis (`analyze_a.py`), the chart and `results/` (the Question A results, the chart and the list of the 91). |
| `Weekly261125/` | Week 8 | Amendment 3, the 27B scoring option and its count check, the drift check, the two 27B alone notes, the per-chunk vote (`local_alone_27b.py`) and the whole record (`whole_record_27b.py`) with their tests, and the comparison of 27B alone with 4B alone. |
| `Weekly261202/` | Week 9 | The environment (`environment.md`, `requirements.txt`) and the fixed question sets (`question_sets/`); `rebuild_all.py`, which runs the two rebuild scripts with one command; `rebuild_tables.py` with its input manifest (`rebuild_manifest.json`); Option A's scoring note, script and test (`note-2026-12-01-option-a-scoring.md`, `score_option_a.py`, `test_score_option_a.py`); the results in `results/` (the rebuilt tables, the per-question results, the input hashes, `option_a_results.json`, `option_a_per_question.csv`); and the lab machine log of hours used (`lab-machine-log.md`). |

## Running the experiments

1. Set up WSL Ubuntu (laptop) or Linux (lab machine), Python, Ollama 0.40.3 and the models in `Weekly261202/environment.md`, and install `Weekly261202/requirements.txt`.
2. Download LongHealth's `benchmark_v5.json` to `~/LongHealth/data/` and copy `Weekly261202/question_sets/warmup_ids.json` and `eval_ids.json` to your home folder; check them against `SHA256SUMS.txt`.
3. Put the Gemini key in a `.env` file as `GEMINI_API_KEY`; git ignores it.
4. Run each script from inside its week folder. Each script's opening comment gives its commands, and run logs go to the folder named by `BASELINE_LOG_DIR`. From Week 7 on, the scripts that call the cloud stop at the cost caps their amendment sets.

## Reporting rule and benchmark text

Every number in a weekly report states the protocol, the worker model, the supervisor model and the grading method. Run logs store full prompts and answers so every reported number can be checked against the code and the logs; they contain benchmark text and stay out of the repository.

On November 29 I removed three files that held LongHealth answer-option text: `Weekly261014/bosgame/pilot_results_27b.json`, `Weekly261014/bosgame/pilot_results_27b_batch2.json` and `Weekly261021/handcheck-results.md`. Earlier commits still contain them. `Weekly261014/bosgame/grade_hardened.py` reads the two pilot files; `pilot_27b.py` writes such a file on the lab machine (the version kept here writes the second batch). The hand-check totals are in `Weekly261021/progress-status.md`, and the `grader.py` comments that name `docs/handcheck-results.md` are left as they are, because later scripts check those files by SHA-256.

### Paths before the reorganization of November 2

| Before | Now |
|---|---|
| `bosgame/`, `laptop/` | `Weekly261014/bosgame/`, `Weekly261014/laptop/` |
| `docs/lab-machine-setup-log.md` | `Weekly261014/` |
| Week 3 files in `harness/`, `docs/handcheck-results.md`, `docs/progress-status.md`, `docs/decision-4b-local-only-design.md` | `Weekly261021/` |
| Week 4 files in `harness/`, `docs/frozen-rules-2026-10-24.md`, `docs/lab-machine-log.md` | `Weekly261028/` |

Links in my earlier reports use the old paths. They still work at commit `6de8c96`: <https://github.com/Aayush1259/tcss600/tree/6de8c96>
