# Note of December 1, 2026: how Option A is scored, fixed before any grade is seen

This note adds to section 4 of my note of November 23 and sections 3, 5 and 6 of my note of November 25. It is written and pushed before Option A is scored. No Option A grade has been computed or looked at: the run printed only whether a letter was read, and the check printed only counts.

## 1. Where Option A stands

The 200 evaluation questions ran on November 29 to 30 as run `wr27_eval` on the lab machine: 200 answered, no halt, no failed question. The full check passed every test but one: 4 of the 200 replies used the whole reply budget of 2,048 tokens (patient_13 q5, patient_15 q12, patient_18 q5, patient_20 q10), which is 2.0 percent against the limit of 1 percent. These 4 are also the only replies in which cloud alone's strict reading finds no letter. The run's files are frozen on the lab machine with their hashes (the evaluation log starts `a87d30e3`).

## 2. Which written rule applies

- Amendment 2, section 3 is the only written rule on replies that use the whole reply budget. Such a reply "is kept and counted"; when such replies pass 1 percent, "the results stay in the analysis with the count reported; the reply budget is never changed on the evaluation set; and I write to you". The note of November 25 applies the same limit to Option A (section 6).
- Section 3 of the note of November 25 covers a halted or partial run. Option A did not halt and is not partial: all 200 questions were answered, and a cut reply is kept, not refused.
- So Option A is scored by Amendment 2: the 4 cut replies count as wrong, as any reply with no letter does, and the count of 4 is reported with every result. The reply budget stays 2,048.
- I wrote to Prof. Cai in Weekly Report 9 before scoring. If he decides on a descriptive report only, no number below changes; only the verdict word is dropped.

## 3. A sensitivity check, fixed now

The comparison with cloud alone on the 91 is computed a second time with the 4 cut questions counted right. If the verdict ("close", "worse" or "inconclusive") is not the same both times, Option A is reported as inconclusive. Both results are reported.

## 4. What is computed

Nothing here is new; it is the list of the notes of November 23 and 25.

- The primary reading: cloud alone's strict rule (`grader.grade_json`, unchanged); a reply with no letter is wrong. Option A minus cloud alone on the 91 (with the verdict) and on the 200, with the patient cluster interval of my amendment of November 13 (`analyze_a.compare`, unchanged: 10,000 replicates, seed 20261105), the questions only one side got right, and the question level interval beside it.
- The second, descriptive reading of the note of November 25, section 5, on Option A's replies and on cloud alone's replies. Exactly: every place in the reply where the field name "answer" in double quotes is followed by optional spaces, a colon, optional spaces and a single letter A to E (either case) in double quotes is read; if all give the same letter, that is the answer; if there is none, or two different letters, the reply has no letter and is wrong. The letter is graded by `grader.matches`, as in the primary reading. The difference and the patient cluster interval are reported on the 91 and the 200, with no verdict.
- How many Option A replies have no letter in the primary reading but one letter in the second; the same for cloud alone; and how many cloud alone replies the strict rule could not read.
- Question by question, with no verdict: Option A against Option B (the per-chunk vote) and against the three supervised 27B arms of November 6, on the 91 and the 200 (the difference, the interval, and the questions only one side got right).
- The largest prompt (39,051 tokens as Ollama reports it) and the cut count, 4 of 200.
- A per-question file with 0 or 1 only (no question text, options, letters or gold), for the table rebuild.

## 5. Checks before any number is written

The script (`score_option_a.py`) stops with no result if any of these fails:

- the code it uses has the pushed hashes (`analyze_a.py`, `paired_tests.py`, `grader.py`, `data_loader.py`), and every log has the hash of its backup;
- the Option A log has exactly 200 rows, all answered, one per question, the same 200 as cloud alone;
- for every question, the record rebuilt from the benchmark at padding N = 2 has the same record hash, question hash, gold answer and padding patients as the Option A row, and the same padding as cloud alone and the same record as Option B;
- regrading every Option A and cloud alone reply with `grader.grade_json` gives the letter and the result stored in the log, on every row;
- cloud alone, Option B and the three supervised 27B arms, rebuilt from their logs, give the counts already reported.

## 6. Where it runs

On the laptop in WSL, from a work folder that holds copies of the pushed code, reading copies of the logs. It calls no model and no cloud service. The output and a console copy are backed up with their hashes before the result is reported.

These rules do not change after any Option A result is seen.
