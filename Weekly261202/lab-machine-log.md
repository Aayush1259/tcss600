# Lab Machine Log (bosgame)

Hours used against the proposal's Section 6 plan (core 42 hours, optional 8,
if-needed 10). Machine time is taken from the run logs' timestamps; attended
sessions are noted where they differ. The server is shared with other members
of Prof. Cai's lab, so heavy runs are coordinated before they start.

Plan by week: Week 2: 2 hours (setup, smoke test, throughput). Week 3: 6 hours
(27B local-only baseline). Week 4: 8 hours (MinionS baseline, 27B). Week 5:
4 hours (shared parts, thresholds). Week 6: 4 hours (first 27B shared-parts
runs). Week 7: 12 hours (all protocols, 27B; 4B on the lab machine).

## Week 2 (Oct 7 to 13)

- Oct 13: SSH and Ollama setup, qwen3.8:27b pull, first extraction test,
  throughput measurement, first Minion loop, 10-question pilot (two batches).
  Sessions ran into the night of Oct 13 to 14. Attended session on Oct 13:
  about 9:00 to 11:30 PM (lab diary). Logged run time of the 10-question
  pilot: 8.4 minutes (sum of the per-question wall times in the two pilot
  result files).

## Week 3 (Oct 14 to 20)

- Oct 17, evening: Ollama server started in tmux; harness smoke tests
  (27B local-only 1 question, cloud-only 1 question); first think-off 20q
  launch (later relabeled think-on after the think-parameter bug was found).
- Oct 18, after midnight: overnight tmux session ran the corrected think-off
  20q and think-on 20q back to back at the 1,200-token budget; cloud-only 20q
  launched and stopped at 12/20 on the free-tier daily quota.
- Oct 18, about 00:43: cloud-only resumed with quota-safe pacing; reached
  13/20 before the daily quota stopped it again.
- Oct 20, afternoon: cloud-only resumed on the fresh daily quota and
  completed 20/20. Short session.
- Machine time for the week, from the run logs: 73.3 minutes (1.2 hours) of
  logged 27B inference on bosgame, 84 questions over 8 runs (including the
  two 500-token runs and the 1-question smoke tests), against 6 hours
  planned. Setup work, model loading, and the time between runs are not in
  the logs, so the time on the machine was higher. Cloud-only calls (6.6
  minutes of API waiting) do not use the GPU. The 4B runs used 10.3 minutes
  on my laptop, which needs no scheduling.

## Week 4 (Oct 21 to 27)

- From run-log timestamps (Weekly Report of October 28): N = 0 JSON 12
  minutes, N = 2 prompt JSON 31 minutes, N = 2 run 22 minutes, N = 2
  constrained 22 minutes, MinionS warmup 26 minutes, MinionS smoke 2 minutes,
  plus shared-pipeline work in progress on October 28. Lab machine 2 hours
  20 minutes, against 8 hours planned.

## Week 5 (Oct 28 to Nov 3)

- 27B shared-parts warmup: 8.9 hours of active worker time; MinionS fix test:
  0.4 hours (Weekly Report of November 4). 9.3 hours, against 4 planned.
- The 27B evaluation shared run started on November 2 at 05:12 (see Week 6).

## Week 6 (Nov 4 to 10)

- 27B evaluation shared run: first logged row November 2 at 05:27, last
  November 6 at 02:23, 200 of 200 questions: 92.9 hours elapsed from the run
  log (about 93 hours from its start at 05:12). It ran across Weeks 5 and 6.
  Its largest worker prompt was 2,270 tokens at a context of 16,384.
- November 4: 27B local-only warmup at a context of 32,768 (prompts were cut;
  not used). Its time is not separated here.
- November 9: closed-book warmup through the cloud API only; no lab GPU time.

## Week 7 (Nov 11 to 17)

- No lab machine GPU runs. The 4B evaluation, 4B alone, cloud alone and the
  scoring ran on my laptop or through the cloud API.

## Week 8 (Nov 18 to 25)

- November 23: 27B scoring from the cached November 6 run and the drift
  check, through the cloud API only; no lab GPU time.
- November 24: 27B alone Option B, the evaluation run 7.2 hours (first row
  00:51, last 08:01, from its log); with its trace and the 20 warmup
  questions about 8 hours in all.
- November 25: Option A probe, two traced questions and two warmups, about 2
  hours.

## Week 9 (Nov 26 to Dec 2)

- November 29 to 30: 27B alone Option A, 200 questions, started at 18:02,
  about 148 seconds per question, about 8.2 hours of call time. Before it,
  the lab machine had restarted on November 29 at about 04:42 (not by me);
  Ollama was restarted with the same settings.

## Totals against the plan (as of November 30)

| week | planned (hours) | used (hours) | main use |
|---|---|---|---|
| 2 | 2 | about 2.5 attended; 0.1 logged | setup and 10-question pilot |
| 3 | 6 | 1.2 logged | 27B local-only baselines |
| 4 | 8 | 2.3 | N = 2 settings and MinionS warmup |
| 5 | 4 | 9.3 | 27B shared warmup and MinionS fix test |
| 6 | 4 | about 93 (Weeks 5 and 6) | 27B evaluation shared run |
| 7 | 12 | 0 | 4B work on the laptop |
| 8 | 6 (reproducibility rerun) | about 10 | 27B alone Option B and Option A setup |
| 9 | 0 | about 8.2 | 27B alone Option A |
| total | 42 core (plus 8 optional, 10 if needed) | about 126 | |

The total is about three times the 42 core hours. Almost all of the
difference is the 27B evaluation shared run: padding N = 2 gives 20 to 24
chunks per question and every step runs on every chunk, so each question
needed about 250 worker jobs (Weekly Report of November 4). The 4B worker
stayed on my laptop, so the "if needed" 10 hours were not used for it. The
reproducibility rerun planned for Week 8 was not run, under the scope agreed
on November 21. Logged times are lower bounds: setup, model loading and time
between runs are not in the run logs.
