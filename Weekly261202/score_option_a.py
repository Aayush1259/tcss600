"""Option A (27B alone, whole record in one call): scoring, by my note of December 1, 2026.

Read only: it reads the logs and writes one JSON result and one per-question CSV; it calls no model
and no cloud service. What it computes is fixed by note-2026-12-01-option-a-scoring.md (this folder),
which follows section 4 of the note of November 23 and sections 3, 5 and 6 of the note of November 25:

- the primary reading, cloud alone's strict rule (grader.grade_json); Option A minus cloud alone on the
  91 (verdict) and on the 200 and the 109, by analyze_a.compare unchanged;
- the sensitivity check: the same on the 91 with the cut replies counted right; if the verdict differs,
  Option A is reported as inconclusive;
- the second, descriptive reading (note of November 25, section 5) on Option A and on cloud alone;
- Option A against Option B and against the three supervised 27B arms, no verdict.

It stops before writing anything if a hash, a record, a regrade or a reported count does not match.
Copy into one work folder: this script, Weekly261118/analyze_a.py, Weekly261118/grader.py,
Weekly261118/data_loader.py and Weekly261104/paired_tests.py. The benchmark is read from
~/LongHealth/data/benchmark_v5.json (data_loader's path).

    python score_option_a.py --option-a whole_record_27b_eval_wr27_eval.jsonl \
        --cloud-alone cloud_alone_eval_pad2_json_20261112_184845.jsonl \
        --option-b local_alone_27b_eval_la27_eval.jsonl --scores-27b scores_27b_eval_eval27.jsonl \
        --shared-27b shared_27b_eval_20261102_051205.jsonl --set record_dependent_set.json --out-dir out
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import analyze_a as aa  # noqa: E402
import data_loader  # noqa: E402
import grader  # noqa: E402

CODE_SHA256 = {  # the pushed copies (Weekly261118); paired_tests.py is checked against aa.PAIRED_TESTS_SHA256
    "analyze_a.py": "a957b71437baf7b305bacb81815d9a9857d6d2cad346857728535fdd25035889",
    "grader.py": "b784c5b1f2b8a035f72729fbc4f902bd07fdb79ba6fa0674d5a05f8eaaf6608f",
    "data_loader.py": "394b558e8647ba6eabfde4446f56a38b7b6c381999b0d802049c4cee69a68c59",
}
INPUT_SHA256 = {  # rebuild_manifest.json, and the frozen Option A backup of November 30 (first 8)
    "option_a": "a87d30e3",
    "cloud_alone": "403081f5013896b75a833ea11b2cc75ba91b30a951938e28cde7f866ee2eab40",
    "option_b": "7a31782084b54ed6cc942284963e640fd51d115beaf9e045820916426f51a79a",
    "scores_27b": "e5a8ff80f610258564663c239e4fb34e016de1686e1eaebc72aa0d46b85677ad",
    "shared_27b": "43577a5ecc17a3ba6cdba62253499994941538212e1117f4c9f69c94b6359960",
    "set": "d288c67194ec25e2daa29b8c71a7416190c1e1942154ddbe6923306dc862e7d7",
}
# counts already reported (README and Weekly Reports 7 and 8): correct on the 91 and on the 200
REPORTED = {"cloud_alone": (82, 184), "option_b": (56, 139), "plan_once": (74, 175),
            "check_every_step": (75, 175), "triggered_logprob_mean": (76, 177)}
SUPERVISED = ("plan_once", "check_every_step", "triggered_logprob_mean")
PAD_N, BUDGET = 2, 2048
# the second reading (note of November 25, section 5; exact pattern in the note of December 1, section 4)
SECOND = re.compile(r'"answer"\s*:\s*"([A-Ea-e])"')


def second_letter(text):
    """One letter if every "answer": "X" in the reply gives the same letter; otherwise None."""
    found = {m.upper() for m in SECOND.findall(text or "")}
    return found.pop() if len(found) == 1 else None


def record_hashes(rec):
    """The same two hashes the run logged on every row (run_shared_c2.input_hashes)."""
    docs = json.dumps(rec["documents"], ensure_ascii=False)
    qo = json.dumps({"question": rec["question"], "options": rec["options"]}, sort_keys=True, ensure_ascii=False)
    return {"documents_sha256": hashlib.sha256(docs.encode("utf-8")).hexdigest(),
            "question_sha256": hashlib.sha256(qo.encode("utf-8")).hexdigest()}


def counts(res, keys):
    return sum(1 for k in keys if res[k] is True)


def verdict_with_sensitivity(primary, sensitivity):
    """Note of December 1, section 3: a verdict that changes when the cut replies count right is inconclusive."""
    return primary if primary == sensitivity else "inconclusive"


def regrade(rows, bench, label):
    """{key: (strict, second, strict letter, second letter)}; stops if a stored result is not reproduced."""
    out, problems = {}, []
    for r in rows:
        key = (r["patient"], r["q_idx"])
        rec = data_loader.get_question(bench, r["patient"], r["q_idx"], pad_n=PAD_N)
        if rec["gold"] != r["gold"] or list(rec["padding_patients"]) != list(r["padding_patients"]):
            problems.append(f"{label} {key}: gold or padding differs from the benchmark")
            continue
        g = grader.grade_json(r["answer"], rec["gold"], rec["options"])
        if g["letter"] != r["predicted"] or bool(g["match"]) != bool(r["match"]):
            problems.append(f"{label} {key}: the regrade does not give the stored letter and result")
            continue
        s = second_letter(r["answer"])
        out[key] = (bool(g["match"]), bool(grader.matches(s, rec["gold"], rec["options"])), g["letter"], s)
    return out, problems


def main(argv=None):
    ap = argparse.ArgumentParser(description="Option A scoring by the note of December 1 (read only)")
    for name in ("option-a", "cloud-alone", "option-b", "scores-27b", "shared-27b", "set", "out-dir"):
        ap.add_argument("--" + name, required=True)
    args = ap.parse_args(argv)
    paths = {"option_a": args.option_a, "cloud_alone": args.cloud_alone, "option_b": args.option_b,
             "scores_27b": args.scores_27b, "shared_27b": args.shared_27b, "set": args.set}

    # 1. hashes of the code and the inputs
    bad = [f for f, h in CODE_SHA256.items() if aa.sha256(os.path.join(HERE, f)) != h]
    if aa.sha256(aa.pt.__file__) != aa.PAIRED_TESTS_SHA256:
        bad.append("paired_tests.py")
    bad += [n for n, p in paths.items() if not aa.sha256(p).startswith(INPUT_SHA256[n])]
    if bad:
        print(f"refused: these differ from the pushed code or the backed up logs: {bad}")
        return 5
    with open(args.set, encoding="utf-8") as f:
        the_set = sorted((q["patient"], q["q_idx"]) for q in json.load(f)["set"])

    # 2. Option A: 200 answered rows, one per question, the same 200 as cloud alone
    a_rows = aa.rows_of(args.option_a)
    status = collections.Counter(r.get("status") for r in a_rows)
    keys_a = collections.Counter((r["patient"], r["q_idx"]) for r in a_rows)
    c_rows = [r for r in aa.rows_of(args.cloud_alone) if r.get("split") == "eval"]
    cloud = aa.outcomes([{**r, "status": "failed" if r.get("failed") else "ok"} for r in c_rows], "match")
    universe = sorted(cloud)
    if status != {"ok": 200} or len(keys_a) != 200 or set(keys_a) != set(universe) or len(the_set) != 91 \
            or not set(the_set) <= set(universe):
        print(f"refused: Option A rows {dict(status)}, {len(keys_a)} questions; cloud alone {len(universe)}; "
              f"set {len(the_set)}")
        return 5

    # 3. every record rebuilt from the benchmark equals what the run read; every reply regrades the same
    bench = data_loader.load_benchmark()
    problems = []
    for r in a_rows:
        rec = data_loader.get_question(bench, r["patient"], r["q_idx"], pad_n=PAD_N)
        h = record_hashes(rec)
        if any(r.get(k) != v for k, v in h.items()):
            problems.append(f"Option A {(r['patient'], r['q_idx'])}: record or question hash differs")
    graded_a, p = regrade(a_rows, bench, "Option A")
    problems += p
    graded_c, p = regrade([r for r in c_rows if not r.get("failed")], bench, "cloud alone")
    problems += p
    pad_c = {(r["patient"], r["q_idx"]): list(r["padding_patients"]) for r in c_rows}
    b_rows = aa.rows_of(args.option_b)
    docs_b = {(r["patient"], r["q_idx"]): r.get("documents_sha256") for r in b_rows if r.get("status") in (None, "ok")}
    for r in a_rows:
        k = (r["patient"], r["q_idx"])
        if list(r["padding_patients"]) != pad_c.get(k) or r.get("documents_sha256") != docs_b.get(k):
            problems.append(f"{k}: Option A read another padded record than cloud alone or Option B")
    if problems:
        print(f"refused: {len(problems)} problems, e.g. {problems[:5]}")
        return 5

    # 4. the other arms from their logs, as analyze_a builds them, must give the reported counts
    option_b = aa.outcomes(b_rows, "match")
    score_rows, shared_rows = aa.rows_of(args.scores_27b), aa.rows_of(args.shared_27b)
    logs = {r.get("shared_log") for r in score_rows if r.get("status") != "failed"}
    if logs != {os.path.basename(args.shared_27b)}:
        print(f"refused: the 27B score rows come from {sorted(map(str, logs))}")
        return 5
    shared_final = {k for k, v in aa.outcomes(shared_rows, "status").items() if v == "failed"}
    arms = {}
    for name in SUPERVISED:
        res = aa.outcomes([r for r in score_rows if r.get("arm") == name or r.get("status") == "failed"], "correct")
        for k in shared_final:
            res.setdefault(k, "failed")
        arms[name] = res
    found = {"cloud_alone": cloud, "option_b": option_b, **arms}
    off = {n: ((counts(res, the_set), counts(res, universe)), REPORTED[n]) for n, res in found.items()
           if any(k not in res for k in universe) or (counts(res, the_set), counts(res, universe)) != REPORTED[n]}
    if off:
        print(f"refused: rebuilt counts differ from the reported ones (found, reported): {off}")
        return 5

    # 5. the results (from here on nothing can refuse)
    strict_a = aa.outcomes(a_rows, "match")
    cut = sorted((r["patient"], r["q_idx"]) for r in a_rows
                 if r.get("reply_cut") and r.get("completion_tokens") == BUDGET)
    second_a = {k: v[1] for k, v in graded_a.items()}
    second_c = {k: v[1] for k, v in graded_c.items()}
    rest = [k for k in universe if k not in set(the_set)]
    sets = (("on_91", the_set), ("on_200", universe))
    out = {"rule": "note of December 1, 2026; analyze_a.compare unchanged (patient cluster interval, 10,000 "
                   "replicates, seed 20261105, margin minus 10 points)",
           "inputs": {n: {"file": os.path.basename(p), "sha256": aa.sha256(p)} for n, p in paths.items()},
           "benchmark_sha256": aa.sha256(data_loader.BENCH_PATH),
           "cut_replies": {"count": len(cut), "of": len(a_rows), "questions": [f"{p} q{q}" for p, q in cut],
                           "in_the_91": sum(1 for k in cut if k in set(the_set))},
           "largest_prompt_tokens": max(r["prompt_tokens"] for r in a_rows),
           "primary": {"on_91": aa.compare(strict_a, cloud, the_set, True),
                       "on_200": aa.compare(strict_a, cloud, universe, True),
                       "on_109": aa.compare(strict_a, cloud, rest, True)}}
    counted_right = {k: (True if k in cut else v) for k, v in strict_a.items()}
    sens = {"on_91": aa.compare(counted_right, cloud, the_set, True),
            "on_200": aa.compare(counted_right, cloud, universe, True)}
    out["sensitivity_cut_counted_right"] = sens
    out["verdict_on_91"] = verdict_with_sensitivity(out["primary"]["on_91"]["verdict"], sens["on_91"]["verdict"])
    out["second_reading"] = {label: aa.compare(second_a, second_c, keys, False) for label, keys in sets}
    out["letters"] = {
        "option_a_no_strict_letter": sum(1 for v in graded_a.values() if not v[2]),
        "option_a_no_strict_letter_but_second_letter": sum(1 for v in graded_a.values() if not v[2] and v[3]),
        "cloud_alone_no_strict_letter": sum(1 for v in graded_c.values() if not v[2]),
        "cloud_alone_no_strict_letter_but_second_letter": sum(1 for v in graded_c.values() if not v[2] and v[3]),
        "option_a_second_differs_from_strict": sum(1 for v in graded_a.values() if v[2] and v[3] != v[2])}
    out["against"] = {name: {label: aa.against(strict_a, res, keys) for label, keys in sets}
                      for name, res in (("option_b", option_b), *arms.items())}

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "option_a_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(args.out_dir, "option_a_per_question.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient", "q_idx", "in_91", "cut_reply", "option_a_strict", "option_a_second",
                    "cloud_alone_strict", "cloud_alone_second"])
        for k in universe:
            w.writerow([k[0], k[1], int(k in set(the_set)), int(k in cut), int(strict_a[k] is True),
                        int(second_a[k]), int(cloud[k] is True), int(second_c[k])])

    print(f"checks: code and input hashes, 200 records rebuilt, {len(graded_a)} + {len(graded_c)} replies "
          f"regraded, reported counts of 5 arms: all match")
    print(f"cut replies {len(cut)} of {len(a_rows)} ({out['cut_replies']['in_the_91']} in the 91), counted wrong")
    for label in ("on_91", "on_200"):
        c, s = out["primary"][label], sens[label]
        print(f"primary, {label[3:]}: Option A {c['arm_correct']}, cloud alone {c['cloud_alone_correct']}; "
              f"difference {c['difference_points']} points, patient interval {c['interval_points']}, "
              f"{c['verdict']}; only Option A right {c['only_arm_right']}, only cloud alone right "
              f"{c['only_cloud_alone_right']}; cut counted right: {s['arm_correct']}, {s['interval_points']}, "
              f"{s['verdict']}")
    print(f"verdict on the 91 after the sensitivity check: {out['verdict_on_91'].upper()}")
    for label in ("on_91", "on_200"):
        c = out["second_reading"][label]
        print(f"second reading, {label[3:]} (descriptive): Option A {c['arm_correct']}, cloud alone "
              f"{c['cloud_alone_correct']}, difference {c['difference_points']} points, interval {c['interval_points']}")
    print("letters: " + ", ".join(f"{k} {v}" for k, v in out["letters"].items()))
    for name, v in out["against"].items():
        c = v["on_91"]
        print(f"against {name}, on the 91 (no verdict): {c['arm_correct']} against {c['reference_correct']}, "
              f"difference {c['difference_points']}, interval {c['interval_points']}, only Option A right "
              f"{c['rescued']}, only {name} right {c['broken']}")
    print(f"written: {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
