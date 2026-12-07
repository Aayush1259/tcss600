"""Question-level oracle (post hoc, descriptive), December 6, 2026.

For each question, the oracle takes the better of plan once and check every step, so no rule that
chooses per question between reviewing and not reviewing can score higher. It is weaker than the
step-level oracle of my proposal, which could choose per step, and it carries no pre-registered verdict.

Input: Weekly261202/results/per_question_results.csv (written by rebuild_tables.py and checked byte
for byte by rebuild_all.py). Intervals: analyze_a.compare, the frozen Section 8 patient cluster
bootstrap (10,000 replicates, seed 20261105), unchanged. Read-only; calls no model or cloud service.

Run from the repository root:
    python Weekly261202/oracle_question_level.py
As a control it first reproduces two reported numbers: 4B plan once on the 91 (minus 37.4, minus 47.7
to minus 26.5) and 27B plan once on the 200 (minus 4.5, minus 8.0 to minus 1.5).
"""
import csv
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Weekly261118"))
import analyze_a  # noqa: E402

PATH = os.path.join(ROOT, "Weekly261202", "results", "per_question_results.csv")


def main():
    print("input sha256:", hashlib.sha256(open(PATH, "rb").read()).hexdigest())
    rows = list(csv.DictReader(open(PATH, encoding="utf-8")))

    def col(name):
        return {(r["patient"], int(r["q_idx"])): r[name] == "1" for r in rows}

    keys91 = [(r["patient"], int(r["q_idx"])) for r in rows if r["in_91"] == "1"]
    keys200 = [(r["patient"], int(r["q_idx"])) for r in rows]
    cloud = col("cloud_alone")

    def show(label, arm, keys):
        c = analyze_a.compare(arm, cloud, keys, verdict=False)
        print(f"{label}: {c['arm_correct']} of {c['n_questions']} (cloud alone {c['cloud_alone_correct']}); "
              f"difference {c['difference_points']:+.1f} points, interval "
              f"{c['interval_points'][0]:+.1f} to {c['interval_points'][1]:+.1f}")

    show("control, 4B plan once, 91", col("plan_once_4b"), keys91)
    show("control, 27B plan once, 200", col("plan_once_27b"), keys200)
    for w in ("4b", "27b"):
        po, ce = col(f"plan_once_{w}"), col(f"check_every_step_{w}")
        oracle = {k: po[k] or ce[k] for k in po}
        show(f"oracle, {w.upper()}, 91", oracle, keys91)
        show(f"oracle, {w.upper()}, 200", oracle, keys200)


if __name__ == "__main__":
    main()
