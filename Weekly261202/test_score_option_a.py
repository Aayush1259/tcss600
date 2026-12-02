"""Tests for score_option_a.py on made-up data (no benchmark text, no model, no cloud call).

Run from the work folder that holds the script and the pushed modules it imports:
    python test_score_option_a.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data_loader  # noqa: E402
import score_option_a as so  # noqa: E402

PATIENTS = [f"patient_{i:02d}" for i in range(1, 21)]
CUT = {("patient_01", 0), ("patient_02", 0), ("patient_03", 0), ("patient_04", 0)}


def bench():
    b = {}
    for p in PATIENTS:
        qs = [{"No": q + 1, "question": f"{p} question {q}", "correct": f"{p} q{q} option {'ABCDE'[q % 5]}",
               **{f"answer_{L.lower()}": f"{p} q{q} option {L}" for L in "ABCDE"}} for q in range(10)]
        b[p] = {"texts": {"text_0": f"record of {p}"}, "questions": qs}
    return b


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def build(d, tamper=None):
    """Made-up logs: Option A right on q 0 to 6 except the cut ones; cloud alone right on q 0 to 8."""
    b = bench()
    keys = [(p, q) for p in PATIENTS for q in range(10)]
    a, c, ob, sc, sh = [], [], [], [], []
    for p, q in keys:
        rec = data_loader.get_question(b, p, q, pad_n=2)
        gold_letter = "ABCDE"[q % 5]
        wrong = "ABCDE"[(q + 1) % 5]
        if (p, q) in CUT:
            ans, cut = '{"reasoning": "long reasoning that ends when the budget runs out', True
        else:
            ans, cut = json.dumps({"reasoning": "x", "answer": gold_letter if q < 7 else wrong}), False
        g = so.grader.grade_json(ans, rec["gold"], rec["options"])
        a.append({"patient": p, "q_idx": q, "status": "ok", "gold": rec["gold"], "answer": ans,
                  "padding_patients": rec["padding_patients"], "predicted": g["letter"], "match": g["match"],
                  "reply_cut": cut, "completion_tokens": 2048 if cut else 300, "prompt_tokens": 1000 + q,
                  **so.record_hashes(rec)})
        cans = '```json\n{"answer": "%s"}\n```' % (gold_letter if q < 9 else wrong)
        if (p, q) == ("patient_20", 9):
            cans = 'I think {"answer": "%s"} is right' % wrong        # strict reads none, second reads one
        cg = so.grader.grade_json(cans, rec["gold"], rec["options"])
        c.append({"split": "eval", "patient": p, "q_idx": q, "failed": False, "gold": rec["gold"], "answer": cans,
                  "padding_patients": rec["padding_patients"], "predicted": cg["letter"], "match": cg["match"]})
        ob.append({"patient": p, "q_idx": q, "status": "ok", "match": q < 5,
                   "documents_sha256": so.record_hashes(rec)["documents_sha256"]})
        sh.append({"patient": p, "q_idx": q, "status": "ok"})
        for arm in so.SUPERVISED:
            sc.append({"patient": p, "q_idx": q, "status": "ok", "arm": arm, "correct": q < 8,
                       "shared_log": "shared.jsonl"})
    if tamper:
        tamper(a)
    paths = {n: os.path.join(d, n + ".jsonl") for n in ("option_a", "cloud_alone", "option_b", "scores_27b")}
    paths["shared_27b"] = os.path.join(d, "shared.jsonl")
    for n, rows in (("option_a", a), ("cloud_alone", c), ("option_b", ob), ("scores_27b", sc), ("shared_27b", sh)):
        write(paths[n], rows)
    paths["set"] = os.path.join(d, "set.json")
    with open(paths["set"], "w", encoding="utf-8") as f:
        json.dump({"set": [{"patient": p, "q_idx": q} for p, q in keys if q % 2 == 0][:91]}, f)
    return b, paths


def run(d, tamper=None, misreport=False):
    b, paths = build(d, tamper)
    with open(paths["set"], encoding="utf-8") as f:
        n_set = len(json.load(f)["set"])
    so.INPUT_SHA256 = {n: "" for n in so.INPUT_SHA256}            # made-up logs: no backup hashes
    so.data_loader.load_benchmark = lambda: b
    so.data_loader.BENCH_PATH = paths["set"]
    the_set = [(p, q) for p in PATIENTS for q in range(0, 10, 2)][:n_set]
    univ = [(p, q) for p in PATIENTS for q in range(10)]
    so.REPORTED = {
        "cloud_alone": (sum(q < 9 for _, q in the_set), sum(q < 9 for _, q in univ)),
        "option_b": (sum(q < 5 for _, q in the_set), sum(q < 5 for _, q in univ)),
        **{arm: (sum(q < 8 for _, q in the_set), sum(q < 8 for _, q in univ)) for arm in so.SUPERVISED}}
    if misreport:
        so.REPORTED["cloud_alone"] = (so.REPORTED["cloud_alone"][0] + 1, so.REPORTED["cloud_alone"][1])
    out = os.path.join(d, "out")
    code = so.main(["--option-a", paths["option_a"], "--cloud-alone", paths["cloud_alone"],
                    "--option-b", paths["option_b"], "--scores-27b", paths["scores_27b"],
                    "--shared-27b", paths["shared_27b"], "--set", paths["set"], "--out-dir", out])
    return code, out, n_set


def test_second_letter():
    assert so.second_letter('{"reasoning": "r", "answer": "B"}') == "B"
    assert so.second_letter('text "answer" : "c" more') == "C"
    assert so.second_letter('"answer": "D" then "answer": "d"') == "D"
    assert so.second_letter('"answer": "A" then "answer": "B"') is None
    assert so.second_letter('"answer": "AB"') is None
    assert so.second_letter('"Answer": "B"') is None
    assert so.second_letter("") is None and so.second_letter(None) is None


def test_verdict_with_sensitivity():
    assert so.verdict_with_sensitivity("close", "close") == "close"
    assert so.verdict_with_sensitivity("worse", "inconclusive") == "inconclusive"
    assert so.verdict_with_sensitivity("inconclusive", "close") == "inconclusive"


def test_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        code, out, n_set = run(d)
        assert code == 0, code
        with open(os.path.join(out, "option_a_results.json"), encoding="utf-8") as f:
            r = json.load(f)
        assert n_set == 91
        assert r["cut_replies"]["count"] == 4 and r["cut_replies"]["in_the_91"] == 4
        p = r["primary"]["on_200"]
        # Option A right on q 0 to 6 (140) minus the 4 cut; cloud alone right on q 0 to 8 (180)
        assert (p["arm_correct"], p["cloud_alone_correct"]) == (136, 180), p
        assert r["sensitivity_cut_counted_right"]["on_200"]["arm_correct"] == 140
        assert r["letters"] == {"option_a_no_strict_letter": 4, "option_a_no_strict_letter_but_second_letter": 0,
                                "cloud_alone_no_strict_letter": 1, "cloud_alone_no_strict_letter_but_second_letter": 1,
                                "option_a_second_differs_from_strict": 0}
        assert r["against"]["option_b"]["on_200"]["reference_correct"] == 100
        with open(os.path.join(out, "option_a_per_question.csv"), encoding="utf-8") as f:
            lines = f.read().split()
        assert len(lines) == 201 and {v for line in lines[1:] for v in line.split(",")[2:]} <= {"0", "1"}


def test_refuses_a_changed_result():
    def flip(rows):
        rows[10]["match"] = not rows[10]["match"]
    with tempfile.TemporaryDirectory() as d:
        assert run(d, flip)[0] == 5


def test_refuses_another_record():
    def other(rows):
        rows[20]["documents_sha256"] = "0" * 64
    with tempfile.TemporaryDirectory() as d:
        assert run(d, other)[0] == 5


def test_refuses_a_wrong_reported_count():
    with tempfile.TemporaryDirectory() as d:
        code, out, _ = run(d, misreport=True)
        assert code == 5 and not os.path.exists(out)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"all {len(tests)} tests passed")
