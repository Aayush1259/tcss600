"""Rebuild every reported result table of the independent study with one command (December 2026).

Read-only: it reads logs and result files, calls no model and no cloud service, and writes only into --out.
It runs the two rebuild scripts of this folder in turn and checks that their outputs equal the pushed ones:

1. rebuild_tables.py: the 4B tables, the 27B supervised tables and 27B alone (Option B), from the logs
   named in rebuild_manifest.json (it checks their SHA-256 and the reported counts itself).
2. score_option_a.py: Option A (27B, whole record in one call), under the note of December 1. Its helper
   modules are copied into a work folder first, as its opening comment asks: Weekly261118/analyze_a.py,
   grader.py and data_loader.py, and Weekly261104/paired_tests.py. The other inputs are the manifest's
   files; the Option A log is given with --option-a-log. The benchmark is read from
   ~/LongHealth/data/benchmark_v5.json (data_loader's path).
3. Every file in --out must equal, byte for byte, the file of the same name in results/ of this folder:
   tables.md, per_question_results.csv, input_hashes.txt, option_a_results.json, option_a_per_question.csv.

    python rebuild_all.py --logs-root <folder with the logs> --code-root <repository root> \
        --option-a-log <path to whole_record_27b_eval_wr27_eval.jsonl> --out <new folder>

Exit code 0 means both scripts passed every check and every output equals the pushed result.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OPTION_A_INPUTS = {"cloud-alone": "cloud_alone", "option-b": "local_alone_27b",
                   "scores-27b": "scores_27b", "shared-27b": "shared_27b", "set": "set"}
OPTION_A_HELPERS = [("Weekly261118", "analyze_a.py"), ("Weekly261118", "grader.py"),
                    ("Weekly261118", "data_loader.py"), ("Weekly261104", "paired_tests.py")]
EXPECTED = {"tables": ["tables.md", "per_question_results.csv", "input_hashes.txt"],
            "option_a": ["option_a_results.json", "option_a_per_question.csv"]}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(step, cmd, cwd):
    print(f"\n== {step}: {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=cwd).returncode
    print(f"== {step}: exit code {rc}", flush=True)
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rebuild every reported table with one command (read-only)")
    ap.add_argument("--logs-root", required=True, help="folder that holds the logs named in the manifest")
    ap.add_argument("--code-root", required=True, help="repository root")
    ap.add_argument("--option-a-log", required=True, help="whole_record_27b_eval_wr27_eval.jsonl")
    ap.add_argument("--out", required=True, help="a new folder for the fresh files")
    args = ap.parse_args(argv)

    if os.path.exists(args.out):
        print(f"refused: {args.out} exists; give a new folder")
        return 2
    logs_root, code_root = os.path.abspath(args.logs_root), os.path.abspath(args.code_root)
    out = os.path.abspath(args.out)
    manifest_path = os.path.join(HERE, "rebuild_manifest.json")
    with open(manifest_path, encoding="utf-8-sig") as f:
        files = json.load(f)["files"]

    # 1. The 4B, 27B supervised and Option B tables.
    tables_out = os.path.join(out, "tables")
    os.makedirs(out)
    rc = run("rebuild_tables", [sys.executable, os.path.join(HERE, "rebuild_tables.py"),
                                "--manifest", manifest_path, "--logs-root", logs_root,
                                "--code-root", code_root, "--out", tables_out], HERE)
    if rc != 0:
        print("FAILED: rebuild_tables.py did not pass its checks")
        return 1

    # 2. Option A, in a work folder that holds the script and its helper modules.
    work = os.path.join(out, "option_a_work")
    os.makedirs(work)
    shutil.copy2(os.path.join(HERE, "score_option_a.py"), work)
    for folder, name in OPTION_A_HELPERS:
        shutil.copy2(os.path.join(code_root, folder, name), work)
    option_a_out = os.path.join(out, "option_a")
    cmd = [sys.executable, "score_option_a.py", "--option-a", os.path.abspath(args.option_a_log)]
    for flag, key in OPTION_A_INPUTS.items():
        cmd += ["--" + flag, os.path.join(logs_root, files[key]["path"])]
    cmd += ["--out-dir", option_a_out]
    rc = run("score_option_a", cmd, work)
    if rc != 0:
        print("FAILED: score_option_a.py did not pass its checks")
        return 1

    # 3. Every fresh output must equal the pushed one.
    results = os.path.join(HERE, "results")
    fresh_dirs = {"tables": tables_out, "option_a": option_a_out}
    differ = []
    print("\n== comparison with the pushed results/")
    for part, names in EXPECTED.items():
        for name in names:
            fresh, pushed = os.path.join(fresh_dirs[part], name), os.path.join(results, name)
            same = os.path.exists(fresh) and os.path.exists(pushed) and sha256(fresh) == sha256(pushed)
            print(f"  {name}: {'identical' if same else 'DIFFERS or missing'}")
            if not same:
                differ.append(name)
    if differ:
        print(f"FAILED: these outputs differ from results/: {differ}")
        return 1
    print("\nPASSED: both scripts passed every check, and every output equals the pushed result.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
