"""Rebuild every reported result table of the independent study from the logs (December 2026).

Read-only: it reads logs and result files, calls no model, and writes only into --out.

    python rebuild_tables.py --manifest rebuild_manifest.json --logs-root <folder with the logs> \
        --code-root <repository root> --out <new folder>

Three steps:
1. Input hashes. The SHA-256 of every file named in the manifest is written to input_hashes.txt. A file
   whose hash differs from the manifest stops the rebuild, so a table is never rebuilt from other logs.
2. Rerun. The pushed analysis scripts are copied into --out/work (analyze_a.py with paired_tests.py,
   whose hash analyze_a.py checks itself, and compare_local_alone.py) and run again for the 4B worker,
   the 27B worker and 27B alone against 4B alone. Each fresh result file must equal, number for number,
   the result file the reports used (Reports 7 and 8).
3. Tables. The report tables are written to tables.md from the fresh result files, and
   per_question_results.csv gets one row per evaluation question: 1 (right), 0 (wrong) or F (failed,
   counted wrong) for each arm, using the same outcome rule as analyze_a.py. Its column totals must
   equal the counts in the result files. The file holds no question text, options, letters or gold
   answers, so it holds no benchmark text.

The logs themselves stay out of the repository because they contain benchmark text; their names and
hashes are in the manifest. Exit code 0 means every check passed.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys

ARMS = ("plan_once", "check_every_step", "triggered_logprob_mean", "local_alone")
ARM_LABEL = {"plan_once": "plan once", "check_every_step": "check every step",
             "triggered_logprob_mean": "triggered log-prob", "local_alone": "local alone, per-chunk vote"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve(entry, roots):
    return os.path.join(roots[entry["root"]], *entry["path"].split("/"))


def diff(a, b, path="", out=None):
    """Every leaf where two JSON values differ, as a list of 'path: a != b'."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'reported' if k in b else 'fresh'}")
            else:
                diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def run(cmd, console):
    p = subprocess.run(cmd, capture_output=True, text=True)
    with open(console, "w", encoding="utf-8") as f:
        f.write(p.stdout + p.stderr)
    return p.returncode


def fmt_interval(c):
    lo, hi = c["interval_points"]
    return f"{c['difference_points']:+.1f} ({lo:.1f} to {hi:.1f})"


def tables(res4, res27, alone, set_size):
    """The report tables, as markdown, from the fresh result files."""
    L = []
    L.append("## Key results (counts of correct answers)\n")
    L.append("| arm | 4B, of 91 | 27B, of 91 | 4B, of 200 | 27B, of 200 |")
    L.append("|---|---|---|---|---|")
    ca = res4["comparisons"]["plan_once"]
    L.append(f"| cloud alone | {ca['on_91']['cloud_alone_correct']} | {res27['comparisons']['plan_once']['on_91']['cloud_alone_correct']} "
             f"| {ca['on_200']['cloud_alone_correct']} | {res27['comparisons']['plan_once']['on_200']['cloud_alone_correct']} |")
    for arm in ARMS:
        a, b = res4["comparisons"][arm], res27["comparisons"][arm]

        def cell(c):
            v = c.get("verdict")
            return f"{c['arm_correct']}" + (f" ({v})" if v else "")
        L.append(f"| {ARM_LABEL[arm]} | {cell(a['on_91'])} | {cell(b['on_91'])} | {a['on_200']['arm_correct']} | {b['on_200']['arm_correct']} |")
    L.append("| 27B alone, whole record in one call (Option A) | | not scored yet | | not scored yet |\n")
    L.append(f"The record-dependent set holds {set_size} of the 200 evaluation questions.\n")

    L.append("## Each arm against cloud alone (points, 95 percent patient cluster interval)\n")
    L.append("| worker | arm | on the 91 | verdict | only arm right | only cloud alone right | on the 200 | verdict |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, res in (("4B", res4), ("27B", res27)):
        for arm in ARMS:
            c = res["comparisons"][arm]
            L.append(f"| {name} | {ARM_LABEL[arm]} | {fmt_interval(c['on_91'])} | {c['on_91'].get('verdict') or 'no verdict'} "
                     f"| {c['on_91']['only_arm_right']} | {c['on_91']['only_cloud_alone_right']} "
                     f"| {fmt_interval(c['on_200'])} | {c['on_200'].get('verdict') or 'no verdict'} |")
    L.append("")

    L.append("## Check every step against plan once (the switch) and rescued against broken\n")
    L.append("| worker | set | difference (interval) | rescued | broken |")
    L.append("|---|---|---|---|---|")
    for name, res in (("4B", res4), ("27B", res27)):
        for s in ("on_91", "on_200"):
            c = res["check_against_plan"][s]
            rb = res["rescued_broken"]["check_every_step_against_plan_once"][s]
            L.append(f"| {name} | {s.replace('on_', '')} | {fmt_interval(c)} | {rb['rescued']} | {rb['broken']} |")
    L.append("")

    L.append("## Supervision over the same worker alone (plan once minus local alone)\n")
    L.append("| worker | on the 91 | on the 200 |")
    L.append("|---|---|---|")
    for name, res in (("4B", res4), ("27B", res27)):
        c = res["against_4b_alone"]["plan_once"]
        L.append(f"| {name} | {fmt_interval(c['on_91'])} | {fmt_interval(c['on_200'])} |")
    L.append("")

    L.append("## Cost and work (cloud dollars at list price; seconds of local worker time per question)\n")
    L.append("| worker | arm | set | arm dollars | cloud alone dollars | ratio | seconds per question | right with no worker finding |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, res in (("4B", res4), ("27B", res27)):
        for arm in ("plan_once", "check_every_step", "triggered_logprob_mean"):
            for s in ("on_91", "on_200"):
                c = res["cost_and_work"][arm][s]
                secs = c.get("laptop_seconds_per_question")
                L.append(f"| {name} | {ARM_LABEL[arm]} | {s.replace('on_', '')} | {c['arm_cloud_usd']:.4f} | {c['cloud_alone_usd']:.4f} "
                         f"| {c['ratio']:.3f} | {secs if secs is not None else ''} | {c['correct_with_no_worker_finding']} |")
    L.append("")

    L.append("## 27B alone against 4B alone (both per-chunk votes; descriptive)\n")
    L.append("| set | 27B alone | 4B alone | difference (interval) | only 27B right | only 4B right |")
    L.append("|---|---|---|---|---|---|")
    for s in ("on_91", "on_200"):
        c = alone[s]
        lo, hi = c["interval_points"]
        L.append(f"| {s.replace('on_', '')} | {c['first_correct']} | {c['second_correct']} | {c['difference_points']:+.1f} ({lo:.1f} to {hi:.1f}) "
                 f"| {c['only_first_right']} | {c['only_second_right']} |")
    L.append("")
    return "\n".join(L)


def per_question(aa, files, the_set):
    """{(patient, q_idx): {column: '1' | '0' | 'F'}} with analyze_a.py's own outcome rule."""
    rows_of, outcomes = aa.rows_of, aa.outcomes
    cloud = outcomes([{**r, "status": "failed" if r.get("failed") else "ok"}
                      for r in rows_of(files["cloud_alone"]) if r.get("split") == "eval"], "match")
    cols = {"cloud_alone": cloud}
    for w in ("4b", "27b"):
        score_rows = rows_of(files[f"scores_{w}"])
        shared_final = {k for k, v in outcomes(rows_of(files[f"shared_{w}"]), "status").items() if v == "failed"}
        for arm in ARMS[:3]:
            res = outcomes([r for r in score_rows if r.get("arm") == arm or r.get("status") == "failed"], "correct")
            for k in shared_final:
                res.setdefault(k, "failed")
            cols[f"{arm}_{w}"] = res
        cols[f"local_alone_{w}"] = outcomes(rows_of(files[f"local_alone_{w}"]), "match")
    code = {True: "1", False: "0", "failed": "F"}
    table = {}
    for key in sorted(cloud):
        table[key] = {"in_91": "1" if key in the_set else "0",
                      **{c: code[v[key]] for c, v in cols.items()}}
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rebuild every reported table from the logs (read-only)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--logs-root", required=True, help="folder that holds the logs named in the manifest")
    ap.add_argument("--code-root", required=True, help="repository root, for the pushed analysis scripts")
    ap.add_argument("--out", required=True, help="a new folder for the fresh files")
    args = ap.parse_args(argv)
    with open(args.manifest, encoding="utf-8-sig") as f:
        man = json.load(f)
    roots = {"logs": args.logs_root, "code": args.code_root}
    os.makedirs(args.out, exist_ok=False)
    fails = []

    # 1. input hashes
    paths, lines = {}, []
    for name, entry in man["files"].items():
        p = resolve(entry, roots)
        if not os.path.isfile(p):
            fails.append(f"missing {name}: {p}")
            continue
        h = sha256(p)
        paths[name] = p
        lines.append(f"{h}  {entry['root']}/{entry['path']}")
        if h != entry["sha256"]:
            fails.append(f"hash differs for {name}: {h[:8]}, manifest {entry['sha256'][:8]}")
    with open(os.path.join(args.out, "input_hashes.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"1. input hashes: {len(lines)} files hashed, {len(fails)} problems")
    if fails:
        print("\n".join("   " + x for x in fails) + "\nSTOPPED: inputs do not match the manifest")
        return 1

    # 2. rerun the pushed analysis scripts in a work folder
    work = os.path.join(args.out, "work")
    os.makedirs(work)
    for name in ("analyze_a", "paired_tests", "compare_local_alone"):
        shutil.copy2(paths[name], os.path.join(work, f"{name}.py"))
    aa_py, cla_py = os.path.join(work, "analyze_a.py"), os.path.join(work, "compare_local_alone.py")
    fresh = {}
    for w in ("4b", "27b"):
        out = os.path.join(args.out, f"question_a_{w}_results.json")
        cmd = [sys.executable, aa_py, "--cloud-alone", paths["cloud_alone"], "--scores", paths[f"scores_{w}"],
               "--shared", paths[f"shared_{w}"], "--local-alone", paths[f"local_alone_{w}"], "--set", paths["set"],
               "--out", out, "--calls", *[paths[c] for c in man["calls"][w]]]
        rc = run(cmd, os.path.join(args.out, f"question_a_{w}_console.txt"))
        if rc != 0:
            fails.append(f"analyze_a.py for {w} exited {rc}")
            continue
        fresh[w] = out
    out = os.path.join(args.out, "local_alone_27b_vs_4b.json")
    rc = run([sys.executable, cla_py, "--first", paths["local_alone_27b"], "--second", paths["local_alone_4b"],
              "--set", paths["set"], "--out", out], os.path.join(args.out, "local_alone_27b_vs_4b_console.txt"))
    if rc != 0:
        fails.append(f"compare_local_alone.py exited {rc}")
    else:
        fresh["alone"] = out
    loaded = {}
    for key, rep in (("4b", "reported_4b"), ("27b", "reported_27b"), ("alone", "reported_alone")):
        if key not in fresh:
            continue
        with open(fresh[key], encoding="utf-8") as f:
            loaded[key] = json.load(f)
        with open(paths[rep], encoding="utf-8") as f:
            d = diff(loaded[key], json.load(f))
        print(f"2. rerun {key}: {'equal to the reported result file' if not d else f'{len(d)} differences'}")
        fails += [f"{key}{x}" for x in d[:20]]
    if fails:
        print("\n".join("   " + x for x in fails) + "\nSTOPPED: the rerun does not match the reported results")
        return 1

    # 3. tables and the per-question file
    with open(paths["set"], encoding="utf-8") as f:
        the_set = {(q["patient"], q["q_idx"]) for q in json.load(f)["set"]}
    md = tables(loaded["4b"], loaded["27b"], loaded["alone"], len(the_set))
    with open(os.path.join(args.out, "tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("# Rebuilt tables (from rebuild_tables.py)\n\n" + md)
    spec = importlib.util.spec_from_file_location("analyze_a", aa_py)
    aa = importlib.util.module_from_spec(spec)
    sys.path.insert(0, work)
    spec.loader.exec_module(aa)
    pq = per_question(aa, paths, the_set)
    cols = ["in_91"] + [c for c in next(iter(pq.values())) if c != "in_91"]
    with open(os.path.join(args.out, "per_question_results.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["patient", "q_idx"] + cols)
        for (p, q), r in pq.items():
            w.writerow([p, q] + [r[c] for c in cols])
    # the per-question file must give the same counts as the result files
    for w, res in (("4b", loaded["4b"]), ("27b", loaded["27b"])):
        for arm in ARMS:
            for s, keys in (("on_91", the_set), ("on_200", set(pq))):
                n = sum(1 for k in keys if pq[k][f"{arm}_{w}"] == "1")
                if n != res["comparisons"][arm][s]["arm_correct"]:
                    fails.append(f"per-question {arm}_{w} {s}: {n}, result file {res['comparisons'][arm][s]['arm_correct']}")
        for s, keys in (("on_91", the_set), ("on_200", set(pq))):
            n = sum(1 for k in keys if pq[k]["cloud_alone"] == "1")
            if n != res["comparisons"]["plan_once"][s]["cloud_alone_correct"]:
                fails.append(f"per-question cloud_alone {s}: {n}")
    print(f"3. tables.md and per_question_results.csv written ({len(pq)} questions); "
          f"{'column totals equal the result files' if not fails else 'column totals differ'}")
    print(md)
    if fails:
        print("\n".join("   " + x for x in fails) + "\nFAILED")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
