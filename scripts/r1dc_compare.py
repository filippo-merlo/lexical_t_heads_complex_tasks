"""D on R1 with context attention (``scripts/r1dc_sets.py``) against the other rules at 20 and 40 heads, per task and
shared. No GPU.

Reads ``results/rebuild/r1dc/r1dc_summary.csv`` and ``r1dc_per_task.csv`` (``scripts/rebuild_report.py --dir r1dc
--stage r1dc``) and the stored results of the other rules, all scored alike (check 1, alpha in {1, 2} cross-fitted,
mean over 14 tasks x 2 folds): ``additions/{s1,s2,lrp}_summary.csv`` (Causal; D, Combined per task, Causal - gen.;
T, LRP-T), ``additions/lrp_compare.csv`` (shared Combined at each size's own pick), ``lrp_shared_compare.csv``
(combination letters, LRP-Combined) and ``jdec/compare.csv`` (LRP-T with raw scores averaged, J-T, J-answer;
shared only). Repeated replies: per patched condition (fold, task, set, alpha, template mean) of an r1dc rule set,
the share of its most frequent reply (``answers/*.jsonl.gz``); the largest per set is reported.

Writes ``results/rebuild/r1dc/compare.csv`` (scope, n, rule, combination, task / control / random accuracy) and
``compare_per_task.csv`` (per task, mean over folds) and prints both.

    .venv/bin/python scripts/r1dc_compare.py
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lth import RESULTS, simple  # noqa: E402

R = RESULTS / "rebuild"
A = R / "additions"
D = R / "r1dc"
SIZES = (20, 40)
OURS = {"r1DC": "D(R1) + C", "DC": "D + C", "r1D": "D(R1)"}


def rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open()))


def per_task(path: Path, name: str) -> dict[str, float]:
    got = defaultdict(list)
    for r in rows(path):
        if r["set"] == name and r["source"] == "task":
            got[r["task"]].append(float(r["accuracy"]))
    assert all(len(got[t]) == 2 for t in simple.TASKS), (path, name)
    return {t: sum(v) / 2 for t, v in got.items()}


def modal_shares() -> dict[str, float]:
    cond = defaultdict(Counter)
    for path in sorted(D.glob("fold*/answers/*.jsonl.gz")):
        fold = path.parts[-3]
        with gzip.open(path, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if r["source"] != "task" or r["heads"].startswith("random_"):
                    continue
                cond[(fold, r["task"], r["heads"], r["alpha"], r["mean_wording"])][r["predicted"].strip().lower()] += 1
    out = defaultdict(float)
    for (_, _, name, _, _), c in cond.items():
        out[name] = max(out[name], c.most_common(1)[0][1] / sum(c.values()))
    return dict(out)


def main() -> None:
    summ = {r["set"]: r for f in ("s1", "s2", "lrp") for r in rows(A / f"{f}_summary.csv")}
    summ.update({r["set"]: r for r in rows(D / "r1dc_summary.csv")})
    lrpc = {(r["scope"], int(r["n"]), r["rule"]): r for r in rows(A / "lrp_compare.csv")}
    lsc = {int(r["n"]): r for r in rows(R / "lrp_shared_compare.csv")}
    jd = {int(r["n"]): r for r in rows(R / "jdec" / "compare.csv")}
    modal = modal_shares()
    out = []

    def add(scope, n, rule, combo, task, control, random, note=""):
        out.append(dict(scope=scope, n=n, rule=rule, combination=combo, task=task, control=control, random=random,
                        max_modal_share=note))

    for scope, pre in (("per task", ""), ("shared", "shared_")):
        for n in SIZES:
            for key, label in OURS.items():
                s = summ[f"{pre}{key}{n}"]
                assert s["tasks_folds"] == "28", (scope, n, key)
                add(scope, n, label, "", s["task"], s["control"], s["random"] if key == "r1DC" else "",
                    round(modal.get(f"{pre}{key}{n}", float("nan")), 3))
            for name, label in (("D", "D"), ("T", "T"), ("lrpT", "LRP-T"), ("causal", "Causal"),
                                ("causalnogen", "Causal - gen.")):
                s = summ[f"{pre}{name}{n}"]
                add(scope, n, label, "", s["task"], s["control"], s["random"])
            c = lrpc[(scope, n, "Combined")]
            add(scope, n, "Combined", "DBTSPL" if scope == "per task" else lsc[n]["ours_combo"], c["task"], c["control"],
                c["random"])
            if scope == "shared":
                o = lsc[n]
                add(scope, n, "LRP-Combined", o["lrp_combo"], o["lrp"], o["lrp_control"], o["lrp_random"])
                j = jd[n]
                for v, label in (("lrpTraw", "LRP-T (raw mean)"), ("jT", "J-T"), ("jA", "J-answer")):
                    add(scope, n, label, "", j[v], j[f"{v}_control"], j[f"{v}_random"])
    with (D / "compare.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    refs = {"per task": {"D": (A / "s2_per_task.csv", "D"), "Combined": (A / "s2_per_task.csv", "selected"),
                         "LRP-T": (A / "lrp_per_task.csv", "lrpT")},
            "shared": {"D": (A / "s2_per_task.csv", "shared_D"), "LRP-T": (A / "lrp_per_task.csv", "shared_lrpT")}}
    out_task = []
    for scope, pre in (("per task", ""), ("shared", "shared_")):
        for n in SIZES:
            sc = {label: per_task(D / "r1dc_per_task.csv", f"{pre}{key}{n}") for key, label in OURS.items()}
            for label, (path, name) in refs[scope].items():
                sc[label] = per_task(path, f"{name}{n}")
            if scope == "shared":
                sc["Combined"] = per_task(R / "shared_n20" / "sel_per_task.csv" if n == 20 else A / "s2_per_task.csv",
                                          f"shared_selected{n}")
            for t in simple.TASKS:
                out_task.append({"scope": scope, "n": n, "task": t, **{k: round(v[t], 3) for k, v in sc.items()}})
    with (D / "compare_per_task.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_task[0]))
        w.writeheader()
        w.writerows(out_task)

    for scope in ("per task", "shared"):
        for n in SIZES:
            print(f"\n{scope}, N = {n}   (accuracy over 14 tasks x 2 folds; control mean; random sets)")
            for r in out:
                if r["scope"] == scope and r["n"] == n:
                    name = r["rule"] + (f" {r['combination']}" if r["combination"] else "")
                    extra = f"   largest share of one reply {r['max_modal_share']}" if r["max_modal_share"] != "" else ""
                    print(f"  {name:26s} {float(r['task']):.3f}   ctrl {float(r['control']):.3f}"
                          + (f"   random {float(r['random']):.3f}" if r["random"] not in ("", None) else "") + extra)
    for scope in ("per task", "shared"):
        print(f"\nper task, {scope} sets (mean over folds):")
        cols = [k for k in out_task[0] if k not in ("scope", "n", "task")]
        print(f"{'task':17s} " + " ".join(f"{c[:9]:>9s}@{n}" for n in SIZES for c in cols))
        for t in simple.TASKS:
            d = {r["n"]: r for r in out_task if r["task"] == t and r["scope"] == scope}
            print(f"{t:17s} " + " ".join(f"{d[n][c]:12.2f}" for n in SIZES for c in cols))


if __name__ == "__main__":
    main()
