"""Score ask-then-look policies offline from 03b sweep rows: accuracy vs heavy encoder runs and photo tokens.

Policy (tau, b): ask if p_look >= tau, then get the model's chosen files with photos at size b; else answer blind.
Usage: python scripts/score_sweep.py kaggle_runs/03b_gpu/summary/sweep_rows.jsonl
"""
import json
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1])]
bad = [r for r in rows if "error" in r]
rows = [r for r in rows if "error" not in r]
print(f"{len(rows)} questions scored, {len(bad)} errors" + (f": {bad[0]['error'][:200]}" if bad else ""))
TYPES = sorted({r["type"] for r in rows})


def policy(r, tau, b):
    """(correct, heavy runs, photo tokens) for one question."""
    if r["p_look"] < tau or not r["files"] or not r["ans"]:
        return r["blind"]["ok"], 0, 0
    a = r["ans"].get(str(b)) or r["ans"]["64"]
    n_img = sum(k == "img" for k, _ in r["files"])
    return a["ok"], len(r["files"]), n_img * b


def table(name, outcomes):
    acc = sum(o[0] for o in outcomes) / len(outcomes)
    runs = sum(o[1] for o in outcomes) / len(outcomes)
    tok = sum(o[2] for o in outcomes) / len(outcomes)
    return f"{name:28s} acc {100 * acc:5.1f}  heavy runs {runs:5.2f}  photo tokens {tok:6.1f}"


def by_type(get):
    d = defaultdict(list)
    for r in rows:
        d[r["type"]].append(get(r))
    return "  ".join(f"{t[:9]}={100 * sum(d[t]) / len(d[t]):.0f}" for t in TYPES)


all_runs = [r["n_img"] + r["n_aud"] for r in rows]
print("\n--- reference points")
print(table("blind (trained)", [(r["blind"]["ok"], 0, 0) for r in rows]))
print(table("needed files @256 (trained)", [(r.get("gold256", r["blind"])["ok"], len(r["targets"]),
                                             256 * sum(k == "img" for k, _ in r["targets"])) for r in rows]))
for side, k in (("448", 256), ("224", 64)):
    oom = sum(r[f"all{side}"].get("oom", False) for r in rows)
    print(table(f"encode-all {side}px (untrained)", [(r[f"all{side}"]["ok"], n, k * r["n_img"]) for r, n in zip(rows, all_runs)])
          + (f"  ({oom} OOM counted wrong)" if oom else ""))
print("   by type  encode-all 448:", by_type(lambda r: r["all448"]["ok"]))

print("\n--- ask if p_look >= tau, photos at size b")
for b in (16, 64, 256):
    for tau in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        print(table(f"b={b:3d} tau={tau:.2f}", [policy(r, tau, b) for r in rows]))
    print()
best = max(((tau, b) for b in (16, 64, 256) for tau in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)),
           key=lambda p: sum(policy(r, *p)[0] for r in rows))
print("best policy", best, "by type:", by_type(lambda r: policy(r, *best)[0]))
file_ok = [set(map(tuple, r["targets"])) <= set(map(tuple, r["files"])) for r in rows if r["targets"]]
print(f"forced request picks the needed files: {100 * sum(file_ok) / len(file_ok):.1f}%")
