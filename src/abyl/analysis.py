"""Breakdowns of finished evaluation rows by session meta (run on Kaggle CPU):
    python analysis.py <out.json> <sessions glob> <rows glob>
Per split and system: accuracy [95% bootstrap CI] on every question and on subsets (photos never seen in training,
needle position, gold yes/no, MuirBench task), "yes" rate, and paired ours - other differences on each subset."""
import collections
import glob
import json
import sys

import numpy as np


def ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    if not len(x):
        return None
    b = np.random.default_rng(seed).choice(x, (n_boot, len(x))).mean(1)
    return [round(float(100 * v), 1) for v in (x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))]


def subsets(t, n_img):
    m, out = t.get("meta", {}), {"all": True}
    if "needle_seen" in m:
        out["needle_never_seen"] = not m["needle_seen"]
        out["no_photo_seen"] = m["n_seen"] == 0
    if t["type"].startswith("vhs_single"):
        pos = t["targets"][0][1] / max(n_img - 1, 1)
        out["needle_first_third"], out["needle_middle_third"], out["needle_last_third"] = pos < 1 / 3, 1 / 3 <= pos < 2 / 3, pos >= 2 / 3
    if t["answer"] in ("yes", "no"):
        out[f"gold_{t['answer']}"] = True
    if "task" in m:
        out["task: " + m["task"]] = True
    return out


def main(out_path, sessions_glob, rows_glob):
    turns = {}
    for p in glob.glob(sessions_glob, recursive=True):
        for l in open(p):
            s = json.loads(l)
            for t in s["turns"]:
                turns[(s["session_id"], t["turn"])] = subsets(t, len(s["images"]))
    rows = collections.defaultdict(dict)  # (split, subset) -> system -> {question: ok}
    yes = collections.defaultdict(list)
    for p in glob.glob(rows_glob, recursive=True):
        for l in open(p):
            r = json.loads(l)
            for name, keep in turns[(r["session"], r["turn"])].items():
                if keep:
                    rows[(r["split"], name)].setdefault(r["system"], {})[(r["session"], r["turn"])] = bool(r["ok"])
            yes[(r["split"], r["system"])].append(str(r.get("pred", "")).strip().lower().startswith("yes"))
    out = {}
    for (split, name), by_sys in sorted(rows.items()):
        d = out.setdefault(split, {}).setdefault(name, {})
        for sysname, qs in sorted(by_sys.items()):
            d[sysname] = {"n": len(qs), "acc": ci(list(qs.values()))}
        if "ours" in by_sys:
            for other in sorted(by_sys):
                if other != "ours":
                    common = sorted(set(by_sys["ours"]) & set(by_sys[other]))
                    d[f"ours - {other}"] = ci([by_sys["ours"][q] - by_sys[other][q] for q in common])
    for (split, sysname), v in sorted(yes.items()):
        out[split].setdefault("yes_rate", {})[sysname] = round(float(100 * np.mean(v)), 1)
    json.dump(out, open(out_path, "w"), indent=1)
    for split, d in out.items():
        print(f"\n=== {split}")
        for name, v in d.items():
            print(f"  {name}: " + "  ".join(f"{k} {x['acc'] if isinstance(x, dict) else x}" for k, x in v.items()))


if __name__ == "__main__":
    main(*sys.argv[1:4])
