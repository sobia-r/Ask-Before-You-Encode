"""Score phase-4 rows (eval_systems.py): accuracy with 95% bootstrap CI, cost, by type and by number of attached
files, file-choice accuracy, swap flip rate, and paired tests against `ours` (McNemar, Holm-corrected).

Usage: python scripts/score_eval.py OUT.json rows1.jsonl [rows2.jsonl ...]
Rows from several shards / jobs are pooled; a (system, split, session, turn) appearing twice keeps the last one.
Systems can be renamed on load with SYSTEM=NEWNAME:path syntax, e.g. push=push_trained:kaggle_runs/x/rows.jsonl.
"""
import json
import math
import random
import sys
from collections import defaultdict

KV_BYTES_PER_TOKEN = 36 * 2 * 2 * 128 * 2  # Qwen2.5-Omni-3B thinker: 36 layers, K and V, 2 KV heads, head dim 128, fp16


def load(args):
    rows = {}
    for a in args:
        rename = {}
        if ":" in a and "=" in a.split(":")[0]:
            spec, a = a.split(":", 1)
            old, new = spec.split("=")
            rename[old] = new
        for line in open(a):
            r = json.loads(line)
            r["system"] = rename.get(r["system"], r["system"])
            rows[(r["system"], r["split"], r["session"], r["turn"])] = r
    return list(rows.values())


def ci(xs, n_boot=2000, seed=0):
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(rng.choice(xs) for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def mcnemar(a, b):
    """Exact two-sided McNemar on paired booleans. Returns (a-only, b-only, p)."""
    x = sum(1 for i, j in zip(a, b) if i and not j)
    y = sum(1 for i, j in zip(a, b) if j and not i)
    n, k = x + y, min(x, y)
    if n == 0:
        return x, y, 1.0
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return x, y, min(1.0, 2 * p)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def summarize(rows):
    out = {}
    by_sys = defaultdict(list)
    for r in rows:
        by_sys[r["system"]].append(r)
    for name, rs in sorted(by_sys.items()):
        ok = [bool(r.get("ok")) for r in rs]
        lo, hi = ci([float(x) for x in ok])
        runs = [len(r.get("files", [])) for r in rs]
        tok = [r.get("photo_tokens", 0) for r in rs]
        need = [set(map(tuple, r["targets"])) <= set(map(tuple, r.get("files", []))) for r in rs if r["targets"]]
        by_type, by_n = defaultdict(list), defaultdict(list)
        for r in rs:
            by_type[r["type"]].append(bool(r.get("ok")))
            by_n[r["n_slots"]].append(r)
        flips = [r["swap_flip"] for r in rs if "swap_flip" in r]
        out[name] = {
            "n": len(rs), "acc": round(100 * sum(ok) / len(ok), 1), "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
            "heavy_runs": round(sum(runs) / len(rs), 2), "photo_tokens": round(sum(tok) / len(rs), 1),
            "needed_files_encoded": round(100 * sum(need) / len(need), 1) if need else None,
            "ctx_tokens": round(sum(c) / len(c)) if (c := [r["ctx_tokens"] for r in rs if r.get("ctx_tokens")]) else None,
            "kv_mb": round(KV_BYTES_PER_TOKEN * sum(c) / len(c) / 2 ** 20, 1) if c else None,
            "oom": sum(bool(r.get("oom")) for r in rs), "errors": sum("error" in r for r in rs),
            "sec_per_q": round(sum(r.get("sec", 0) for r in rs) / len(rs), 2),
            "by_type": {k: [len(v), round(100 * sum(v) / len(v), 1)] for k, v in sorted(by_type.items())},
            "by_n_slots": {str(k): {"n": len(v), "acc": round(100 * sum(bool(r.get("ok")) for r in v) / len(v), 1),
                                    "heavy_runs": round(sum(len(r.get("files", [])) for r in v) / len(v), 2),
                                    "photo_tokens": round(sum(r.get("photo_tokens", 0) for r in v) / len(v), 1)}
                           for k, v in sorted(by_n.items())},
            "swap_flip_rate": round(100 * sum(flips) / len(flips), 1) if flips else None,
        }
    # paired tests against ours on the questions both answered
    if "ours" in by_sys:
        base = {(r["split"], r["session"], r["turn"]): bool(r.get("ok")) for r in by_sys["ours"]}
        names, tests = [], []
        for name, rs in sorted(by_sys.items()):
            if name == "ours":
                continue
            pairs = [(base[k], bool(r.get("ok"))) for r in rs if (k := (r["split"], r["session"], r["turn"])) in base]
            if not pairs:
                continue
            a, b = zip(*pairs)
            x, y, p = mcnemar(a, b)
            diff = [float(i) - float(j) for i, j in pairs]
            lo, hi = ci(diff)
            names.append(name)
            tests.append({"n": len(pairs), "ours_only": x, "other_only": y, "p": p,
                          "diff": round(100 * sum(diff) / len(diff), 1), "diff_ci95": [round(100 * lo, 1), round(100 * hi, 1)]})
        for t, p in zip(tests, holm([t["p"] for t in tests])):
            t["p_holm"] = p
        out["_vs_ours"] = dict(zip(names, tests))
    return out


def main():
    out_path, paths = sys.argv[1], sys.argv[2:]
    rows = load(paths)
    res = {}
    for split in sorted({r["split"] for r in rows}):
        res[split] = summarize([r for r in rows if r["split"] == split])
    json.dump(res, open(out_path, "w"), indent=2)
    for split, s in res.items():
        print(f"\n=== {split}")
        for name, v in s.items():
            if name.startswith("_"):
                continue
            print(f"{name:12s} n={v['n']:5d} acc {v['acc']:5.1f} [{v['ci95'][0]:.1f},{v['ci95'][1]:.1f}]  runs {v['heavy_runs']:5.2f}  "
                  f"tok {v['photo_tokens']:6.1f}  need {v['needed_files_encoded']}  oom {v['oom']}  err {v['errors']}  "
                  f"flip {v['swap_flip_rate']}  {v['sec_per_q']} s/q")
        for name, t in s.get("_vs_ours", {}).items():
            print(f"   ours vs {name:10s} diff {t['diff']:+.1f} [{t['diff_ci95'][0]:+.1f},{t['diff_ci95'][1]:+.1f}]  "
                  f"discordant {t['ours_only']}/{t['other_only']}  p_holm {t['p_holm']:.2g}")


if __name__ == "__main__":
    main()
