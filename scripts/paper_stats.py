"""Every manuscript number that score_eval.py does not already give, computed from the saved per-question rows.

    python scripts/paper_stats.py            -> kaggle_runs/paper_stats.json (and a short printout)

* Accuracy and paired differences with 95% CIs from a session-clustered percentile bootstrap (10,000 resamples), as
  fixed in research_plan.md: the questions of one session share its attachments, so sessions are resampled.
* Cost and accuracy by number of attached files N, accuracy by question type, request statistics of ours.
* Encode-all without its out-of-memory questions (paired with ours).
* The swap tests: the original one (any unseen photo) and the corrected one (the replacement keeps the benchmark rules).
* Visual Haystacks (and its swap test) and MuirBench, when their rows exist.
Numbers are percentages unless the key says otherwise.
"""
import collections
import glob
import json
import math
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "kaggle_runs")
KV_BYTES_PER_TOKEN = 36 * 2 * 2 * 128 * 2  # Qwen2.5-Omni-3B thinker: 36 layers, K and V, 2 KV heads, head dim 128, fp16
B = 10_000


def rows_of(patterns):
    """Pool rows; a (system, split, session, turn) appearing twice keeps the last one (as score_eval.py)."""
    out = {}
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(RUNS, pat))):
            for line in open(p):
                r = json.loads(line)
                out[(r["system"], r["split"], r["session"], r["turn"])] = r
    return list(out.values())


def by_system(rows):
    d = collections.defaultdict(dict)
    for r in rows:
        d[r["system"]][(r["session"], r["turn"])] = r
    return d


def cluster_boot(values_by_q, b=B, seed=0):
    """values_by_q: {(session, turn): x}. Mean and 95% CI of the mean, resampling sessions."""
    sess = collections.defaultdict(list)
    for (s, _), x in values_by_q.items():
        sess[s].append(float(x))
    keys = sorted(sess)
    sums = np.array([sum(sess[k]) for k in keys])
    cnts = np.array([len(sess[k]) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), (b, len(keys)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    m = sums.sum() / cnts.sum()
    return [round(float(100 * m), 1), round(100 * float(np.percentile(means, 2.5)), 1), round(100 * float(np.percentile(means, 97.5)), 1)]


def mcnemar(a, b):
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


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 2) if xs else None


def system_summary(rs):
    """rs: {(session, turn): row} of one system on one split."""
    v = list(rs.values())
    ctx = [r.get("ctx_tokens") for r in v]
    need = [set(map(tuple, r["targets"])) <= set(map(tuple, r.get("files", []))) for r in v if r["targets"]]
    return {"n": len(v), "acc": cluster_boot({k: bool(r.get("ok")) for k, r in rs.items()}),
            "heavy_runs": mean([len(r.get("files", [])) for r in v]),
            "photo_runs": mean([sum(f[0] == "img" for f in r.get("files", [])) for r in v]),
            "audio_runs": mean([sum(f[0] == "aud" for f in r.get("files", [])) for r in v]),
            "photo_tokens": mean([r.get("photo_tokens", 0) for r in v]),
            "ctx_tokens": mean(ctx), "kv_mib": round(KV_BYTES_PER_TOKEN * mean(ctx) / 2 ** 20, 1) if mean(ctx) else None,
            "needed_files": round(100 * float(np.mean(need)), 1) if need else None,
            "oom": sum(bool(r.get("oom")) for r in v), "sec_per_q": mean([r.get("sec") for r in v])}


def paired(sysrows, ref="ours"):
    """ours - other on common questions: clustered CI, McNemar, Holm over the comparisons in this split."""
    out, names, ps = {}, [], []
    base = sysrows.get(ref, {})
    for name, rs in sorted(sysrows.items()):
        if name == ref:
            continue
        common = sorted(set(base) & set(rs))
        if not common:
            continue
        a = [bool(base[k].get("ok")) for k in common]
        b = [bool(rs[k].get("ok")) for k in common]
        x, y, p = mcnemar(a, b)
        out[name] = {"n": len(common), "diff": cluster_boot({k: float(i) - float(j) for k, i, j in zip(common, a, b)}),
                     "ours_only": x, "other_only": y, "p": p}
        names.append(name)
        ps.append(p)
    for name, p in zip(names, holm(ps)):
        out[name]["p_holm"] = p
    return out


def split_block(rows, split):
    rs = [r for r in rows if r["split"] == split]
    sysrows = by_system(rs)
    block = {"systems": {k: system_summary(v) for k, v in sorted(sysrows.items())}, "vs_ours": paired(sysrows)}
    # by number of attached files
    block["by_n"] = {}
    for n in sorted({r["n_slots"] for r in rs}):
        sub = by_system([r for r in rs if r["n_slots"] == n])
        block["by_n"][str(n)] = {k: system_summary(v) for k, v in sorted(sub.items())}
    # by question type
    types = sorted({r["type"] for r in rs})
    block["by_type"] = {t: {k: {"n": len(v), "acc": round(100 * float(np.mean([bool(r.get("ok")) for r in v])), 1)}
                            for k, v in sorted(by_system([r for r in rs if r["type"] == t]).items())
                            for v in [list(v.values())]} for t in types}
    # encode-all without its OOM questions, paired with ours
    if "push" in sysrows and "ours" in sysrows:
        keep = [k for k, r in sysrows["push"].items() if not r.get("oom") and k in sysrows["ours"]]
        a = {k: bool(sysrows["ours"][k].get("ok")) for k in keep}
        b = {k: bool(sysrows["push"][k].get("ok")) for k in keep}
        block["push_fits"] = {"n": len(keep), "ours": cluster_boot(a), "push": cluster_boot(b),
                              "diff": cluster_boot({k: float(a[k]) - float(b[k]) for k in keep})}
        block["by_type_push_fits"] = {
            t: {"n": len(ks), "ours": round(100 * float(np.mean([a[k] for k in ks])), 1),
                "push": round(100 * float(np.mean([b[k] for k in ks])), 1)}
            for t in types for ks in [[k for k in keep if sysrows["push"][k]["type"] == t]] if ks}
    return block


def request_stats(rows, split):
    """How ours asked: share of questions with no request, sizes of photo requests, two-step behaviour."""
    v = [r for r in rows if r["split"] == split and r["system"] == "ours"]
    if not v:
        return None
    sizes = collections.Counter()
    for r in v:
        for q in r.get("requests", []):
            for s in (16, 64, 256):
                if f"@{s}" in q:
                    sizes[s] += q.count(f"@{s}")
    out = {"n": len(v), "no_request": round(100 * float(np.mean([not r.get("files") for r in v])), 1),
           "requests_per_q": mean([len(r.get("requests", [])) for r in v]),
           "photo_request_sizes": {str(k): sizes[k] for k in (16, 64, 256)},
           "pushed_by_tau": round(100 * float(np.mean([r.get("p_look") is not None and bool(r.get("files")) for r in v])), 1),
           "by_type_asked": {t: round(100 * float(np.mean([bool(r.get("files")) for r in v if r["type"] == t])), 1)
                             for t in sorted({r["type"] for r in v})}}
    mh = [r for r in v if r["type"] == "multihop"]
    out["mix_by_type"] = request_mix(v)
    if mh:
        def part_ok(r):
            need = {tuple(t) for t in r["targets"] if t[0] == "aud"}
            return need <= {tuple(f) for f in r.get("files", [])}

        def photo_ok(r):
            need = {tuple(t) for t in r["targets"] if t[0] == "img"}
            return need <= {tuple(f) for f in r.get("files", [])}
        two = [r for r in mh if len(r.get("requests", [])) == 2 and "part" in r["requests"][0] and "photo" in r["requests"][1]]
        out["multihop"] = {"n": len(mh), "two_step_part_then_photo": round(100 * len(two) / len(mh), 1),
                           "right_part": round(100 * float(np.mean([part_ok(r) for r in mh])), 1),
                           "right_photo": round(100 * float(np.mean([photo_ok(r) for r in mh])), 1),
                           "right_photo_given_right_part": round(100 * float(np.mean([photo_ok(r) for r in mh if part_ok(r)])), 1),
                           "acc_given_right_photo": round(100 * float(np.mean([bool(r["ok"]) for r in mh if photo_ok(r)])), 1),
                           "acc_given_wrong_photo": round(100 * float(np.mean([bool(r["ok"]) for r in mh if not photo_ok(r)])), 1)}
    return out


def request_mix(v):
    """What ours requested, by question type: no files, audio only, images only (at the largest requested size), or
    audio and images. Also the share of questions for which every image of the session was requested."""
    out = {}
    for t in sorted({r["type"] for r in v}):
        rs = [r for r in v if r["type"] == t]
        c = collections.Counter()
        for r in rs:
            f = r.get("files", [])
            img, aud = any(x[0] == "img" for x in f), any(x[0] == "aud" for x in f)
            sizes = [int(s) for q in r.get("requests", []) for s in re.findall(r"@(\d+)", q)]
            c["none" if not f else "audio+image" if img and aud else "audio" if aud else
              f"image@{max(sizes) if sizes else 64}"] += 1
        out[t] = {"n": len(rs), **{k: round(100 * x / len(rs), 1) for k, x in sorted(c.items())},
                  "all_images": round(100 * float(np.mean([sum(x[0] == "img" for x in r.get("files", [])) == r["n_img"]
                                                            for r in rs])), 1)}
    return out


def right_file(rows, split, systems=("ours", "nopreview", "oneshot", "oneshot:b=256", "keyword", "push", "oracle")):
    """Which image was opened and what followed. For each system: the share of image questions whose needed images were
    all encoded, and the accuracy when they were (right) or were not (wrong). The oracle is also scored on the questions
    where ours opened the right images and on those where it did not, so both are compared on the same questions."""
    by = by_system([r for r in rows if r["split"] == split and any(t[0] == "img" for t in r["targets"])])
    if "ours" not in by:
        return None

    def opened(r):
        need = {tuple(t) for t in r["targets"] if t[0] == "img"}
        return need <= {tuple(f) for f in r.get("files", [])}

    def pct(xs):
        xs = list(xs)
        return round(100 * float(np.mean(xs)), 1) if xs else None
    out = {}
    for s in systems:
        if s in by:
            v = by[s]
            out[s] = {"n": len(v), "right": pct(opened(r) for r in v.values()),
                      "acc_right": pct(bool(r.get("ok")) for r in v.values() if opened(r)),
                      "acc_wrong": pct(bool(r.get("ok")) for r in v.values() if not opened(r))}
    ours = by["ours"]
    if "oracle" in by:
        o = by["oracle"]
        out["oracle_on_ours_right"] = pct(bool(o[k].get("ok")) for k, r in ours.items() if opened(r) and k in o)
        out["oracle_on_ours_wrong"] = pct(bool(o[k].get("ok")) for k, r in ours.items() if not opened(r) and k in o)
    one = all(sum(t[0] == "img" for t in r["targets"]) == 1 for r in ours.values())
    out["uniform"] = pct(1 / r["n_img"] for r in ours.values()) if one else None
    return out


def look_answers(rows):
    """Systems that must answer at once had only the token that starts 'LOOK:' banned, so a few answers still begin with
    a lowercase 'look'. They are scored as wrong; 'imputed' scores them at the system's accuracy on its other questions."""
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["split"], r["system"])].append(r)
    out = {}
    for (split, system), v in sorted(g.items()):
        is_look = [str(r.get("pred", "")).strip().lower().startswith("look") for r in v]
        if system == "ours" or not any(is_look):
            continue
        rest = [bool(r.get("ok")) for r, lk in zip(v, is_look) if not lk]
        out[f"{split}/{system}"] = {"n": len(v), "look": sum(is_look), "share": round(100 * sum(is_look) / len(v), 1),
                                    "acc": round(100 * float(np.mean([bool(r.get("ok")) for r in v])), 1),
                                    "imputed": round(100 * (sum(rest) + sum(is_look) * float(np.mean(rest))) / len(v), 1)}
    return out


def swap_block(rows):
    """Flip rates of ours and push on questions where both have a swap result; also without push OOM."""
    s = by_system(rows)
    o, p = s.get("ours", {}), s.get("push", {})
    keys = [k for k in o if k in p and o[k].get("swap_flip") is not None and p[k].get("swap_flip") is not None]
    if not keys:
        return None
    clean = [k for k in keys if not p[k].get("oom") and not p[k].get("swap_oom") and "error" not in p[k] and "error" not in o[k]]

    def rates(ks):
        fo = {k: bool(o[k]["swap_flip"]) for k in ks}
        fp = {k: bool(p[k]["swap_flip"]) for k in ks}
        # ratio CI: resample sessions, ratio of flip counts
        sess = collections.defaultdict(lambda: [0, 0])
        for k in ks:
            sess[k[0]][0] += fo[k]
            sess[k[0]][1] += fp[k]
        arr = np.array(list(sess.values()), float)
        idx = np.random.default_rng(0).integers(0, len(arr), (B, len(arr)))
        num, den = arr[idx, 0].sum(1), arr[idx, 1].sum(1)
        ratio = num / np.maximum(den, 1e-9)
        res = {"n": len(ks), "ours": cluster_boot(fo), "push": cluster_boot(fp),
               "diff": cluster_boot({k: float(fo[k]) - float(fp[k]) for k in ks}),
               "ratio": [round(sum(fo.values()) / max(1, sum(fp.values())), 2),
                         round(float(np.percentile(ratio, 2.5)), 2), round(float(np.percentile(ratio, 97.5)), 2)]}
        if all("swap_ok" in o[k] for k in ks):
            for name, d in (("ours", o), ("push", p)):
                res[f"{name}_right_to_wrong"] = round(100 * float(np.mean([bool(d[k]["ok"]) and not d[k]["swap_ok"] for k in ks])), 1)
                res[f"{name}_wrong_to_right"] = round(100 * float(np.mean([not d[k]["ok"] and bool(d[k]["swap_ok"]) for k in ks])), 1)
                res[f"{name}_acc_before_after"] = [round(100 * float(np.mean([bool(d[k]["ok"]) for k in ks])), 1),
                                                   round(100 * float(np.mean([bool(d[k]["swap_ok"]) for k in ks])), 1)]
        by_t = collections.defaultdict(list)
        for k in ks:
            by_t[o[k]["type"]].append(k)
        res["by_type"] = {t: {"n": len(v), "ours": round(100 * float(np.mean([o[k]["swap_flip"] for k in v])), 1),
                              "push": round(100 * float(np.mean([p[k]["swap_flip"] for k in v])), 1)} for t, v in sorted(by_t.items())}
        return res
    return {"all": rates(keys), "push_fits": rates(clean)}


def vhs_block():
    rows = rows_of(["abyl-06-vhs-[ab]/summary/rows_vhs_*.jsonl"])
    if not rows:
        return None
    meta = {}
    for p in glob.glob(os.path.join(ROOT, "data", "vhs", "sessions_vhs_*.jsonl")):
        for line in open(p):
            s = json.loads(line)
            meta[s["session_id"]] = s["turns"][0]["meta"]
    out = {}
    for split in sorted({r["split"] for r in rows}):
        blk = split_block(rows, split)
        rs = by_system([r for r in rows if r["split"] == split])
        blk["yes_rate"] = {k: round(100 * float(np.mean([str(r.get("pred", "")).strip().lower().startswith("yes") for r in v.values()])), 1)
                           for k, v in rs.items()}
        unseen = {k: {q: r for q, r in v.items() if not meta[q[0]]["needle_seen"]} for k, v in rs.items()}
        blk["needle_never_seen"] = {"systems": {k: system_summary(v) for k, v in unseen.items()}, "vs_ours": paired(unseen)}
        none_seen = {k: {q: r for q, r in v.items() if meta[q[0]]["n_seen"] == 0} for k, v in rs.items()}
        blk["no_photo_seen"] = {"systems": {k: system_summary(v) for k, v in none_seen.items()}, "vs_ours": paired(none_seen)}
        blk["right_file"] = right_file(rows, split)
        blk.pop("by_type", None)
        out[split] = blk
    sw = rows_of(["abyl-07-vhs-swap/summary/rows_vhs_*.jsonl"])
    if sw:
        out["swap_single_10"] = swap_block(sw)
    return out


def muir_block():
    rows = rows_of(["abyl-07-muir-[01]/summary/rows_muirbench_*.jsonl"])
    if not rows:
        return None
    meta = {}
    for p in glob.glob(os.path.join(RUNS, "abyl-07-muir-[01]", "summary", "sessions_muirbench.jsonl"))[:1]:
        for line in open(p):
            s = json.loads(line)
            meta[s["session_id"]] = (s["turns"][0]["meta"], s["turns"][0]["answer"], s["turns"][0]["accept"])
    blk = split_block(rows, "muirbench")
    rs = by_system(rows)
    # strict scoring: the letter only (the run's "ok" also accepts the option text)
    from_letter = lambda r: str(r.get("pred", "")).strip().strip("().").upper() == meta[r["session"]][1]
    blk["letter_only_acc"] = {k: round(100 * float(np.mean([from_letter(r) for r in v.values()])), 1) for k, v in rs.items()}
    by_task = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, v in rs.items():
        for q, r in v.items():
            by_task[meta[q[0]][0]["task"]][k].append(bool(r.get("ok")))
    blk["by_task"] = {t: {k: [len(v), round(100 * float(np.mean(v)), 1)] for k, v in d.items()} for t, d in sorted(by_task.items())}
    by_n = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, v in rs.items():
        for q, r in v.items():
            by_n[min(r["n_img"], 6)][k].append(bool(r.get("ok")))
    blk["by_n_img_capped6"] = {str(n): {k: [len(v), round(100 * float(np.mean(v)), 1)] for k, v in d.items()} for n, d in sorted(by_n.items())}
    blk["requests"] = request_stats(rows, "muirbench")
    return blk


def main():
    main_rows = rows_of(["abyl-05-test-mixed-*/summary/rows_*.jsonl", "abyl-05-test-multihop-*/summary/rows_*.jsonl",
                         "abyl-05-test-ambiguous-*/summary/rows_*.jsonl", "abyl-04-zs-b/summary/rows_*.jsonl"])
    res = {"bootstrap": f"session-clustered percentile bootstrap, {B} resamples", "test": {}, "requests": {}}
    for split in ("test_mixed", "test_ambiguous", "test_multihop"):
        res["test"][split] = split_block(main_rows, split)
        res["requests"][split] = request_stats(main_rows, split)
    # chance of picking the right photo uniformly on the ambiguous split
    amb = [r for r in main_rows if r["split"] == "test_ambiguous" and r["system"] == "ours"]
    res["ambiguous_uniform_photo_chance"] = round(100 * float(np.mean([1 / r["n_img"] for r in amb])), 1)
    seeds = {}
    for k, pat in ((0, None), (1, "abyl-05-seed1-*/summary/rows_*.jsonl"), (2, "abyl-05-seed2-*/summary/rows_*.jsonl")):
        rs = [r for r in main_rows if r["system"] == "ours"] if pat is None else rows_of([pat])
        if rs:
            seeds[str(k)] = {sp: cluster_boot({(r["session"], r["turn"]): bool(r["ok"]) for r in rs if r["split"] == sp})
                             for sp in ("test_mixed", "test_multihop", "test_ambiguous")}
    res["seeds"] = seeds
    res["right_file"] = {sp: right_file(main_rows, sp) for sp in ("test_ambiguous", "test_multihop")}
    res["look_answers"] = look_answers(main_rows + rows_of(["abyl-06-vhs-[ab]/summary/rows_vhs_*.jsonl",
                                                            "abyl-07-muir-[01]/summary/rows_muirbench_*.jsonl"]))
    res["swap_original"] = swap_block(rows_of(["abyl-05-test-swap/summary/rows_*.jsonl"]))
    res["swap_corrected"] = swap_block(rows_of(["abyl-07-swap-rule/summary/rows_*.jsonl"]))
    res["vhs"] = vhs_block()
    res["muirbench"] = muir_block()
    out = os.path.join(RUNS, "paper_stats.json")
    json.dump(res, open(out, "w"), indent=1)
    t = res["test"]["test_mixed"]
    print("mixed acc (clustered):", {k: v["acc"] for k, v in t["systems"].items()})
    print("mixed ours - other:", {k: v["diff"] for k, v in t["vs_ours"].items()})
    for n, d in t["by_n"].items():
        print(f"N={n}:", {k: (v["acc"][0], v["heavy_runs"], v["ctx_tokens"], v["kv_mib"], v["oom"], v["sec_per_q"]) for k, v in d.items()})
    print("wrote", out)


if __name__ == "__main__":
    main()
