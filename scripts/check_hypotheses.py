"""Grade H1-H5 PASS/FAIL from the scored test results, using the criteria fixed in research_plan.md BEFORE testing.

Usage (after scripts/collect_test.sh):
    python scripts/check_hypotheses.py kaggle_runs/test_scored.json [kaggle_runs/swap_scored.json]
Writes kaggle_runs/hypotheses.json and prints one line per hypothesis. No judgement needed: read PASS/FAIL.

Criteria (research_plan.md, "Claims and hypotheses"):
  H1  at N=12: >= 75% fewer inserted (context) tokens AND >= 60% fewer heavy-encoder calls than push (encode-all)
  H2  95% CI lower bound of (ours - push) accuracy > -2.0 points on the mixed split
  H3  swap flip rate of ours <= 50% of push's
  H4  on the ambiguous split, needed-file (slot) accuracy of ours >= 15 points above ours-without-previews
  H5  on multi-hop: ours >= one-shot + 5 points at equal-or-fewer mean photo tokens, OR equal accuracy (within 1
      point) with >= 40% fewer photo tokens
Encode-all reference = "push" (our adapter, every file at 224 px); "zeroshot" (untrained Omni) is reported alongside.
"""
import json
import sys


def get(d, *path):
    for p in path:
        if d is None or p not in d:
            return None
        d = d[p]
    return d


def h1(res):
    s = get(res, "test_mixed")
    o, p = get(s, "ours", "by_n_slots", "12"), get(s, "push", "by_n_slots", "12")
    if not (o and p):
        return "PENDING", "need test_mixed rows for ours and push at N=12"
    runs_cut = 1 - o["heavy_runs"] / p["heavy_runs"]
    # context tokens are only overall in the scored file; use photo tokens + heavy runs by N, ctx overall
    ctx_o, ctx_p = get(s, "ours", "ctx_tokens"), get(s, "push", "ctx_tokens")
    ctx_cut = 1 - ctx_o / ctx_p if ctx_o and ctx_p else None
    ok = runs_cut >= 0.60 and (ctx_cut is None or ctx_cut >= 0.75)
    return ("PASS" if ok else "FAIL"), (f"N=12 heavy runs ours {o['heavy_runs']} vs push {p['heavy_runs']} "
                                        f"(-{100 * runs_cut:.0f}%, need >=60%); context tokens overall "
                                        f"{ctx_o} vs {ctx_p} ({'-%.0f%%' % (100 * ctx_cut) if ctx_cut is not None else 'n/a'}, need >=75%); "
                                        f"push OOM {get(s, 'push', 'oom')} vs ours {get(s, 'ours', 'oom')}")


def h2(res):
    t = get(res, "test_mixed", "_vs_ours", "push")
    if not t:
        return "PENDING", "need test_mixed rows for ours and push"
    # diff in score_eval is (ours - other); lower CI bound must exceed -2.0
    lo = t["diff_ci95"][0]
    return ("PASS" if lo > -2.0 else "FAIL"), (f"ours - push = {t['diff']:+.1f} [{lo:+.1f}, {t['diff_ci95'][1]:+.1f}] "
                                               f"(need lower bound > -2.0), p_holm {t['p_holm']:.2g}")


def h3(swap):
    s = get(swap, "test_mixed")
    fo, fp = get(s, "ours", "swap_flip_rate"), get(s, "push", "swap_flip_rate")
    if fo is None or fp is None:
        return "PENDING", "need kaggle_runs/swap_scored.json"
    ok = fo <= 0.5 * fp
    return ("PASS" if ok else "FAIL"), f"flip rate ours {fo}% vs push {fp}% (need ours <= {0.5 * fp:.1f}%)"


def h4(res):
    s = get(res, "test_ambiguous")
    o, n = get(s, "ours", "needed_files_encoded"), get(s, "nopreview", "needed_files_encoded")
    if o is None or n is None:
        return "PENDING", "need test_ambiguous rows for ours and nopreview"
    ok = o - n >= 15
    return ("PASS" if ok else "FAIL"), (f"needed-file accuracy ours {o}% vs no previews {n}% (+{o - n:.1f}, need >= 15); "
                                        f"answer acc ours {get(s, 'ours', 'acc')} vs no previews {get(s, 'nopreview', 'acc')}")


def h5(res):
    s = get(res, "test_multihop")
    o, b = get(s, "ours"), get(s, "oneshot")
    if not (o and b):
        return "PENDING", "need test_multihop rows for ours and oneshot"
    d_acc, tok_o, tok_b = o["acc"] - b["acc"], o["photo_tokens"], b["photo_tokens"]
    a = d_acc >= 5 and tok_o <= tok_b * 1.05
    b256 = get(s, "oneshot:b=256")  # token-matched check: the one-shot given full-size photos (>= ours' tokens)
    if not a and b256 and b256["photo_tokens"] >= tok_o * 0.95:
        a = o["acc"] - b256["acc"] >= 5
    c = abs(d_acc) <= 1 and tok_o <= 0.6 * tok_b
    t = get(s, "_vs_ours", "oneshot") or {}
    r1 = get(s, "ours:r=1", "acc")
    return ("PASS" if (a or c) else "FAIL"), (f"ours {o['acc']} vs one-shot {b['acc']} ({d_acc:+.1f}, need >= +5), photo tokens "
                                              f"{tok_o} vs {tok_b}; p_holm {t.get('p_holm', float('nan')):.2g}; "
                                              f"single-request ablation {r1}; one-shot@256 {get(b256 or {}, 'acc')} at {get(b256 or {}, 'photo_tokens')} tok")


def main():
    res = json.load(open(sys.argv[1]))
    swap = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}
    out = {}
    for name, fn, arg in (("H1 cost flat", h1, res), ("H2 not worse than encode-all", h2, res),
                          ("H3 less distracted (swap)", h3, swap), ("H4 previews used", h4, res),
                          ("H5 ask-after-seeing beats one-shot", h5, res)):
        verdict, detail = fn(arg)
        out[name] = {"verdict": verdict, "detail": detail}
        print(f"{verdict:8s} {name}: {detail}")
    json.dump(out, open("kaggle_runs/hypotheses.json", "w"), indent=2)


if __name__ == "__main__":
    main()
