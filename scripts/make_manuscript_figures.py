"""Figures of the manuscript, from kaggle_runs/paper_stats.json and the saved rows (scripts/paper_stats.py first).

    python scripts/make_manuscript_figures.py      -> manuscript/figures/{scaling,vhs}.pdf

Palette: the validated categorical slots 1-3 (blue, orange, aqua; all-pairs CVD dE >= 9.2) for ABYE, encode-all and the
one-shot budgeter, the oracle as a neutral dashed reference. Every series is direct-labelled and has its own marker,
so identity never rests on colour alone (aqua is below 3:1 contrast on white).
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "manuscript", "figures")
S = json.load(open(os.path.join(ROOT, "kaggle_runs", "paper_stats.json")))

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STYLE = {  # system -> (label, colour, marker, linestyle, z)
    "ours": ("ABYE (ours)", "#2a78d6", "o", "-", 5),
    "push": ("Encode-all", "#eb6834", "s", "-", 4),
    "oneshot": ("One-shot budgeter", "#1baf7a", "^", "-", 3),
    "oracle": ("Oracle file choice", "#8a8984", "", "--", 2),
}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})


def style_axes(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def line(ax, xs, ys, key, label_at_end=True, dy=0.0):
    lab, col, mk, ls, z = STYLE[key]
    ax.plot(xs, ys, color=col, marker=mk or None, markersize=4.5, linewidth=1.6 if key == "ours" else 1.2,
            linestyle=ls, zorder=z, markeredgecolor="white", markeredgewidth=0.6)
    if label_at_end:
        ax.annotate(lab, (xs[-1], ys[-1]), xytext=(5, dy), textcoords="offset points", va="center", ha="left",
                    fontsize=7, color=INK)


def push_fits_by_n():
    """Encode-all accuracy on the mixed-split questions where it did not run out of memory, by N."""
    rows = {}
    for p in glob.glob(os.path.join(ROOT, "kaggle_runs", "abyl-05-test-mixed-*", "summary", "rows_*.jsonl")):
        for line_ in open(p):
            r = json.loads(line_)
            if r["system"] == "push":
                rows[(r["session"], r["turn"])] = r
    out = {}
    for n in (3, 6, 12):
        v = [r for r in rows.values() if r["n_slots"] == n and not r.get("oom")]
        out[n] = 100 * sum(bool(r["ok"]) for r in v) / len(v)
    return out


KV_MIB_PER_TOKEN = 36 / 1024  # 36 KiB of KV cache per context token (Qwen2.5-Omni-3B thinker, fp16)
LIGHT = "#a9c9ef"  # light tint of the ABYE blue: ablations and "wrong image" bars


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    if os.environ.get("PREVIEW_DIR"):  # optional PNG previews for proofreading
        fig.savefig(os.path.join(os.environ["PREVIEW_DIR"], name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def fig_scaling():
    b = S["test"]["test_mixed"]["by_n"]
    ns = [3, 6, 12]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 1.8), gridspec_kw={"wspace": 0.72})
    offs = {"ours": 0, "push": 0, "oneshot": -5, "oracle": 5}
    for k in ("oracle", "oneshot", "push", "ours"):  # the three cheap curves overlap: one shared label
        line(a1, ns, [b[str(n)][k]["ctx_tokens"] for n in ns], k, label_at_end=False)
    oom12 = 100 * b["12"]["push"]["oom"] / b["12"]["push"]["n"]
    a1.annotate(f"Encode-all: out of memory\non {oom12:.1f}% of questions at $N$=12", (12, b["12"]["push"]["ctx_tokens"]),
                xytext=(8.9, 5250), textcoords="data", fontsize=6.8, color=INK, ha="right", va="top",
                arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.5, "shrinkA": 1, "shrinkB": 3})
    a1.annotate("ABYE (ours), one-shot budgeter,\noracle file choice", (12, b["12"]["ours"]["ctx_tokens"]),
                xytext=(0, 9), textcoords="offset points", fontsize=6.8, color=INK, ha="right", va="bottom")
    a1.set_xticks(ns)
    a1.set_xlim(2.4, 12.6)
    a1.set_ylim(0, 5400)
    a1.set_xlabel("Attached files per session ($N$)")
    a1.set_ylabel("Context tokens per question")
    a1.set_title("(a) Context length and memory", loc="left", color=INK)
    kv = a1.secondary_yaxis("right", functions=(lambda t: t * KV_MIB_PER_TOKEN, lambda m: m / KV_MIB_PER_TOKEN))
    kv.set_ylabel("KV cache (MiB)", color=INK2)
    kv.set_yticks([0, 50, 100, 150])
    kv.spines["right"].set_color(INK2)
    kv.spines["right"].set_linewidth(0.6)
    style_axes(a1)
    for k in ("oracle", "oneshot", "push", "ours"):
        line(a2, ns, [b[str(n)][k]["acc"][0] for n in ns], k, dy=offs[k])
    fits = push_fits_by_n()
    a2.plot([12], [fits[12]], marker="s", markersize=4.5, markerfacecolor="white", markeredgecolor=STYLE["push"][1],
            linestyle="none", zorder=4)
    a2.annotate("without OOM", (12, fits[12]), xytext=(5, 0), textcoords="offset points", fontsize=6.5, color=INK2,
                va="center")
    a2.set_xticks(ns)
    a2.set_xlim(2.4, 12.6)
    a2.set_ylim(45, 76)
    a2.set_xlabel("Attached files per session ($N$)")
    a2.set_ylabel("Accuracy (%)")
    a2.set_title("(b) Accuracy", loc="left", color=INK)
    style_axes(a2)
    save(fig, "scaling")
    return fits


def bar_value(ax, x, y, fs=6.3, inside_colour=None):
    """Value label: inside the top of a tall bar (in inside_colour), otherwise just above it."""
    if inside_colour and y >= 18:
        ax.text(x, y - 3.2, f"{y:.0f}", ha="center", va="top", fontsize=fs, color=inside_colour, zorder=5)
    else:
        ax.text(x, y + 1.2, f"{y:.0f}", ha="center", va="bottom", fontsize=fs, color=INK, zorder=5)


def fig_rightfile():
    """(a) How often the right image is opened. (b) Accuracy on the questions where ABYE opened the right image, the
    oracle on exactly those questions, and ABYE where it opened a wrong image."""
    sets = [("Multi-hop", S["right_file"]["test_multihop"]), ("Ambiguous", S["right_file"]["test_ambiguous"]),
            ("Visual Haystacks\n(10 photos)", S["vhs"]["vhs_single_10"]["right_file"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 1.95), gridspec_kw={"wspace": 0.26})
    w = 0.26
    for i, (_, d) in enumerate(sets):
        for j, (k, col) in enumerate((("oneshot", STYLE["oneshot"][1]), ("nopreview", LIGHT), ("ours", STYLE["ours"][1]))):
            x = i + (j - 1) * w
            if k not in d:
                a1.text(x, 1.5, "n/a", ha="center", va="bottom", fontsize=5.8, color=INK2)
                continue
            a1.bar(x, d[k]["right"], w * 0.9, color=col, zorder=3)
            bar_value(a1, x, d[k]["right"], inside_colour=INK if col == LIGHT else "white")
        a1.plot([i - 1.65 * w, i + 1.65 * w], [d["uniform"]] * 2, color=INK, linewidth=0.9, linestyle=(0, (2.5, 1.5)),
                zorder=4)
    a1.set_ylim(0, 84)
    a1.set_ylabel("Right image opened (%)")
    a1.set_title("(a) Previews pick the image", loc="left", color=INK, pad=21)
    a1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=STYLE["oneshot"][1]), plt.Rectangle((0, 0), 1, 1, color=LIGHT),
                       plt.Rectangle((0, 0), 1, 1, color=STYLE["ours"][1]),
                       plt.Line2D([], [], color=INK, linewidth=0.9, linestyle=(0, (2.5, 1.5)))],
              labels=["One-shot budgeter", "ABYE without previews", "ABYE (ours)", "Uniform guess"],
              loc="lower left", bbox_to_anchor=(-0.02, 0.995), ncol=2, frameon=False, fontsize=6.4,
              handlelength=1.4, columnspacing=1.0, handletextpad=0.5, borderaxespad=0.1)
    for i, (_, d) in enumerate(sets):
        vals = ((d["ours"]["acc_right"], STYLE["ours"][1], None, STYLE["ours"][1]),
                (d["oracle_on_ours_right"], STYLE["oracle"][1], None, STYLE["oracle"][1]),
                (d["ours"]["acc_wrong"], "white", "/////", STYLE["ours"][1]))
        for j, (y, col, hatch, edge) in enumerate(vals):
            x = i + (j - 1) * w
            a2.bar(x, y, w * 0.9, color=col, hatch=hatch, edgecolor=edge, linewidth=0.6, zorder=3)
            bar_value(a2, x, y)
    a2.plot([1.6, 2.4], [50, 50], color=INK2, linewidth=0.7, linestyle=":", zorder=4)
    a2.text(2.42, 50, "chance", fontsize=5.8, color=INK2, va="center", ha="left")
    a2.set_ylim(0, 105)
    a2.set_ylabel("Accuracy (%)")
    a2.set_title("(b) The right image gives oracle accuracy", loc="left", color=INK, pad=21)
    a2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=STYLE["ours"][1]),
                       plt.Rectangle((0, 0), 1, 1, color=STYLE["oracle"][1]),
                       plt.Rectangle((0, 0), 1, 1, facecolor="white", hatch="/////", edgecolor=STYLE["ours"][1],
                                     linewidth=0.6)],
              labels=["ABYE, right image opened", "Oracle, same questions", "ABYE, wrong image opened"],
              loc="lower left", bbox_to_anchor=(-0.02, 0.995), ncol=2, frameon=False, fontsize=6.4,
              handlelength=1.4, columnspacing=1.0, handletextpad=0.5, borderaxespad=0.1)
    for ax in (a1, a2):
        ax.set_xticks(range(len(sets)))
        ax.set_xticklabels([s[0] for s in sets], fontsize=7)
        ax.set_xlim(-0.55, len(sets) - 0.45)
        ax.tick_params(axis="x", length=0)
        style_axes(ax)
    save(fig, "rightfile")


def fig_requests():
    """What ABYE requests, by question type (mixed test split)."""
    m = S["requests"]["test_mixed"]["mix_by_type"]
    order = [("text_only", "Text only"), ("audio_segment", "Audio segment"), ("image_named", "Named image"),
             ("image_ambiguous", "Ambiguous image"), ("global_count", "Counting"), ("multihop", "Multi-hop")]
    cats = [("none", "No files", "#d9d8d4", INK), ("audio", "Audio segment", STYLE["oneshot"][1], "white"),
            ("image@16", "Image(s) at 112 px", LIGHT, INK), ("image@256", "Image(s) at 448 px", STYLE["ours"][1], "white"),
            ("audio+image", "Segment, then image", "#7d5ba6", "white")]
    fig, ax = plt.subplots(figsize=(5.5, 1.75))
    for i, (t, lab) in enumerate(order):
        left = 0.0
        for k, _, col, tc in cats:
            v = m[t].get(k, 0.0)
            if v <= 0:
                continue
            ax.barh(i, v, left=left, height=0.62, color=col, edgecolor="white", linewidth=0.5, zorder=3)
            if v >= 9:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=6.3, color=tc, zorder=4)
            left += v
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{lab} ({m[t]['n']:,})" for t, lab in order], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of questions (%)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c[2]) for c in cats], labels=[c[1] for c in cats],
              loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=5, frameon=False, fontsize=6.4, handlelength=1.2,
              columnspacing=0.9, handletextpad=0.4, borderaxespad=0.1)
    save(fig, "requests")


def fig_vhs():
    v = S["vhs"]
    sizes = [5, 10, 20]
    sp = {5: "vhs_single_5", 10: "vhs_single_10", 20: "vhs_single_20"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 1.95), gridspec_kw={"wspace": 0.78})
    for k in ("oracle", "oneshot", "push", "ours"):
        line(a1, sizes, [v[sp[n]]["systems"][k]["acc"][0] for n in sizes], k, label_at_end=k != "oracle",
             dy={"push": -5, "ours": 5, "oneshot": 0, "oracle": 0}[k])
    a1.annotate("Oracle", (20, v[sp[20]]["systems"]["oracle"]["acc"][0]), xytext=(5, 0), textcoords="offset points",
                va="center", ha="left", fontsize=7, color=INK)
    a1.axhline(50, color=INK2, linewidth=0.6, linestyle=":")
    a1.annotate("chance", (12, 50), xytext=(0, -2), textcoords="offset points", fontsize=6.5, color=INK2, va="top",
                ha="center")
    a1.set_xticks(sizes)
    a1.set_xlim(3.5, 21)
    a1.set_ylim(45, 92)
    a1.set_xlabel("Photos in the haystack")
    a1.set_ylabel("Accuracy (%)")
    a1.set_title("(a) Visual Haystacks, single needle", loc="left", color=INK)
    style_axes(a1)
    for k in ("oneshot", "push", "ours"):
        line(a2, sizes, [v[sp[n]]["systems"][k]["photo_tokens"] for n in sizes], k, dy={"oneshot": -3, "ours": 4, "push": 0}[k])
    a2.set_xticks(sizes)
    a2.set_xlim(3.5, 21)
    a2.set_ylim(0, 1400)
    a2.set_xlabel("Photos in the haystack")
    a2.set_ylabel("Image tokens per question")
    a2.set_title("(b) Image tokens", loc="left", color=INK)
    style_axes(a2)
    save(fig, "vhs")


if __name__ == "__main__":
    fits = fig_scaling()
    print("encode-all accuracy where it fits, by N:", {k: round(x, 1) for k, x in fits.items()})
    if S.get("vhs"):
        fig_vhs()
        fig_rightfile()
    fig_requests()
    print("figures written to", OUT)
