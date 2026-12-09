"""MuirBench (Wang et al., 2024, arXiv 2406.09411; CC-BY-4.0) as a second outside benchmark: 2,600 multiple-choice
questions over 2-9 images (12 tasks: maps, diagrams, photos, slides, ...). Built inside the Kaggle job from the
Hugging Face copy MUIRBENCH/MuirBench (split "test").

Our sessions format: photos only, one question per session. The question's and options' <image> placeholders become
"photo k" in image order, and the options follow inline like a GQA choose question ("... Choose one: photo 2; photo 3;
or None of the choices provided."). Lettered layouts are not used: in our training only the text-only ScienceQA turns
have letters, and in the harness check the model then never asked for an image (P(LOOK) < 0.003). The answer is the letter; "accept" also counts the option's own text. MuirBench marks no needed image, so
targets = every image (oracle = every image at @256).
"""
import json
import os
import re


def build(bench_dir, media_dir):
    """Write bench_dir/sessions_muirbench.jsonl and media_dir/images/muir_<idx>_<j>.jpg. Returns the photo ids."""
    from datasets import load_dataset
    os.makedirs(os.path.join(media_dir, "images"), exist_ok=True)
    os.makedirs(bench_dir, exist_ok=True)
    ds = load_dataset("MUIRBENCH/MuirBench", split="test")
    ids, mismatch = [], 0
    with open(os.path.join(bench_dir, "sessions_muirbench.jsonl"), "w") as f:
        for k, r in enumerate(ds):
            photos = [f"muir_{r['idx']}_{j}" for j in range(len(r["image_list"]))]
            for p, img in zip(photos, r["image_list"]):
                img.convert("RGB").save(os.path.join(media_dir, "images", f"{p}.jpg"), quality=95)
            ids += photos
            texts = [r["question"]] + list(r["options"])
            n_ph = sum(t.count("<image>") for t in texts)
            mismatch += n_ph != len(photos)
            counter = iter(range(1, 10 ** 6))
            texts = [re.sub(r"<image>", lambda m: f"photo {next(counter)}" if n_ph == len(photos) else "", t).strip()
                     for t in texts]
            q, opts = texts[0], texts[1:]
            letters = "ABCDEFGH"[: len(opts)]
            question = f"{q.rstrip()} Choose one: " + "; ".join(opts[:-1]) + f"; or {opts[-1]}."
            ans = r["answer"].strip().upper()
            right = opts[letters.index(ans)] if ans in letters else ""
            accept = [ans] + ([right] if right else []) + (["none"] if right.lower().startswith("none of the") else [])
            s = {"session_id": f"muirbench-{k:05d}", "split": "muirbench", "n_img": len(photos), "n_seg": 0,
                 "n_slots": len(photos), "images": photos, "segments": [],
                 "turns": [{"type": "muir_" + re.sub(r"\W+", "_", r["task"].lower()).strip("_"), "question": question,
                            "answer": ans, "accept": accept, "targets": [["img", j] for j in range(len(photos))],
                            "focus": True, "turn": 0,
                            "meta": {"idx": r["idx"], "task": r["task"], "image_relation": r["image_relation"],
                                     "image_type": r["image_type"], "counterpart_idx": r["counterpart_idx"]}}]}
            f.write(json.dumps(s) + "\n")
    print(f"muirbench: {len(ds)} questions, {len(ids)} photos; placeholder count != photos in {mismatch}", flush=True)
    return ids
