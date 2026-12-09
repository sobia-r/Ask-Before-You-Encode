"""Visual Haystacks (Wu et al., ICLR 2025) as an outside benchmark: real COCO photos, a yes/no question about the one
photo (single needle) or the 2-3 photos (multi needle) that show an anchor object, and N-1 distractor photos.

Our sessions format: photos only (no recording), one question per session, targets = the needle photos. The needle
positions are shuffled with a fixed seed (VHs lists needles first). Photos are named "coco_<id>" and the job links
them to the COCO train2017 files; their MobileNetV3 previews are computed in the job exactly as in the 01c cache.

Local build (no images needed):
    python src/abyl/vhs.py build <vhs_json_dir> <vg image_data.json> <bench_dir> <out_dir>
writes sessions_vhs_<kind>_<N>.jsonl. Each turn's meta records how many of its photos are COCO photos whose Visual
Genome copy appeared in our training or validation sessions (GQA photos are Visual Genome photos), so results can be
reported on the photos the model never saw as well.
"""
import glob
import json
import os
import random
import sys

import numpy as np
import torch

FILES = {"single": "single_needle_VHs_large_visual_haystack_{n}.json", "multi": "multi_needle_visual_haystack_{n}.json"}


def coco_name(path):
    return "coco_" + os.path.basename(path).rsplit(".", 1)[0]


def seen_coco_ids(vg_image_data, bench_dir):
    """COCO ids of every Visual Genome photo used in our training or validation sessions."""
    used = set()
    for split in ("train", "val"):
        for line in open(os.path.join(bench_dir, f"sessions_{split}.jsonl")):
            used.update(json.loads(line)["images"])
    return {f"{d['coco_id']:012d}" for d in json.load(open(vg_image_data)) if d.get("coco_id") and str(d["image_id"]) in used}


def build(vhs_dir, vg_image_data, bench_dir, out_dir, sizes=(("single", 5), ("single", 10), ("single", 20), ("multi", 10)),
          seed=0):
    seen = seen_coco_ids(vg_image_data, bench_dir)
    os.makedirs(out_dir, exist_ok=True)
    for kind, n in sizes:
        items = json.load(open(os.path.join(vhs_dir, FILES[kind].format(n=n))))
        split = f"vhs_{kind}_{n}"
        with open(os.path.join(out_dir, f"sessions_{split}.jsonl"), "w") as f:
            for k, it in enumerate(items):
                pos, neg = [coco_name(p) for p in it["pos_image"]], [coco_name(p) for p in it["neg_image"]]
                photos = pos + neg
                random.Random(f"{seed}-{it['id']}").shuffle(photos)
                q = it["conversations"][0]["value"].replace("<image>", "").strip()
                s = {"session_id": f"{split}-{k:06d}", "split": split, "n_img": len(photos), "n_seg": 0,
                     "n_slots": len(photos), "images": photos, "segments": [],
                     "turns": [{"type": f"vhs_{kind}", "question": q, "answer": it["conversations"][1]["value"].strip().lower(),
                                "targets": [["img", photos.index(p)] for p in pos], "focus": True, "turn": 0,
                                "meta": {"vhs_id": it["id"], "needle": it["needle"], "target": it["target"],
                                         "n_seen": sum(p[5:] in seen for p in photos),
                                         "needle_seen": any(p[5:] in seen for p in pos)}}]}
                f.write(json.dumps(s) + "\n")
        print(split, len(items), "questions;", "with a training photo:",
              sum(any(coco_name(p)[5:] in seen for p in it["pos_image"] + it["neg_image"]) for it in items))


def link_media(bench_dir, splits, coco_dirs, media_dir):
    """media_dir/images/coco_<id>.jpg -> the COCO file found in any of coco_dirs (train2017, val2017), else downloaded
    from images.cocodataset.org. Returns the photo ids."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(os.path.join(media_dir, "images"), exist_ok=True)
    ids = sorted({i for sp in splits for l in open(os.path.join(bench_dir, f"sessions_{sp}.jsonl")) for i in json.loads(l)["images"]})
    have = {}
    for d in coco_dirs:
        for e in os.scandir(d):
            have.setdefault(e.name, e.path)
    missing = []
    for i in ids:
        dst = os.path.join(media_dir, "images", f"{i}.jpg")
        if os.path.lexists(dst):
            continue
        if f"{i[5:]}.jpg" in have:
            os.symlink(have[f"{i[5:]}.jpg"], dst)
        else:
            missing.append(i)

    def fetch(i):
        for sub in ("train2017", "val2017"):
            try:
                urllib.request.urlretrieve(f"http://images.cocodataset.org/{sub}/{i[5:]}.jpg", os.path.join(media_dir, "images", f"{i}.jpg"))
                return True
            except Exception:
                pass
        return False
    with ThreadPoolExecutor(32) as ex:
        failed = [i for i, ok in zip(missing, ex.map(fetch, missing)) if not ok]
    print(f"photos: {len(ids)}; in the attached COCO {len(ids) - len(missing)} (of {len(have)} files in {coco_dirs}); "
          f"downloaded {len(missing) - len(failed)}; failed {len(failed)}", flush=True)
    if failed:
        raise FileNotFoundError(f"{len(failed)} photos not found, e.g. {failed[:3]}")
    return ids


@torch.no_grad()
def cache_previews(ids, media_dir, feat_src, feat_dir, device="cuda", batch=128):
    """images_mnv3.npy for the VHs photos, computed as in cache_features.py (MobileNetV3-small pooled 1024-d, fp16).
    The recording files are linked from the original cache so preview_tags / the one-shot load unchanged."""
    import timm
    from PIL import Image
    from pull_omni import MNV3
    os.makedirs(feat_dir, exist_ok=True)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    m = timm.create_model(MNV3, pretrained=True, num_classes=0).to(device, dtype).eval()
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))
    out = []
    for b in range(0, len(ids), batch):
        x = torch.stack([tf(Image.open(os.path.join(media_dir, "images", f"{i}.jpg")).convert("RGB")) for i in ids[b:b + batch]])
        out.append(m(x.to(device, dtype)).float().cpu().numpy().astype(np.float16))
    np.save(os.path.join(feat_dir, "images_mnv3.npy"), np.concatenate(out))
    open(os.path.join(feat_dir, "images_ids.txt"), "w").write("\n".join(ids))
    for f in glob.glob(os.path.join(feat_src, "clips_*")):
        dst = os.path.join(feat_dir, os.path.basename(f))
        if not os.path.exists(dst):
            os.symlink(f, dst)
    print(f"previews for {len(ids)} photos", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(*sys.argv[2:6])
