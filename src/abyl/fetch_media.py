"""Phase 1b: fetch only the photos and clips the benchmark uses (CPU only).

Photos: pulled one by one out of GQA's 21.8 GB images.zip with HTTP range reads,
resized to max side 512 (enough for SigLIP-224 and MobileNet-224), JPEG q90.
Clips: pulled one by one out of Clotho-AQA's audio_files.zip, mixed to mono,
resampled to 16 kHz (Whisper's rate), stored as 16-bit WAV. Padding to 30 s
happens later, at encoding time.

Resumable: files that already exist are skipped, so a cut-off session can be rerun.
Also writes audit_<split>.html pages (photos + clip captions) for the hand-check.
"""
import base64
import concurrent.futures as cf
import html
import io
import json
import math
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

GQA_IMAGES_ZIP = "https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip"
AQA_AUDIO_ZIP = "https://zenodo.org/records/6473207/files/audio_files.zip?download=1"
CAPS_URL = "https://zenodo.org/records/4783391/files/clotho_captions_{split}.csv?download=1"


@dataclass
class FetchConfig:
    bench_dir: str = "/kaggle/input/abyl-benchmark"
    out_dir: str = "/kaggle/working/media"
    workers: int = 4  # the GQA server answers 503 to many parallel connections
    max_side: int = 512
    sample_rate: int = 16000
    audit_splits: tuple = ("test_mixed", "test_ambiguous", "test_multihop", "test_matched")


def _retry(fn, tries=6):
    """Retry with exponential backoff; the download servers throttle bursts with 503s."""
    for attempt in range(tries):
        try:
            return fn()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(min(60, 2 ** attempt + random.random() * 2))


def _chunks(items, n):
    k = math.ceil(len(items) / n)
    return [items[i:i + k] for i in range(0, len(items), k)]


def _fetch_images(ids, cfg):
    from PIL import Image
    from remotezip import RemoteZip
    done, failed = 0, []
    with _retry(lambda: RemoteZip(GQA_IMAGES_ZIP)) as z:
        for iid in ids:
            path = os.path.join(cfg.out_dir, "images", f"{iid}.jpg")
            if os.path.exists(path):
                done += 1
                continue
            try:
                im = Image.open(io.BytesIO(_retry(lambda: z.read(f"images/{iid}.jpg")))).convert("RGB")
                im.thumbnail((cfg.max_side, cfg.max_side))
                im.save(path + ".part", "JPEG", quality=90)
                os.replace(path + ".part", path)
                done += 1
            except Exception as e:  # keep going; report at the end
                failed.append((iid, repr(e)))
    return done, failed


def _fetch_clips(names, cfg):
    import soundfile as sf
    from remotezip import RemoteZip
    from scipy.signal import resample_poly
    done, failed = 0, []
    with _retry(lambda: RemoteZip(AQA_AUDIO_ZIP)) as z:
        for fn in names:
            path = os.path.join(cfg.out_dir, "audio", fn)
            if os.path.exists(path):
                done += 1
                continue
            try:
                wav, sr = sf.read(io.BytesIO(_retry(lambda: z.read(f"audio_files/{fn}"))), dtype="float32", always_2d=True)
                wav = wav.mean(axis=1)
                if sr != cfg.sample_rate:
                    g = math.gcd(sr, cfg.sample_rate)
                    wav = resample_poly(wav, cfg.sample_rate // g, sr // g)
                wav = np.clip(wav, -1.0, 1.0)
                sf.write(path + ".part", wav, cfg.sample_rate, subtype="PCM_16", format="WAV")
                os.replace(path + ".part", path)
                done += 1
            except Exception as e:
                failed.append((fn, repr(e)))
    return done, failed


def _parallel(fn, items, cfg, label):
    parts = _chunks(items, cfg.workers) if items else []
    done, failed = 0, []
    with cf.ThreadPoolExecutor(len(parts) or 1) as ex:
        for d, f in ex.map(lambda p: fn(p, cfg), parts):
            done, failed = done + d, failed + f
    print(f"{label}: {done}/{len(items)} ok, {len(failed)} failed")
    return failed


def _thumb_b64(path, side=150):
    from PIL import Image
    im = Image.open(path)
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def _captions():
    import requests
    out = {}
    for s in ("development", "validation", "evaluation"):
        d = pd.read_csv(io.StringIO(requests.get(CAPS_URL.format(split=s), timeout=120).text))
        for r in d.itertuples():
            out[r.file_name] = [r.caption_1, r.caption_2]
    return out


def write_audit_pages(cfg):
    """One self-contained HTML page per audited split: question, answer, photos, clip captions."""
    caps = _captions()
    for split in cfg.audit_splits:
        audit = pd.read_csv(os.path.join(cfg.bench_dir, f"audit_{split}.csv"))
        rows = []
        for r in audit.itertuples():
            targets = {tuple(t) for t in json.loads(r.targets)}
            photos = []
            for k, iid in enumerate(r.images.split()):
                p = os.path.join(cfg.out_dir, "images", f"{iid}.jpg")
                border = "4px solid #d33" if ("img", k) in targets else "1px solid #999"
                img = f'<img src="data:image/jpeg;base64,{_thumb_b64(p)}">' if os.path.exists(p) else "missing"
                photos.append(f'<figure style="border:{border}">{img}<figcaption>photo {k + 1}</figcaption></figure>')
            segs = []
            for j, fn in enumerate(r.segments.split(" | ")):
                mark = "<b>&#9654; </b>" if ("aud", j) in targets else ""
                text = " / ".join(map(str, caps.get(fn, ["(no caption)"])))
                segs.append(f"<li>{mark}{j * 30 // 60}:{j * 30 % 60:02d}–{(j + 1) * 30 // 60}:{(j + 1) * 30 % 60:02d} · {html.escape(text)}</li>")
            rows.append(f"""<section><h3>{html.escape(r.session_id)} · turn {r.turn} · {r.type}</h3>
<p class=q>{html.escape(str(r.question))}</p><p>Answer: <b>{html.escape(str(r.answer))}</b> · targets {html.escape(r.targets)}</p>
<div class=photos>{''.join(photos)}</div><ol start=0>{''.join(segs)}</ol></section>""")
        page = f"""<!doctype html><meta charset=utf-8><title>Audit {split}</title>
<style>body{{font:14px system-ui;max-width:960px;margin:24px auto;padding:0 16px}}section{{border-bottom:1px solid #ccc;padding:12px 0}}
.photos{{display:flex;gap:8px;flex-wrap:wrap}}figure{{margin:0;padding:4px}}figcaption{{text-align:center}}.q{{font-size:16px}}
ol{{font-size:12px;color:#444}}</style>
<h1>Audit · {split}</h1><p>Red border = photo the question needs. &#9654; = audio segment it needs (captions shown instead of audio).
Mark each row ok (y/n) in audit_{split}.csv.</p>{''.join(rows)}"""
        with open(os.path.join(cfg.out_dir, f"audit_{split}.html"), "w") as f:
            f.write(page)
        print("wrote", f"audit_{split}.html")


def _plain(name):
    """Name with accents and punctuation dropped, for matching CSV names to archive names."""
    import unicodedata
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum())


def fetch_missing(failures_path, out_dir, pause=1.5):
    """Second pass for what fetch_all could not get: one connection, a pause between files,
    longer backoff, and accent-insensitive matching of clip names. Writes to out_dir with the
    manifest's own file names, so later notebooks just look in both folders."""
    import soundfile as sf
    from PIL import Image
    from remotezip import RemoteZip
    from scipy.signal import resample_poly
    cfg = FetchConfig(out_dir=out_dir)
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "audio"), exist_ok=True)
    failed = json.load(open(failures_path))
    still = {"images": [], "clips": []}

    with _retry(lambda: RemoteZip(GQA_IMAGES_ZIP), tries=10) as z:
        for iid, _ in failed["images"]:
            path = os.path.join(out_dir, "images", f"{iid}.jpg")
            if os.path.exists(path):
                continue
            try:
                im = Image.open(io.BytesIO(_retry(lambda: z.read(f"images/{iid}.jpg"), tries=10))).convert("RGB")
                im.thumbnail((cfg.max_side, cfg.max_side))
                im.save(path, "JPEG", quality=90)
            except Exception as e:
                still["images"].append((iid, repr(e)))
            time.sleep(pause)

    with _retry(lambda: RemoteZip(AQA_AUDIO_ZIP), tries=10) as z:
        by_plain = {_plain(os.path.basename(n)): n for n in z.namelist() if n.endswith(".wav")}
        for fn, _ in failed["clips"]:
            path = os.path.join(out_dir, "audio", fn)
            member = by_plain.get(_plain(fn))
            if member is None:
                still["clips"].append((fn, "no accent-insensitive match in the archive"))
                continue
            try:
                wav, sr = sf.read(io.BytesIO(_retry(lambda: z.read(member), tries=10)), dtype="float32", always_2d=True)
                wav = wav.mean(axis=1)
                if sr != cfg.sample_rate:
                    g = math.gcd(sr, cfg.sample_rate)
                    wav = resample_poly(wav, cfg.sample_rate // g, sr // g)
                sf.write(path, np.clip(wav, -1.0, 1.0), cfg.sample_rate, subtype="PCM_16", format="WAV")
                print(f"clip {fn!r} found as {member!r}")
            except Exception as e:
                still["clips"].append((fn, repr(e)))

    json.dump(still, open(os.path.join(out_dir, "patch_failures.json"), "w"), indent=2)
    n_img, n_clip = len(failed["images"]), len(failed["clips"])
    print(f"patched photos {n_img - len(still['images'])}/{n_img}, clips {n_clip - len(still['clips'])}/{n_clip}")
    return still


def fetch_all(cfg):
    os.makedirs(os.path.join(cfg.out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(cfg.out_dir, "audio"), exist_ok=True)
    images = pd.read_csv(os.path.join(cfg.bench_dir, "manifest_images.csv"), dtype=str)["image_id"].tolist()
    clips = pd.read_csv(os.path.join(cfg.bench_dir, "manifest_clips.csv"), dtype=str)["file_name"].tolist()
    print(f"{len(images)} photos, {len(clips)} clips to fetch")
    failed = {"images": _parallel(_fetch_images, images, cfg, "photos"),
              "clips": _parallel(_fetch_clips, clips, cfg, "clips")}
    json.dump(failed, open(os.path.join(cfg.out_dir, "fetch_failures.json"), "w"), indent=2)
    write_audit_pages(cfg)
    return failed
