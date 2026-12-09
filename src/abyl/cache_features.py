"""Phase 1c: run every frozen encoder once and cache its output (GPU, ~20-30 min on a T4).

After this notebook no heavy encoder runs again: training and evaluation read
these arrays. Everything is fp16 .npy written through memmaps, in fixed order
(the *_ids.txt files), and resumable via a progress file.

Per photo:   siglip   196 x 768   (SigLIP-base-patch16-224, last hidden state)
             mnv3     1024        (MobileNetV3-small pooled feature, the image preview)
Per clip:    whisper  375 x 512   (Whisper-base encoder on the clip padded to 30 s, 4x mean-pooled in time)
             whisper_len          (pooled frames that cover real audio, the rest is padding)
             effat    384         (EfficientAT mn04_as pooled feature, audio preview candidate A)
             effat_logits 527     (its AudioSet logits, part of candidate A)
             logmel   160         (mean + std of Whisper's 80 log-mel bins, audio preview candidate B, ~free)

Also writes costs.json: FLOPs and T4 batch-1 latency of each encoder, for the
efficiency tables and the "preview < 10% of encoder" rule.
"""
import json
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

SIGLIP = "google/siglip-base-patch16-224"
WHISPER = "openai/whisper-base"
MNV3 = "mobilenetv3_small_100.lamb_in1k"
EFFAT_REPO = "https://github.com/fschmid56/EfficientAT"
EFFAT_COMMIT = "a425fdce92572e602a1d5634799bd9f1f2efa806"
EFFAT_NAME, EFFAT_WIDTH = "mn04_as", 0.4

SR = 16000
CLIP_SECONDS = 30
POOL = 4  # Whisper's 1500 frames per 30 s -> 375


@dataclass
class CacheConfig:
    bench_dir: str = "/kaggle/input/abyl-benchmark"
    media_dirs: tuple = ("/kaggle/input/abyl-media",)  # searched in order (main fetch, then patch)
    out_dir: str = "/kaggle/working/features"
    work_dir: str = "/tmp/abyl_work"
    device: str = "cuda"
    image_batch: int = 64
    clip_batch: int = 16
    num_workers: int = 4
    limit: int = 0  # >0: only the first `limit` photos and clips (local CPU test)


# --- storage --------------------------------------------------------------

class Store:
    """Fixed-shape fp16 arrays on disk plus a progress counter, so a cut-off run resumes."""

    def __init__(self, out_dir, name, n, shape, dtype=np.float16):
        self.path = os.path.join(out_dir, f"{name}.npy")
        self.progress = os.path.join(out_dir, f"{name}.done")
        mode = "r+" if os.path.exists(self.path) else "w+"
        self.arr = np.lib.format.open_memmap(self.path, mode=mode, dtype=dtype, shape=(n,) + tuple(shape))
        self.done = int(open(self.progress).read()) if os.path.exists(self.progress) else 0

    def write(self, start, values):
        self.arr[start:start + len(values)] = values

    def commit(self, upto):
        self.arr.flush()
        with open(self.progress, "w") as f:
            f.write(str(upto))
        self.done = upto


# --- models ---------------------------------------------------------------

def load_effat(work_dir, device):
    repo = os.path.join(work_dir, "EfficientAT")
    if not os.path.exists(repo):
        os.system(f"git clone -q {EFFAT_REPO} {repo} && cd {repo} && git checkout -q {EFFAT_COMMIT}")
    sys.path.insert(0, repo)
    cwd = os.getcwd()
    os.chdir(repo)  # EfficientAT reads metadata/ and resources/ relative to its own folder
    try:
        from models.mn.model import get_model as get_mn
        from models.preprocess import AugmentMelSTFT
        model = get_mn(width_mult=EFFAT_WIDTH, pretrained_name=EFFAT_NAME).to(device).eval()
        mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320).to(device).eval()
    finally:
        os.chdir(cwd)
    return model, mel


def load_models(device):
    import timm
    from transformers import SiglipImageProcessor, SiglipVisionModel, WhisperFeatureExtractor, WhisperModel
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    siglip = SiglipVisionModel.from_pretrained(SIGLIP, torch_dtype=dtype).to(device).eval()
    siglip_proc = SiglipImageProcessor.from_pretrained(SIGLIP)
    mnv3 = timm.create_model(MNV3, pretrained=True, num_classes=0).to(device, dtype).eval()
    mnv3_tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=mnv3))
    whisper = WhisperModel.from_pretrained(WHISPER, torch_dtype=dtype).encoder.to(device).eval()
    whisper_fe = WhisperFeatureExtractor.from_pretrained(WHISPER)
    return {"siglip": siglip, "siglip_proc": siglip_proc, "mnv3": mnv3, "mnv3_tf": mnv3_tf,
            "whisper": whisper, "whisper_fe": whisper_fe, "dtype": dtype}


def media_path(media_dirs, kind, name):
    """First folder that has the file; None if no folder does."""
    for d in media_dirs:
        p = os.path.join(d, kind, name)
        if os.path.exists(p):
            return p
    return None


# --- photos ---------------------------------------------------------------

class PhotoSet(torch.utils.data.Dataset):
    def __init__(self, ids, media_dirs, siglip_proc, mnv3_tf):
        self.ids, self.media_dirs, self.proc, self.tf = ids, media_dirs, siglip_proc, mnv3_tf

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        from PIL import Image
        im = Image.open(media_path(self.media_dirs, "images", f"{self.ids[i]}.jpg")).convert("RGB")
        return self.proc(images=im, return_tensors="pt")["pixel_values"][0], self.tf(im)


@torch.no_grad()
def cache_photos(cfg, M, ids):
    n = len(ids)
    sig = Store(cfg.out_dir, "images_siglip", n, (196, 768))
    d_prev = M["mnv3"](torch.zeros(1, 3, 224, 224, device=cfg.device, dtype=M["dtype"])).shape[-1]  # 1024, not num_features (576)
    prev = Store(cfg.out_dir, "images_mnv3", n, (d_prev,))
    start = min(sig.done, prev.done)
    if start >= n:
        print("photos: already cached")
        return
    ds = PhotoSet(ids[start:], cfg.media_dirs, M["siglip_proc"], M["mnv3_tf"])
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.image_batch, num_workers=cfg.num_workers)
    pos, t0 = start, time.time()
    for px_sig, px_mnv3 in dl:
        h = M["siglip"](pixel_values=px_sig.to(cfg.device, M["dtype"])).last_hidden_state
        p = M["mnv3"](px_mnv3.to(cfg.device, M["dtype"]))
        sig.write(pos, h.float().cpu().numpy().astype(np.float16))
        prev.write(pos, p.float().cpu().numpy().astype(np.float16))
        pos += len(px_sig)
        sig.commit(pos)
        prev.commit(pos)
        if (pos - start) % (cfg.image_batch * 20) == 0:
            print(f"photos {pos}/{n}  {(pos - start) / (time.time() - t0):.0f}/s")
    print(f"photos done: {n}")


# --- clips ----------------------------------------------------------------

def read_clip(media_dirs, fn):
    import soundfile as sf
    wav, sr = sf.read(media_path(media_dirs, "audio", fn), dtype="float32")
    assert sr == SR, (fn, sr)
    return wav[: SR * CLIP_SECONDS]


@torch.no_grad()
def cache_clips(cfg, M, effat, names):
    import torchaudio
    n = len(names)
    frames = 1500 // POOL
    wh = Store(cfg.out_dir, "clips_whisper", n, (frames, 512))
    wl = Store(cfg.out_dir, "clips_whisper_len", n, (), dtype=np.int16)
    lm = Store(cfg.out_dir, "clips_logmel", n, (160,))
    ef = Store(cfg.out_dir, "clips_effat", n, (384,))
    el = Store(cfg.out_dir, "clips_effat_logits", n, (527,))
    stores = [wh, wl, lm, ef, el]
    start = min(s.done for s in stores)
    if start >= n:
        print("clips: already cached")
        return
    eff_model, eff_mel = effat
    t0 = time.time()
    for b in range(start, n, cfg.clip_batch):
        batch = names[b:b + cfg.clip_batch]
        wavs = [read_clip(cfg.media_dirs, fn) for fn in batch]
        feats = M["whisper_fe"](wavs, sampling_rate=SR, return_tensors="pt").input_features  # (B, 80, 3000), padded to 30 s
        h = M["whisper"](feats.to(cfg.device, M["dtype"])).last_hidden_state  # (B, 1500, 512)
        h = h.float().reshape(len(batch), frames, POOL, 512).mean(2)
        valid_mel = [min(3000, math.ceil(len(w) / 160)) for w in wavs]  # 10 ms hop
        logmel = []
        for k, v in enumerate(valid_mel):
            x = feats[k, :, :v]
            logmel.append(torch.cat([x.mean(1), x.std(1)]).numpy())
        eff_f, eff_l = [], []
        for w in wavs:
            x = torchaudio.functional.resample(torch.from_numpy(w).to(cfg.device), SR, 32000)
            logits, feat = eff_model(eff_mel(x[None]).unsqueeze(1))
            eff_f.append(feat[0].float().cpu().numpy())
            eff_l.append(logits[0].float().cpu().numpy())
        wh.write(b, h.cpu().numpy().astype(np.float16))
        wl.write(b, np.array([math.ceil(v / 2 / POOL) for v in valid_mel], dtype=np.int16))  # 2 mel frames per encoder frame
        lm.write(b, np.stack(logmel).astype(np.float16))
        ef.write(b, np.stack(eff_f).astype(np.float16))
        el.write(b, np.stack(eff_l).astype(np.float16))
        upto = b + len(batch)
        for s in stores:
            s.commit(upto)
        if (upto - start) % (cfg.clip_batch * 20) == 0 or upto == n:
            print(f"clips {upto}/{n}  {(upto - start) / (time.time() - t0):.1f}/s")
    print(f"clips done: {n}")


# --- costs ----------------------------------------------------------------

def measure_costs(cfg, M, effat):
    """FLOPs per input and batch-1 latency, for the efficiency tables."""
    from torch.utils.flop_counter import FlopCounterMode
    dev, dt = cfg.device, M["dtype"]
    eff_model, eff_mel = effat
    wav30 = torch.zeros(SR * CLIP_SECONDS, device=dev)
    feats30 = M["whisper_fe"]([np.zeros(SR * CLIP_SECONDS, np.float32)], sampling_rate=SR, return_tensors="pt").input_features
    runs = {
        "siglip_image": lambda: M["siglip"](pixel_values=torch.zeros(1, 3, 224, 224, device=dev, dtype=dt)),
        "mnv3_image_preview": lambda: M["mnv3"](torch.zeros(1, 3, 224, 224, device=dev, dtype=dt)),
        "whisper_30s_segment": lambda: M["whisper"](feats30.to(dev, dt)),
        "effat_30s_preview": lambda: eff_model(eff_mel(torchaudio_resample(wav30)[None]).unsqueeze(1)),
    }
    costs = {}
    with torch.no_grad():
        for name, fn in runs.items():
            with FlopCounterMode(display=False) as fc:
                fn()
            for _ in range(3):
                fn()
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            t = time.time()
            reps = 20
            for _ in range(reps):
                fn()
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            costs[name] = {"gflops": round(fc.get_total_flops() / 1e9, 3), "ms_batch1": round((time.time() - t) / reps * 1000, 2)}
    costs["preview_share"] = {
        "image": round(costs["mnv3_image_preview"]["gflops"] / costs["siglip_image"]["gflops"], 4),
        "audio": round(costs["effat_30s_preview"]["gflops"] / costs["whisper_30s_segment"]["gflops"], 4),
    }
    costs["device"] = torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu"
    json.dump(costs, open(os.path.join(cfg.out_dir, "costs.json"), "w"), indent=2)
    print(json.dumps(costs, indent=2))
    return costs


def torchaudio_resample(x):
    import torchaudio
    return torchaudio.functional.resample(x, SR, 32000)


def cache_all(cfg):
    os.makedirs(cfg.out_dir, exist_ok=True)
    os.makedirs(cfg.work_dir, exist_ok=True)
    ids = pd.read_csv(os.path.join(cfg.bench_dir, "manifest_images.csv"), dtype=str)["image_id"].tolist()
    names = pd.read_csv(os.path.join(cfg.bench_dir, "manifest_clips.csv"), dtype=str)["file_name"].tolist()
    missing_i = [i for i in ids if media_path(cfg.media_dirs, "images", f"{i}.jpg") is None]
    missing_c = [c for c in names if media_path(cfg.media_dirs, "audio", c) is None]
    print(f"missing media: {len(missing_i)} photos, {len(missing_c)} clips", missing_i[:5], missing_c[:5])
    ids = [i for i in ids if i not in set(missing_i)]
    names = [c for c in names if c not in set(missing_c)]
    if cfg.limit:
        ids, names = ids[: cfg.limit], names[: cfg.limit]
    for fname, items in (("images_ids.txt", ids), ("clips_ids.txt", names)):
        path = os.path.join(cfg.out_dir, fname)
        if os.path.exists(path):
            assert open(path).read().split("\n") == items, f"{fname} changed since the last run; delete {cfg.out_dir} to restart"
        else:
            open(path, "w").write("\n".join(items))
    print(f"{len(ids)} photos, {len(names)} clips")
    M = load_models(cfg.device)
    effat = load_effat(cfg.work_dir, cfg.device)
    costs = measure_costs(cfg, M, effat)
    cache_photos(cfg, M, ids)
    cache_clips(cfg, M, effat, names)
    return costs
