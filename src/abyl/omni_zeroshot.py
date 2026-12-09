"""Gate 0 for the Qwen2.5-Omni-3B backbone: does it use our photos and recordings out of the box?

Each focus question of val is asked alone (no earlier turns) under these settings:
  blind      no attachments
  need_448   only the files the question needs, photos at up to 448 px (<= 256 tokens)
  need_224   the same, photos at 224 px (64 tokens)    -> budget k64
  need_112   the same, photos at 112 px (16 tokens)    -> budget k16
Audio is always the full 30 s segment at Omni's native rate. Files keep their names from the session
("Photo 2", "Part 3 (1:00-1:30)") so questions that name them still make sense.

Pass: need_448 beats blind by >= 10 points on photo questions and >= 5 on audio questions. If even a
pretrained multimodal model can't gain that much, the problem is in the benchmark, not the backbone.
"""
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch
from PIL import Image

from data import SYSTEM, mmss, normalize_answer, read_sessions

MODEL = "Qwen/Qwen2.5-Omni-3B"
SR = 16000
SEG = 30
POLICIES = {"blind": None, "need_448": 448, "need_224": 224, "need_112": 112}


@dataclass
class ZeroShotConfig:
    bench_dir: str
    media_dirs: tuple
    out_dir: str
    device: str = "cuda"
    limit: int = 500         # focus questions to ask (first N of val)
    max_new: int = 12


def media_path(media_dirs, kind, name):
    for d in media_dirs:
        p = os.path.join(d, kind, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{kind}/{name}")


def load_model(device):
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    dtype = torch.float16 if device.startswith("cuda") else torch.bfloat16
    try:
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(MODEL, dtype=dtype, device_map=device)
    except TypeError:  # older transformers
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(MODEL, torch_dtype=dtype, device_map=device)
    if hasattr(model, "disable_talker"):
        model.disable_talker()  # we only need text out; drops the speech generator
    return model.thinker.eval(), Qwen2_5OmniProcessor.from_pretrained(MODEL)


def build_inputs(proc, cfg, session, turn, side):
    """Chat with only the needed attachments (side=None: none), photos resized to side x side."""
    content, images, audios = [], [], []
    if side:
        for kind, idx in turn["targets"]:
            if kind == "img":
                img = Image.open(media_path(cfg.media_dirs, "images", f"{session['images'][idx]}.jpg")).convert("RGB")
                images.append(img.resize((side, side), Image.BICUBIC))
                content += [{"type": "text", "text": f"Photo {idx + 1}:"}, {"type": "image", "image": images[-1]}]
            else:
                wav, sr = sf.read(media_path(cfg.media_dirs, "audio", session["segments"][idx]), dtype="float32")
                assert sr == SR, sr
                audios.append(wav[: SR * SEG])
                content += [{"type": "text", "text": f"Recording part {idx + 1} ({mmss(idx * SEG)}-{mmss((idx + 1) * SEG)}):"},
                            {"type": "audio", "audio": audios[-1]}]
    content.append({"type": "text", "text": turn["question"]})
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    kw = dict(text=[text], return_tensors="pt", padding=True)
    if images:
        kw["images"] = images
    if audios:
        kw["audio"], kw["sampling_rate"] = audios, SR
    try:
        return proc(**kw)
    except TypeError:  # older processors call it `audios`
        if "audio" in kw:
            kw["audios"] = kw.pop("audio")
        return proc(**kw)


@torch.no_grad()
def ask(model, proc, cfg, session, turn, side):
    inputs = build_inputs(proc, cfg, session, turn, side).to(model.device)
    for k, v in inputs.items():
        if torch.is_floating_point(v):
            inputs[k] = v.to(model.dtype)
    out = model.generate(**inputs, max_new_tokens=cfg.max_new, do_sample=False)
    n_in = inputs["input_ids"].shape[1]
    return proc.batch_decode(out[:, n_in:], skip_special_tokens=True)[0].strip(), n_in


def run(cfg):
    os.makedirs(cfg.out_dir, exist_ok=True)
    sessions = read_sessions(os.path.join(cfg.bench_dir, "sessions_val.jsonl"))
    qs = [(s, t) for s in sessions for t in s["turns"] if t["focus"]][: cfg.limit]
    t0 = time.time()
    model, proc = load_model(cfg.device)
    print(f"loaded in {time.time() - t0:.0f} s")
    if cfg.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    res, rows = {}, []
    for name, side in POLICIES.items():
        t1, hits, by_type, n_tok = time.time(), [], {}, []
        for i, (s, t) in enumerate(qs):
            pred, n_in = ask(model, proc, cfg, s, t, side)
            gold = normalize_answer(t["answer"])
            ok = normalize_answer(pred) == gold
            hits.append(ok)
            n_tok.append(n_in)
            by_type.setdefault(t["type"], []).append(ok)
            rows.append({"policy": name, "session": s["session_id"], "turn": t["turn"], "type": t["type"],
                         "question": t["question"], "gold": t["answer"], "pred": pred, "ok": ok})
            if i < 3:
                print(f"  [{name}] {t['question']!r} gold={t['answer']!r} pred={pred!r}")
        res[name] = {"acc": round(float(np.mean(hits)), 4), "n": len(hits),
                     "by_type": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_type.items())},
                     "mean_input_tokens": round(float(np.mean(n_tok)), 1),
                     "sec_per_q": round((time.time() - t1) / len(qs), 3)}
        r = res[name]
        print(f"{name:10s} acc {r['acc']:.3f}  " + "  ".join(f"{k}={v:.2f}" for k, v in r["by_type"].items())
              + f"  tokens {r['mean_input_tokens']}  {r['sec_per_q']} s/q", flush=True)
    b, n = res["blind"]["by_type"], res["need_448"]["by_type"]
    photo = [k for k in ("image_named", "image_ambiguous") if k in b]
    gain_photo = float(np.mean([n[k] - b[k] for k in photo])) if photo else 0.0
    gain_audio = n.get("audio_segment", 0) - b.get("audio_segment", 0)
    summary = {"model": MODEL, "results": res, "gain_photo": round(gain_photo, 4), "gain_audio": round(gain_audio, 4),
               "gate0_pass": gain_photo >= 0.10 and gain_audio >= 0.05,
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cfg.device.startswith("cuda") else None,
               "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(summary, open(os.path.join(cfg.out_dir, "zeroshot.json"), "w"), indent=2)
    with open(os.path.join(cfg.out_dir, "answers.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return summary
