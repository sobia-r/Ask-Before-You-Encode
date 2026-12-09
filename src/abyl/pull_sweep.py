"""Phase 3b: accuracy-vs-cost sweep of the trained ask-then-look model, plus the encode-everything baselines.

The 03a analysis showed the trained model picks the right file when it asks (named photos 100%, ambiguous 80%),
but asks too rarely and almost always at @16. Both are decisions we can steer at inference without retraining,
so for each val question we record everything needed to score any policy offline:

  p_look        probability that the first answer token starts the `LOOK:` request
  blind         the answer with the request banned (no files)
  files         the files the model asks for when its reply is forced to start with `LOOK:`
  ans@16/64/256 the answer after getting those files at each photo size (audio-only: one answer)
  gold@256      the answer given the needed files at @256 (separates file choice from answering)
  all@448/224   untrained Omni with every attached file encoded (today's practice; the cost reference)

A policy "ask if p_look >= tau, at size b" is then scored from these rows for any tau and b, for free.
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
from omni_zeroshot import SEG, SR, load_model, media_path
from pull_omni import SIDE, SYSTEM_PULL, first_user, media_turn, parse_request, preview_tags, to_device


@dataclass
class SweepConfig:
    bench_dir: str
    feat_dir: str
    adapter_dir: str
    media_dirs: tuple
    out_dir: str
    device: str = "cuda"
    val_limit: int = 500
    max_new: int = 24
    work_dir: str = "/tmp/abyl_work"   # where preview_tags clones EfficientAT for its label names


def chat_inputs(proc, msgs, images, audios, prefix=""):
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + prefix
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
def gen(model, proc, msgs, images=(), audios=(), prefix="", max_new=24, bad=None):
    inputs = to_device(chat_inputs(proc, msgs, list(images), list(audios), prefix), model)
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, bad_words_ids=bad)
    return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


@torch.no_grad()
def first_token_probs(model, proc, msgs):
    inputs = to_device(chat_inputs(proc, msgs, [], []), model)
    return torch.softmax(model(**inputs).logits[0, -1].float(), -1)


def all_files_msgs(cfg, session, question, side):
    """Every attached photo (side x side) and every recording part, then the question: encode-everything."""
    content, images, audios = [], [], []
    for k, iid in enumerate(session["images"]):
        img = Image.open(media_path(cfg.media_dirs, "images", f"{iid}.jpg")).convert("RGB")
        images.append(img.resize((side, side), Image.BICUBIC))
        content += [{"type": "text", "text": f"Photo {k + 1}:"}, {"type": "image", "image": images[-1]}]
    for j, cid in enumerate(session["segments"]):
        wav, _ = sf.read(media_path(cfg.media_dirs, "audio", cid), dtype="float32")
        audios.append(wav[: SR * SEG])
        content += [{"type": "text", "text": f"Recording part {j + 1} ({mmss(j * SEG)}-{mmss((j + 1) * SEG)}):"},
                    {"type": "audio", "audio": audios[-1]}]
    content.append({"type": "text", "text": question})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}], images, audios


def answer_with(cfg, model, proc, msgs, request_text, session, budget, targets):
    content, images, audios = media_turn(cfg, session, budget, targets)
    m = msgs + [{"role": "assistant", "content": [{"type": "text", "text": request_text}]},
                {"role": "user", "content": content}]
    return gen(model, proc, m, images, audios, max_new=cfg.max_new)


def sweep_question(cfg, model, proc, look_id, session, turn, tags):
    q, gold = turn["question"], turn["answer"]
    ok = lambda p: normalize_answer(p) == normalize_answer(gold)
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PULL}]},
            {"role": "user", "content": [{"type": "text", "text": first_user(session, q, tags)}]}]
    row = {"session": session["session_id"], "turn": turn["turn"], "type": turn["type"], "question": q, "gold": gold,
           "targets": turn["targets"], "n_img": len(session["images"]), "n_aud": len(session["segments"])}
    row["p_look"] = round(first_token_probs(model, proc, msgs)[look_id].item(), 4)
    blind = gen(model, proc, msgs, max_new=cfg.max_new, bad=[[look_id]])
    row["blind"] = {"pred": blind, "ok": ok(blind)}
    req = "LOOK:" + gen(model, proc, msgs, prefix="LOOK:", max_new=24)
    parsed = parse_request(req, session)
    files = parsed[1] if parsed else []
    row["request"], row["files"] = req, files
    has_img = any(k == "img" for k, _ in files)
    row["ans"] = {}
    for b in ((16, 64, 256) if has_img else (64,)) if files else ():
        p = answer_with(cfg, model, proc, msgs, req, session, b, files)
        row["ans"][str(b)] = {"pred": p, "ok": ok(p)}
    if turn["targets"]:
        gt = [tuple(t) for t in turn["targets"]]
        if set(gt) == set(map(tuple, files)) and "256" in row["ans"]:
            row["gold256"] = row["ans"]["256"]
        elif set(gt) == set(map(tuple, files)) and "64" in row["ans"] and not has_img:
            row["gold256"] = row["ans"]["64"]
        else:
            gold_req = "LOOK: " + ", ".join(f"photo {i + 1} @256" if k == "img" else f"part {i + 1}" for k, i in gt)
            p = answer_with(cfg, model, proc, msgs, gold_req, session, 256, gt)
            row["gold256"] = {"pred": p, "ok": ok(p)}
    return row


def encode_all(cfg, model, proc, session, turn, side):
    m, images, audios = all_files_msgs(cfg, session, turn["question"], side)
    try:
        p = gen(model, proc, m, images, audios, max_new=cfg.max_new)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"pred": None, "ok": False, "oom": True}
    return {"pred": p, "ok": normalize_answer(p) == normalize_answer(turn["answer"])}


def run(cfg):
    from peft import PeftModel
    os.makedirs(cfg.out_dir, exist_ok=True)
    t0 = time.time()
    tags = preview_tags(cfg)
    val = read_sessions(os.path.join(cfg.bench_dir, "sessions_val.jsonl"))
    qs = [(s, t) for s in val for t in s["turns"] if t["focus"]][: cfg.val_limit]
    thinker, proc = load_model(cfg.device)
    model = PeftModel.from_pretrained(thinker, cfg.adapter_dir).eval()
    look_id = proc.tokenizer.encode("LOOK:", add_special_tokens=False)[0]
    print(f"loaded in {time.time() - t0:.0f} s, {len(qs)} questions, LOOK token {look_id!r} = "
          f"{proc.tokenizer.decode([look_id])!r}", flush=True)
    path = os.path.join(cfg.out_dir, "sweep_rows.jsonl")
    with open(path, "w") as f:
        for i, (s, t) in enumerate(qs):
            try:
                row = sweep_question(cfg, model, proc, look_id, s, t, tags)
                with model.disable_adapter():
                    row["all448"] = encode_all(cfg, model, proc, s, t, 448)
                    row["all224"] = encode_all(cfg, model, proc, s, t, 224)
            except Exception as e:  # one bad question must not lose the rest
                row = {"session": s["session_id"], "turn": t["turn"], "type": t["type"], "error": repr(e)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i < 3 or (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(qs)}  {(time.time() - t0) / 60:.1f} min  {json.dumps(row)[:400]}", flush=True)
    summary = {"questions": len(qs), "minutes": round((time.time() - t0) / 60, 1),
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cfg.device.startswith("cuda") else None}
    json.dump(summary, open(os.path.join(cfg.out_dir, "sweep_summary.json"), "w"), indent=2)
    print(json.dumps(summary))
    return summary
