"""Phase 2b: oracle labels with Qwen2.5-Omni-3B. For each sampled train question, how cheap a view still answers it?

Views, cheapest first (only the files the question needs are attached):
  blind     no files
  k16       photos at 112 px (16 tokens each)
  k64       photos at 224 px (64 tokens)
  k256      photos at 448 px (256 tokens)
Audio is always the full 30 s segment. A question with no photo target only gets blind and k16 (the photo size
makes no difference to it), and a text-only question only gets blind.

Every view is asked, not just until the first right answer, and each answer is saved with its confidence (mean
token probability of the generated answer). The labelling rule is applied later on the saved rows, for free:
for example "cheapest view that is right and confident", so lucky blind guesses on yes/no questions don't
teach the model to skip looking.
"""
import json
import os
import random
import time
from dataclasses import dataclass

import torch

from data import normalize_answer, read_sessions
from omni_zeroshot import build_inputs, load_model

VIEWS = {"blind": None, "k16": 112, "k64": 224, "k256": 448}


@dataclass
class OracleConfig:
    bench_dir: str
    media_dirs: tuple
    out_dir: str
    device: str = "cuda"
    n_questions: int = 6000
    seed: int = 0
    max_new: int = 12
    max_minutes: float = 0   # >0: stop cleanly after this many minutes, keeping every row so far


def views_for(turn):
    kinds = {k for k, _ in turn["targets"]}
    if not kinds:
        return ["blind"]
    if "img" not in kinds:
        return ["blind", "k16"]
    return list(VIEWS)


@torch.no_grad()
def ask_scored(model, proc, cfg, session, turn, side):
    inputs = build_inputs(proc, cfg, session, turn, side).to(model.device)
    for k, v in inputs.items():
        if torch.is_floating_point(v):
            inputs[k] = v.to(model.dtype)
    out = model.generate(**inputs, max_new_tokens=cfg.max_new, do_sample=False,
                         return_dict_in_generate=True, output_scores=True)
    n_in = inputs["input_ids"].shape[1]
    new = out.sequences[0, n_in:]
    probs = [torch.softmax(s[0].float(), -1)[t].item() for s, t in zip(out.scores, new)]
    pred = proc.batch_decode(new[None], skip_special_tokens=True)[0].strip()
    return pred, n_in, (sum(probs) / len(probs) if probs else 0.0)


def sample_questions(sessions, n, seed):
    qs = [(s, t) for s in sessions for t in s["turns"] if t["focus"]]
    random.Random(seed).shuffle(qs)
    return qs[:n]


def run(cfg):
    os.makedirs(cfg.out_dir, exist_ok=True)
    qs = sample_questions(read_sessions(os.path.join(cfg.bench_dir, "sessions_train.jsonl")), cfg.n_questions, cfg.seed)
    t0 = time.time()
    model, proc = load_model(cfg.device)
    print(f"loaded in {time.time() - t0:.0f} s, {len(qs)} questions", flush=True)
    path = os.path.join(cfg.out_dir, "oracle_rows.jsonl")
    done, counts = 0, {}
    with open(path, "w") as f:
        for i, (s, t) in enumerate(qs):
            if cfg.max_minutes and (time.time() - t0) / 60 > cfg.max_minutes:
                print(f"time cap reached after {i} questions")
                break
            row = {"session": s["session_id"], "turn": t["turn"], "type": t["type"], "question": t["question"],
                   "gold": t["answer"], "targets": t["targets"], "views": {}}
            for v in views_for(t):
                pred, n_in, conf = ask_scored(model, proc, cfg, s, t, VIEWS[v])
                ok = normalize_answer(pred) == normalize_answer(t["answer"])
                row["views"][v] = {"pred": pred, "ok": ok, "conf": round(conf, 4), "tokens": n_in}
            cheapest = next((v for v in row["views"] if row["views"][v]["ok"]), "none")
            counts[cheapest] = counts.get(cheapest, 0) + 1
            f.write(json.dumps(row) + "\n")
            done += 1
            if (i + 1) % 250 == 0:
                f.flush()
                print(f"{i + 1}/{len(qs)}  {(time.time() - t0) / 60:.1f} min  cheapest-right so far {counts}", flush=True)
    summary = {"questions": done, "cheapest_right": counts, "minutes": round((time.time() - t0) / 60, 1),
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cfg.device.startswith("cuda") else None}
    json.dump(summary, open(os.path.join(cfg.out_dir, "oracle_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return summary
