"""Phase 2: train the budget-randomized push model (GPU T4, ~1.5-3 h per seed).

Every slot gets a random budget K in {0, 8, 16, 32, 64} per training session
(0 = preview only), so one model is valid for any configuration. All push-style
baselines (Push-64, Push-small, keyword router, one-shot budgeter) and the oracle
labelling are inference-time policies on this one model.

T4 recipe: Qwen weights in fp16 (frozen), LoRA + new modules in fp32, fp16 autocast
with a GradScaler, gradient checkpointing, checkpoint every `save_every` steps.
"""
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from data import FeatureBank, SessionEncoder, collate, normalize_answer, read_sessions
from model import MultimodalLM, matryoshka_k

LLM = "Qwen/Qwen2.5-1.5B-Instruct"


@dataclass
class TrainConfig:
    bench_dir: str = "/kaggle/input/abyl-benchmark"
    feat_dir: str = "/kaggle/input/abyl-features"
    out_dir: str = "/kaggle/working/push"
    seed: int = 0
    audio_preview: str = "effat"
    epochs: int = 2
    batch_sessions: int = 4
    grad_accum: int = 4
    lr_lora: float = 1e-4
    lr_new: float = 2e-5     # LLaVA-style: connector moves slowly once aligned (5e-4 erased alignment in v2)
    mix_single: int = 2      # single-question alignment examples added to every stage-B batch
    warmup_steps: int = 100
    lora_r: int = 16
    lora_alpha: int = 32
    max_tokens: int = 1024
    save_every: int = 300
    limit_sessions: int = 0  # >0: quick smoke run
    val_limit: int = 0       # >0: evaluate on the first N val sessions only
    max_minutes: float = 0   # >0: stop training cleanly after this many minutes
    device: str = "cuda"     # "cpu" only for a free smoke test on Kaggle CPU
    align_steps: int = 1200  # stage A: connector-only alignment on single questions (0 = skip)
    align_batch: int = 8
    lr_align: float = 2e-4
    align_warmup: int = 100
    probe_every: int = 100   # log the media gain every N steps
    init_from: str = ""      # trainable weights to start from, e.g. a saved aligned.pt (then set align_steps=0)


def build_model(cfg, bank, device):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LLM)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    try:  # transformers >= 5 renamed torch_dtype to dtype
        llm = AutoModelForCausalLM.from_pretrained(LLM, dtype=dtype)
    except TypeError:
        llm = AutoModelForCausalLM.from_pretrained(LLM, torch_dtype=dtype)
    llm = llm.to(device)
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    llm.enable_input_require_grads()
    llm.config.use_cache = False
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    llm = get_peft_model(llm, lora)
    model = MultimodalLM(llm, bank.d_img_prev, bank.d_aud_prev).to(device)
    for p in model.parameters():  # trainable weights live in fp32; the frozen base stays fp16
        if p.requires_grad:
            p.data = p.data.float()
    return tok, model


def all_budgets(session, k_img, k_aud):
    b = {("img", k): k_img for k in range(len(session["images"]))}
    b.update({("aud", j): k_aud for j in range(len(session["segments"]))})
    return b


def random_budgets(session, rng):
    b = {("img", k): matryoshka_k(rng) for k in range(len(session["images"]))}
    b.update({("aud", j): matryoshka_k(rng) for j in range(len(session["segments"]))})
    return b


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except AttributeError:  # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


MEDIA_TYPES = ("image_named", "image_ambiguous", "audio_segment", "multihop")


def single_turn_examples(sessions, rng, limit=None):
    """(session-with-one-turn, budgets) pairs: the needed slots at a random K >= 8, every other slot preview-only."""
    out = []
    for s in sessions:
        for t in s["turns"]:
            if t["type"] in MEDIA_TYPES:
                one = dict(s, turns=[t])
                b = all_budgets(s, 0, 0)
                for kind, slot in t["targets"]:
                    b[(kind, slot)] = rng.choice((8, 16, 32, 64))
                out.append((one, b))
    rng.shuffle(out)
    return out[:limit] if limit else out


@torch.no_grad()
def media_gain(model, enc, bank, probe, device, use_amp):
    """Mean answer loss with the needed slots hidden (K=0) minus shown (K=64). > 0 means the model uses the media."""
    model.eval()
    losses = {}
    for name, k in (("hidden", 0), ("shown", 64)):
        vals = []
        for i in range(0, len(probe), 8):
            encoded = []
            for one, _ in probe[i:i + 8]:
                b = all_budgets(one, 0, 0)
                for kind, slot in one["turns"][0]["targets"]:
                    b[(kind, slot)] = k
                encoded.append(enc.encode(one, b))
            ids, att, lab, mm = collate(encoded, bank, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                vals.append(model(ids, att, lab, mm, enc.ph_id).loss.item())
        losses[name] = float(np.mean(vals))
    model.train()
    return round(losses["hidden"] - losses["shown"], 4), losses


def align_stage(cfg, model, enc, bank, train_s, probe, device, use_amp, rng):
    """Stage A (LLaVA-style): train only the adapters/projectors, LoRA switched off, on single questions."""
    if not cfg.align_steps:
        return []
    examples = single_turn_examples(train_s, rng, cfg.align_steps * cfg.align_batch)
    params = [p for m in model.trainable_modules() for p in m.parameters()] + [model.mm_scale]
    opt = torch.optim.AdamW(params, lr=cfg.lr_align)
    warm = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg.align_warmup))
    scaler = make_scaler(use_amp)
    log, t0 = [], time.time()
    model.train()
    with model.llm.disable_adapter():
        for step, i in enumerate(range(0, len(examples), cfg.align_batch), 1):
            ids, att, lab, mm = collate([enc.encode(o, b) for o, b in examples[i:i + cfg.align_batch]], bank, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(ids, att, lab, mm, enc.ph_id).loss
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            warm.step()
            if step % cfg.probe_every == 0 or step * cfg.align_batch >= len(examples):
                gain, l = media_gain(model, enc, bank, probe, device, use_amp)
                log.append({"align_step": step, "loss": round(loss.item(), 4), "media_gain": gain, "minutes": round((time.time() - t0) / 60, 1)})
                print(f"align {step} loss {loss.item():.3f} media gain {gain:+.3f} (hidden {l['hidden']:.3f} shown {l['shown']:.3f}) {log[-1]['minutes']} min")
    torch.save(trainable_state(model), os.path.join(cfg.out_dir, "aligned.pt"))
    return log


def trainable_state(model):
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}


@torch.no_grad()
def answer(model, tok, enc, bank, session, turn, budgets, device, max_new=12):
    if budgets is None:  # blind: no attachments at all
        session, budgets = dict(session, images=[], segments=[]), {}
    ids, _, items = enc.encode(session, budgets, last_turn=turn, with_answer=False)
    ids_t, att, _, mm = collate([(ids, [-100] * len(ids), items)], bank, device)
    emb = model.llm.get_input_embeddings()(ids_t)
    mm_emb = model.mm_embeddings(mm)
    if mm_emb is not None:
        emb[ids_t == enc.ph_id] = mm_emb.to(emb.dtype)
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        out = model.llm.generate(inputs_embeds=emb, attention_mask=att, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
    return tok.decode(out[0], skip_special_tokens=True).strip()


def evaluate(model, tok, enc, bank, sessions, device, policies):
    """Accuracy per policy and question type. policies: name -> fn(session, turn) -> budgets."""
    model.eval()
    model.llm.config.use_cache = True
    res = {}
    for name, policy in policies.items():
        hits, by_type = [], {}
        for s in sessions:
            for i, t in enumerate(s["turns"]):
                if not t["focus"]:
                    continue
                pred = answer(model, tok, enc, bank, s, i, policy(s, i), device)
                ok = normalize_answer(pred) == normalize_answer(t["answer"])
                hits.append(ok)
                by_type.setdefault(t["type"], []).append(ok)
        res[name] = {"acc": round(float(np.mean(hits)), 4), "n": len(hits),
                     "by_type": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_type.items())}}
        print(f"  {name:22s} acc {res[name]['acc']:.3f}  " + "  ".join(f"{k}={v:.2f}" for k, v in res[name]["by_type"].items()))
    model.llm.config.use_cache = False
    model.train()
    return res


def construction_policy(k):
    """Slots the question was built to need at budget k, everything else preview-only."""
    def f(s, i):
        b = all_budgets(s, 0, 0)
        for kind, slot in s["turns"][i]["targets"]:
            b[(kind, slot)] = k
        return b
    return f


def train(cfg):
    device = cfg.device
    use_amp = device.startswith("cuda")
    os.makedirs(cfg.out_dir, exist_ok=True)
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    train_s = read_sessions(os.path.join(cfg.bench_dir, "sessions_train.jsonl"))
    val_s = read_sessions(os.path.join(cfg.bench_dir, "sessions_val.jsonl"))
    if cfg.limit_sessions:
        train_s = train_s[: cfg.limit_sessions]
    if cfg.val_limit:
        val_s = val_s[: cfg.val_limit]
    bank = FeatureBank(cfg.feat_dir, cfg.audio_preview)
    bank.fit_norm(train_s)
    tok, model = build_model(cfg, bank, device)
    if cfg.init_from:
        sd = torch.load(cfg.init_from, map_location="cpu")
        names = {n for n, p in model.named_parameters() if p.requires_grad}
        unknown = set(sd) - names
        assert not unknown, f"weights not in this model: {sorted(unknown)[:5]}"
        model.load_state_dict(sd, strict=False)
        print(f"loaded {len(sd)} trainable tensors from {cfg.init_from}")
    enc = SessionEncoder(tok)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_train / 1e6:.1f}M; train sessions {len(train_s)}, val sessions {len(val_s)}")
    probe = single_turn_examples(val_s, random.Random(1), 64)
    gain, l = media_gain(model, enc, bank, probe, device, use_amp)
    print(f"media gain before training {gain:+.3f} (hidden {l['hidden']:.3f} shown {l['shown']:.3f})")
    align_log = align_stage(cfg, model, enc, bank, train_s, probe, device, use_amp, rng)
    val_after_align = None
    if cfg.align_steps:
        print("validation after alignment (connector only):")
        val_after_align = evaluate(model, tok, enc, bank, val_s, device,
                                   {"blind": lambda s, i: None, "construction_64": construction_policy(64)})
    single_pool = single_turn_examples(train_s, random.Random(cfg.seed + 7))
    single_i = 0

    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    new_p = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    opt = torch.optim.AdamW([{"params": lora_p, "lr": cfg.lr_lora}, {"params": new_p, "lr": cfg.lr_new}], weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_s) / (cfg.batch_sessions * cfg.grad_accum))
    total = steps_per_epoch * cfg.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / cfg.warmup_steps) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = make_scaler(use_amp)

    log, step, t0, stop = [], 0, time.time(), False
    model.train()
    for epoch in range(cfg.epochs):
        order = list(range(len(train_s)))
        rng.shuffle(order)
        batches = [order[i:i + cfg.batch_sessions] for i in range(0, len(order), cfg.batch_sessions)]
        running, skipped = [], 0
        for bi, b in enumerate(batches):
            encoded = []
            for idx in b:
                e = enc.encode(train_s[idx], random_budgets(train_s[idx], rng))
                if len(e[0]) <= cfg.max_tokens:
                    encoded.append(e)
            for _ in range(cfg.mix_single if single_pool else 0):  # keep practising reading the media
                one, bud = single_pool[single_i % len(single_pool)]
                single_i += 1
                encoded.append(enc.encode(one, bud))
            if not encoded:
                continue
            ids, att, lab, mm = collate(encoded, bank, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(ids, att, lab, mm, enc.ph_id).loss / cfg.grad_accum
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            running.append(loss.item() * cfg.grad_accum)
            if (bi + 1) % cfg.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % 25 == 0:
                    mins = (time.time() - t0) / 60
                    log.append({"step": step, "epoch": epoch, "loss": round(float(np.mean(running[-100:])), 4), "minutes": round(mins, 1)})
                    print(f"step {step}/{total} epoch {epoch} loss {log[-1]['loss']:.3f} {mins:.1f} min, skipped {skipped}")
                if step % cfg.probe_every == 0:
                    gain, l = media_gain(model, enc, bank, probe, device, use_amp)
                    log.append({"step": step, "epoch": epoch, "media_gain": gain, **l, "minutes": round((time.time() - t0) / 60, 1)})
                    print(f"  step {step} media gain {gain:+.3f} (hidden {l['hidden']:.3f} shown {l['shown']:.3f})")
                if step % cfg.save_every == 0:
                    torch.save(trainable_state(model), os.path.join(cfg.out_dir, "last.pt"))
                if cfg.max_minutes and (time.time() - t0) / 60 > cfg.max_minutes:
                    stop = True
                    break
        torch.save(trainable_state(model), os.path.join(cfg.out_dir, f"epoch{epoch}.pt"))
        if stop:
            print("time budget reached, stopping")
            break

    print("validation:")
    policies = {"blind": lambda s, i: None,
                "push_64": lambda s, i: all_budgets(s, 64, 64),
                "push_16": lambda s, i: all_budgets(s, 16, 16),
                "previews_only": lambda s, i: all_budgets(s, 0, 0),
                "construction_64": construction_policy(64)}
    val = evaluate(model, tok, enc, bank, val_s, device, policies)
    summary = {"config": asdict(cfg), "trainable_params_M": round(n_train / 1e6, 2), "steps": step,
               "train_minutes": round((time.time() - t0) / 60, 1), "align_log": align_log,
               "val_after_align": val_after_align, "log": log,
               "media_gain_final": media_gain(model, enc, bank, probe, device, use_amp)[0], "val": val}
    json.dump(summary, open(os.path.join(cfg.out_dir, "summary.json"), "w"), indent=2)
    return summary
