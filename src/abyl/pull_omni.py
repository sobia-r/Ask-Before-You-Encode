"""Phase 3 (v1): the ask-then-look model on Qwen2.5-Omni-3B.

The model first sees only a cheap preview of every attached file, written as a few words: the top MobileNetV3
ImageNet labels of each photo and the top EfficientAT AudioSet labels of each 30 s part (both already cached in
01c, ~1% of the heavy encoders' cost). It then either answers directly or writes one request line

    LOOK: photo 2 @64, part 3

and ends its turn. Only the requested files are then encoded by Omni's own encoders (photo budget = size:
@16 -> 112 px, @64 -> 224 px, @256 -> 448 px; a recording part is its full 30 s), they come back as the next
user turn, and the model answers. Nothing that was not requested is ever encoded.

Training: LoRA on the language model only, one epoch over the oracle rows of 02b. The request it learns is the
cheapest view that answered right (see oracle_label). Evaluation on the same 500 val questions as gate 0, so the
zero-shot blind / need_* numbers are directly comparable; "prompted" is the same loop with LoRA switched off.
"""
import csv
import glob
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch
from PIL import Image

from data import SYSTEM, mmss, normalize_answer, read_sessions
from omni_zeroshot import SEG, SR, load_model, media_path

SIDE = {16: 112, 64: 224, 256: 448}
VIEW_K = {"k16": 16, "k64": 64, "k256": 256}
SYSTEM_PULL = ("You are a helpful assistant. The user attaches photos and a recording, but at first you only see a "
               "short automatic preview of each file. If you need to see or hear files to answer, reply with a single "
               "line such as `LOOK: photo 2 @64, part 3` (photo sizes @16, @64 or @256; `part N` is a recording part) "
               "and you will get those files. Otherwise answer directly. Answer with a short phrase, a number, or a letter.")
LOOK_RE = re.compile(r"^\s*LOOK:(.*)$", re.S)
EFFAT_REPO = "https://github.com/fschmid56/EfficientAT"
EFFAT_COMMIT = "a425fdce92572e602a1d5634799bd9f1f2efa806"
MNV3 = "mobilenetv3_small_100.lamb_in1k"


@dataclass
class PullConfig:
    bench_dir: str
    feat_dir: str
    oracle_path: str
    media_dirs: tuple
    out_dir: str
    device: str = "cuda"
    limit_train: int = 0     # >0: first N oracle rows only (smoke)
    val_limit: int = 500     # same questions as gate 0
    lr: float = 1e-4
    grad_accum: int = 8
    warmup: int = 50
    lora_r: int = 16
    conf_blind: float = 0.7  # a right blind answer counts only if at least this confident
    max_minutes: float = 300
    seed: int = 0
    work_dir: str = "/tmp/abyl_work"
    label_rule: str = "stable"   # v3: "stable" (plan rule); v1/v2 used "cheapest"
    two_step: bool = True        # multi-hop: ask for the recording part first, then the photo
    max_requests: int = 2        # inference: requests allowed per question
    mode: str = "pull"           # "push": the baseline trained with every file attached
    push_side: int = 224         # push: photo size (64 tokens)


# --- previews as words ----------------------------------------------------

def preview_tags(cfg, top=3):
    """{photo id: "a, b, c"} and {clip name: "x, y, z"} from the cached 01c preview features."""
    import timm
    feats = np.load(os.path.join(cfg.feat_dir, "images_mnv3.npy"), mmap_mode="r")
    img_ids = open(os.path.join(cfg.feat_dir, "images_ids.txt")).read().split("\n")
    head = timm.create_model(MNV3, pretrained=True).get_classifier()  # 1024 -> 1000, applied to the cached pre-logits
    with torch.no_grad():
        p = torch.softmax(head(torch.from_numpy(np.asarray(feats, np.float32))), -1).numpy()
    try:
        from timm.data import ImageNetInfo
        info = ImageNetInfo()
        names = [info.index_to_description(i).split(",")[0] for i in range(1000)]
    except Exception:
        names = [str(i) for i in range(1000)]
    img = {iid: ", ".join(names[j] for j in np.argsort(-p[r])[:top]) for r, iid in enumerate(img_ids)}

    logits = np.load(os.path.join(cfg.feat_dir, "clips_effat_logits.npy"), mmap_mode="r")
    clip_ids = open(os.path.join(cfg.feat_dir, "clips_ids.txt")).read().split("\n")
    repo = os.path.join(cfg.work_dir, "EfficientAT")
    if not os.path.isdir(repo):
        os.system(f"git clone -q {EFFAT_REPO} {repo} && cd {repo} && git checkout -q {EFFAT_COMMIT}")
    labels_csv = glob.glob(os.path.join(repo, "**", "class_labels_indices.csv"), recursive=True)[0]
    with open(labels_csv) as f:
        snd = [r["display_name"] for r in csv.DictReader(f)]
    aud = {c: ", ".join(snd[j] for j in np.argsort(-np.asarray(logits[r]))[:top]) for r, c in enumerate(clip_ids)}
    return img, aud


# --- labels from the oracle -----------------------------------------------

def oracle_label(row, conf_blind=0.7, rule="cheapest"):
    """(request, train_answer). request: None (answer directly) or (photo budget or None, targets).

    rule="stable" (the research plan's rule, v3): the smallest view that is right and stays right at every larger
    view; blind also has to be confident. A question no view answers stably asks for the largest view, answer not
    trained. rule="cheapest" (v1/v2): blind if right and confident, else the cheapest view that happened to be right,
    which rewards lucky guesses and makes the model ask too rarely and too small.
    """
    v = row["views"]
    if rule == "look":  # v4: look whenever the question needs a file; the size is still the stable rule's
        if not row["targets"]:
            return None, v["blind"]["ok"]
        req, ans = oracle_label(row, conf_blind=2.0, rule="stable")  # conf 2.0: blind is never chosen
        return req, ans
    if rule == "stable":
        order = [n for n in ("blind", "k16", "k64", "k256") if n in v]
        photo = any(k == "img" for k, _ in row["targets"])
        for i, name in enumerate(order):
            if all(v[n]["ok"] for n in order[i:]) and (name != "blind" or v[name]["conf"] >= conf_blind):
                if name == "blind":
                    return None, True
                return (VIEW_K[name] if photo else None, row["targets"]), True
        if len(order) == 1:
            return None, False
        return ((256 if photo else None), row["targets"]), v[order[-1]]["ok"]
    if v["blind"]["ok"] and v["blind"]["conf"] >= conf_blind:
        return None, True
    if len(v) == 1:  # text-only question: nothing to look at
        return None, v["blind"]["ok"]
    photo = any(k == "img" for k, _ in row["targets"])
    for name in ("k16", "k64", "k256"):
        if name in v and v[name]["ok"]:
            return (VIEW_K[name] if photo else None, row["targets"]), True
    return ((256 if photo else None), row["targets"]), False


def request_text(budget, targets):
    parts = [f"photo {i + 1} @{budget}" if k == "img" else f"part {i + 1}" for k, i in sorted(targets, key=lambda x: (x[0] != "img", x[1]))]
    return "LOOK: " + ", ".join(parts)


def parse_request(text, session):
    """'LOOK: photo 2 @64, part 3' -> (budget, [("img", 1), ("aud", 2)]); None if it is not a request."""
    m = LOOK_RE.match(text)
    if not m:
        return None
    targets, budgets = [], []
    for piece in m.group(1).split(","):
        p = re.search(r"photo\s*(\d+)(?:\s*@\s*(\d+))?", piece)
        a = re.search(r"(?:part|recording|segment)\s*(\d+)", piece)
        if p and 1 <= int(p.group(1)) <= len(session["images"]):
            targets.append(("img", int(p.group(1)) - 1))
            budgets.append(int(p.group(2) or 64))
        elif a and 1 <= int(a.group(1)) <= len(session["segments"]):
            targets.append(("aud", int(a.group(1)) - 1))
    budget = min(SIDE, key=lambda k: abs(k - max(budgets))) if budgets else 64
    return budget, sorted(set(targets))


# --- chat building --------------------------------------------------------

def first_user(session, question, tags):
    img_tags, aud_tags = tags
    lines = ["Attached files (previews only):"]
    for k, iid in enumerate(session["images"]):
        lines.append(f"Photo {k + 1} - preview: {img_tags.get(iid, '?')}")
    if session["segments"]:
        lines.append(f"Recording, {len(session['segments'])} parts of {SEG} seconds each:")
        for j, cid in enumerate(session["segments"]):
            lines.append(f"Part {j + 1} ({mmss(j * SEG)}-{mmss((j + 1) * SEG)}) - preview: {aud_tags.get(cid, '?')}")
    return "\n".join(lines) + "\n\n" + question


def media_turn(cfg, session, budget, targets):
    """Content of the user turn that hands over the requested files, plus the image and audio objects."""
    content, images, audios = [], [], []
    for kind, idx in targets:
        if kind == "img":
            img = Image.open(media_path(cfg.media_dirs, "images", f"{session['images'][idx]}.jpg")).convert("RGB")
            images.append(img.resize((SIDE[budget], SIDE[budget]), Image.BICUBIC))
            content += [{"type": "text", "text": f"Photo {idx + 1}:"}, {"type": "image", "image": images[-1]}]
        else:
            wav, sr = sf.read(media_path(cfg.media_dirs, "audio", session["segments"][idx]), dtype="float32")
            audios.append(wav[: SR * SEG])
            content += [{"type": "text", "text": f"Recording part {idx + 1} ({mmss(idx * SEG)}-{mmss((idx + 1) * SEG)}):"},
                        {"type": "audio", "audio": audios[-1]}]
    return content, images, audios


def process(proc, msgs, images, audios, generation):
    text = proc.apply_chat_template(msgs, add_generation_prompt=generation, tokenize=False)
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


def assistant_spans(ids, tok):
    """[start, end] token spans of every assistant reply (content + <|im_end|>)."""
    im_start, im_end = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>")
    head = tok("assistant\n", add_special_tokens=False).input_ids
    spans, i = [], 0
    while i < len(ids):
        if ids[i] == im_start and ids[i + 1:i + 1 + len(head)] == head:
            s = i + 1 + len(head)
            e = ids.index(im_end, s)
            spans.append((s, e))
            i = e
        i += 1
    return spans


def request_steps(budget, targets, two_step):
    """The requests the model is trained to write: one, or for a multi-hop question the recording part first and
    the photo second (it has to hear the sound to know which photo matters)."""
    aud = [t for t in targets if t[0] == "aud"]
    img = [t for t in targets if t[0] == "img"]
    if two_step and aud and img:
        return [(budget, aud), (budget, img)]
    return [(budget, targets)]


def all_files_turn(cfg, session, question, side):
    """push: every attached photo (side x side) and every recording part, then the question."""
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
    return content, images, audios


def training_example(cfg, proc, session, turn, row, tags):
    request, train_answer = oracle_label(row, cfg.conf_blind, cfg.label_rule)
    if cfg.mode == "push":
        content, images, audios = all_files_turn(cfg, session, turn["question"], cfg.push_side)
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]
    else:
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PULL}]},
                {"role": "user", "content": [{"type": "text", "text": first_user(session, turn["question"], tags)}]}]
        images, audios = [], []
        if request is not None:
            budget, targets = request
            for b, tg in request_steps(budget, targets, cfg.two_step):
                msgs.append({"role": "assistant", "content": [{"type": "text", "text": request_text(b, tg)}]})
                content, im, au = media_turn(cfg, session, b or 64, tg)
                msgs.append({"role": "user", "content": content})
                images, audios = images + im, audios + au
    msgs.append({"role": "assistant", "content": [{"type": "text", "text": turn["answer"]}]})
    inputs = process(proc, msgs, images, audios, generation=False)
    ids = inputs["input_ids"][0].tolist()
    labels = torch.full_like(inputs["input_ids"], -100)
    spans = assistant_spans(ids, proc.tokenizer)
    for n, (s, e) in enumerate(spans):
        if n == len(spans) - 1 and not train_answer:
            continue
        labels[0, s:e + 1] = inputs["input_ids"][0, s:e + 1]
    inputs["labels"] = labels
    return inputs, request


# --- model ----------------------------------------------------------------

def add_lora(model, r):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05,
                     target_modules=r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)")
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    return model


def to_device(inputs, model):
    inputs = inputs.to(model.device)
    for k, v in inputs.items():
        if torch.is_floating_point(v):
            inputs[k] = v.to(torch.float16 if model.device.type == "cuda" else torch.bfloat16)
    return inputs


_LOOK_LIKE = {}


def look_like_ids(tok):
    """Every vocabulary token that could begin the word LOOK ("L", "LO", "LOO", "LOOK", " LOOK", "LOOK:" ...).
    Banning only the "LOOK" token is not enough: the model can spell it "LO" + "OK"."""
    key = id(tok)
    if key not in _LOOK_LIKE:
        ids = []
        for i in range(len(tok)):
            t = tok.decode([i]).strip()  # case-sensitive: the request is always written "LOOK:"
            if t and ("LOOK".startswith(t) or t.startswith("LOOK")):
                ids.append(i)
        _LOOK_LIKE[key] = torch.tensor(ids)
    return _LOOK_LIKE[key]


class BanFirstToken:
    """Logits processor: on the first generated token, forbid every LOOK-like token (forces an answer)."""

    def __init__(self, ids, start):
        self.ids, self.start = ids, start

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == self.start:
            scores[:, self.ids.to(scores.device)] = -float("inf")
        return scores


@torch.no_grad()
def generate(model, proc, msgs, images, audios, max_new=24, bad=None):
    """bad: anything truthy forbids a LOOK request as the reply (used when an answer is required)."""
    inputs = to_device(process(proc, msgs, images, audios, generation=True), model)
    generate.last_len = inputs["input_ids"].shape[1]  # context length of the latest call (cost accounting)
    procs = [BanFirstToken(look_like_ids(proc.tokenizer), inputs["input_ids"].shape[1])] if bad else None
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, logits_processor=procs)
    return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def pull_answer(cfg, model, proc, session, turn, tags):
    """One question through the ask-then-look loop (up to cfg.max_requests requests). Returns the answer and what
    was encoded: "targets" is every file encoded, "photo_tokens" the photo tokens summed over requests.

    Each step re-reads the whole chat instead of reusing the KV cache: simpler, same answers; the cost accounting
    counts encoder runs and visual tokens, not wall time.
    """
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PULL}]},
            {"role": "user", "content": [{"type": "text", "text": first_user(session, turn["question"], tags)}]}]
    images, audios, seen, photo_tokens, budgets = [], [], [], 0, []
    reply = generate(model, proc, msgs, [], [], max_new=64)
    for _ in range(max(1, getattr(cfg, "max_requests", 1))):
        req = parse_request(reply, session)
        if req is None or not req[1]:
            break
        budget, targets = req
        new = [t for t in targets if t not in seen]
        if not new:
            break
        content, im, au = media_turn(cfg, session, budget, new)
        msgs += [{"role": "assistant", "content": [{"type": "text", "text": reply}]}, {"role": "user", "content": content}]
        images, audios, seen = images + im, audios + au, seen + new
        photo_tokens += budget * sum(k == "img" for k, _ in new)
        budgets.append(budget)
        reply = generate(model, proc, msgs, images, audios, max_new=64)
    if LOOK_RE.match(reply):  # still asking after the last allowed request: force an answer
        reply = generate(model, proc, msgs, images, audios, max_new=24, bad=[[proc.tokenizer.encode("LOOK:", add_special_tokens=False)[0]]])
    return reply, {"asked": bool(seen), "budget": max(budgets) if budgets else 0, "targets": sorted(seen),
                   "photo_tokens": photo_tokens, "requests": len(budgets)}


def push_answer(cfg, model, proc, session, turn):
    """push: every file attached up front. OOM counts as a wrong answer and is reported."""
    content, images, audios = all_files_turn(cfg, session, turn["question"], cfg.push_side)
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]
    try:
        pred = generate(model, proc, msgs, images, audios)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        pred = ""
    targets = [("img", i) for i in range(len(session["images"]))] + [("aud", j) for j in range(len(session["segments"]))]
    return pred, {"asked": True, "budget": cfg.push_side, "targets": targets, "requests": 1,
                  "photo_tokens": {112: 16, 224: 64, 448: 256}[cfg.push_side] * len(session["images"]), "oom": pred == ""}


def evaluate(cfg, model, proc, qs, tags, name):
    hits, by_type, rows = [], {}, []
    photo_tok, photo_runs, audio_runs, all_photo_tok, all_runs, slot_hit, asked_by_type = [], [], [], [], [], [], {}
    t0 = time.time()
    for s, t in qs:
        if cfg.mode == "push":
            pred, info = push_answer(cfg, model, proc, s, t)
        else:
            pred, info = pull_answer(cfg, model, proc, s, t, tags)
        ok = normalize_answer(pred) == normalize_answer(t["answer"])
        hits.append(ok)
        by_type.setdefault(t["type"], []).append(ok)
        asked_by_type.setdefault(t["type"], []).append(info["asked"])
        n_img = sum(k == "img" for k, _ in info["targets"])
        photo_runs.append(n_img)
        audio_runs.append(len(info["targets"]) - n_img)
        photo_tok.append(info["photo_tokens"])
        all_photo_tok.append(256 * len(s["images"]))
        all_runs.append(len(s["images"]) + len(s["segments"]))
        if t["targets"]:
            slot_hit.append(set(map(tuple, t["targets"])) <= set(info["targets"]))
        rows.append({"policy": name, "session": s["session_id"], "type": t["type"], "question": t["question"],
                     "gold": t["answer"], "pred": pred, "ok": ok, **info})
    res = {"acc": round(float(np.mean(hits)), 4), "n": len(hits),
           "by_type": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_type.items())},
           "asked_rate_by_type": {k: round(float(np.mean(v)), 3) for k, v in sorted(asked_by_type.items())},
           "needed_files_requested": round(float(np.mean(slot_hit)), 4) if slot_hit else None,
           "heavy_runs_per_q": round(float(np.mean(photo_runs) + np.mean(audio_runs)), 3),
           "heavy_runs_encode_all": round(float(np.mean(all_runs)), 3),
           "photo_tokens_per_q": round(float(np.mean(photo_tok)), 1),
           "photo_tokens_encode_all": round(float(np.mean(all_photo_tok)), 1),
           "sec_per_q": round((time.time() - t0) / max(1, len(qs)), 3)}
    print(f"{name:9s} acc {res['acc']:.3f}  " + "  ".join(f"{k}={v:.2f}" for k, v in res["by_type"].items()), flush=True)
    print(f"          asked {res['asked_rate_by_type']}  needed files requested {res['needed_files_requested']}  "
          f"heavy runs {res['heavy_runs_per_q']} (encode-all {res['heavy_runs_encode_all']})  "
          f"photo tokens {res['photo_tokens_per_q']} (encode-all {res['photo_tokens_encode_all']})", flush=True)
    return res, rows


# --- training -------------------------------------------------------------

def run(cfg):
    os.makedirs(cfg.out_dir, exist_ok=True)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    t_start = time.time()
    tags = preview_tags(cfg)
    print("example previews:", list(tags[0].items())[:2], list(tags[1].items())[:2], flush=True)

    train_s = {s["session_id"]: s for s in read_sessions(os.path.join(cfg.bench_dir, "sessions_train.jsonl"))}
    rows = [json.loads(l) for l in open(cfg.oracle_path)]
    if cfg.limit_train:
        rows = rows[: cfg.limit_train]
    # a row with nothing to train on (no request and the answer masked; for push, any masked answer) has loss 0/0 =
    # NaN, which makes GradScaler skip the whole accumulated step and halve its scale
    keep = lambda req, ans: ans if cfg.mode == "push" else (req is not None or ans)
    rows = [r for r in rows if keep(*oracle_label(r, cfg.conf_blind, cfg.label_rule))]
    random.Random(cfg.seed).shuffle(rows)
    turn_of = lambda r: next(t for t in train_s[r["session"]]["turns"] if t["turn"] == r["turn"])
    label_counts = {}
    for r in rows:
        req, ans = oracle_label(r, cfg.conf_blind, cfg.label_rule)
        key = "answer directly" if req is None else (f"photo @{req[0]}" if req[0] else "audio")
        key += "" if ans else " (answer not trained)"
        label_counts[key] = label_counts.get(key, 0) + 1
    print("training labels:", label_counts, flush=True)

    val = read_sessions(os.path.join(cfg.bench_dir, "sessions_val.jsonl"))
    val_q = [(s, t) for s in val for t in s["turns"] if t["focus"]][: cfg.val_limit]

    thinker, proc = load_model(cfg.device)
    model = add_lora(thinker, cfg.lora_r)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    total = math.ceil(len(rows) / cfg.grad_accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / cfg.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    cuda = cfg.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    model.train()
    log, running, step, t0, oom, seen = [], [], 0, time.time(), 0, 0
    seen_at_step = 0
    for i, r in enumerate(rows):
        s = train_s[r["session"]]
        inputs, _ = training_example(cfg, proc, s, turn_of(r), r, tags)
        inputs = to_device(inputs, model)
        try:
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                loss = model(**inputs).loss / cfg.grad_accum
            scaler.scale(loss).backward()
            running.append(loss.item() * cfg.grad_accum)
            seen += 1
        except torch.cuda.OutOfMemoryError:  # push sessions with many files may not fit a T4: skip, count
            del inputs
            loss = None
            torch.cuda.empty_cache()
            oom += 1
        if (i + 1) % cfg.grad_accum == 0 or i + 1 == len(rows):
            if seen > seen_at_step:  # at least one row of this window fit in memory
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
            seen_at_step = seen
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 25 == 0 or i + 1 == len(rows):
                mins = (time.time() - t0) / 60
                log.append({"step": step, "loss": round(float(np.nanmean(running[-200:])), 4), "scale": scaler.get_scale(), "minutes": round(mins, 1)})
                print(f"step {step}/{total} loss {log[-1]['loss']:.3f} {mins:.1f} min  rows {seen} oom {oom}", flush=True)
            if cfg.max_minutes and (time.time() - t0) / 60 > cfg.max_minutes:
                print(f"time cap reached at step {step}", flush=True)
                break
    model.save_pretrained(os.path.join(cfg.out_dir, "adapter"))

    model.eval()
    model.config.use_cache = True
    val_res, all_rows = {}, []
    val_res[cfg.mode], rws = evaluate(cfg, model, proc, val_q, tags, cfg.mode)
    all_rows += rws
    summary = {"config": {k: v for k, v in cfg.__dict__.items() if k != "media_dirs"}, "training_labels": label_counts,
               "train_minutes": round((time.time() - t0) / 60, 1), "rows_trained": seen, "rows_oom": oom, "log": log, "val": val_res,
               "total_minutes": round((time.time() - t_start) / 60, 1),
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None}
    json.dump(summary, open(os.path.join(cfg.out_dir, "pull_summary.json"), "w"), indent=2)
    with open(os.path.join(cfg.out_dir, "pull_answers.jsonl"), "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    return summary
