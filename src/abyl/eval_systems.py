"""Phase 4: every system on a benchmark split, one row per question per system, sharded so a split can run as
several Kaggle jobs. All systems answer with the same Qwen2.5-Omni-3B; they differ only in which files get encoded
and who decides.

Systems (EvalConfig.systems):
  blind       no files (the trained adapter, LOOK banned)
  ours        the trained ask-then-look loop: up to max_requests requests written by the model after reading the
              previews. With tau > 0, a first reply that answers directly is turned into a request when
              P(LOOK) >= tau. With budget set, every photo request is served at that size.
  nopreview   ours with the previews removed (each file shows "?"): does the model use them? (H4)
  oracle      the files the question needs, at @256, handed over as if requested (upper bound)
  keyword     regex picks the modality from the question wording; every file of it at @256
  oneshot     mmVB-style budgeter: a small MLP reads the question and every preview once, picks files and a size
              before the LLM runs; the LLM then answers with them (no second look)
  push        every file attached up front, push_side px (adapter_dir must then be a push adapter, or "none" for
              untrained Omni)
  zeroshot    untrained Omni with every file attached (push with the adapter switched off)

swap=True also re-runs each system on a copy of the session where one photo the question does not need is
replaced by a photo from another session, and records whether the answer changed (H3, flip rate). swap_rule="any"
takes any unseen photo of the split (the first H3 run); swap_rule="rule" only takes photos that keep the benchmark's
own rules, so the gold answer cannot change (see allowed_swaps).

A turn may carry "accept": every answer counted as right (multiple choice: the letter or the option text).
"""
import json
import os
import random
import re
import time
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from data import SYSTEM, normalize_answer, read_sessions
from omni_zeroshot import load_model
from pull_omni import (LOOK_RE, SIDE, SYSTEM_PULL, all_files_turn, first_user, generate, media_turn,
                       oracle_label, parse_request, preview_tags, process, request_text, to_device)


@dataclass
class EvalConfig:
    bench_dir: str
    feat_dir: str
    media_dirs: tuple
    out_dir: str
    adapter_dir: str               # pull adapter, push adapter, or "none"
    split: str = "val"             # val | test_mixed | test_ambiguous | test_multihop | test_matched | test_breakeven_p050 ...
    systems: tuple = ("blind", "ours", "oracle")
    shard: int = 0
    n_shards: int = 1
    limit: int = 0                 # >0: first N focus questions of the split (after sharding)
    device: str = "cuda"
    max_requests: int = 2
    tau: float = 0.0
    budget: int = 0                # 0: the model's own photo size
    push_side: int = 224
    swap: bool = False
    swap_rule: str = "any"         # any | rule (allowed_swaps)
    oracle_path: str = ""          # oneshot: train rows (02b oracle)
    train_bench_dir: str = ""      # oneshot: where sessions_train.jsonl is
    label_rule: str = "stable"
    conf_blind: float = 0.7
    seed: int = 0
    work_dir: str = "/tmp/abyl_work"
    max_minutes: float = 0
    oneshot_path: str = ""         # a saved OneShot (else it is trained in the job)
    ours_opts: str = ""            # the locked settings for "ours" and "nopreview", e.g. ":b=256" (rows keep the plain name)


# --- the ask-then-look loop with an optional push to ask --------------------

def look_id(proc):
    return proc.tokenizer.encode("LOOK:", add_special_tokens=False)[0]


@torch.no_grad()
def p_look(model, proc, msgs, lid):
    inputs = to_device(process(proc, msgs, [], [], generation=True), model)
    return torch.softmax(model(**inputs).logits[0, -1].float(), -1)[lid].item()


@torch.no_grad()
def gen_prefix(model, proc, msgs, prefix, max_new=64):
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + prefix
    inputs = to_device(proc(text=[text], return_tensors="pt", padding=True), model)
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return prefix + proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def variant(cfg, name):
    """'ours:tau=0.05:b=256:r=1' -> a copy of cfg with tau / budget / max_requests overridden."""
    from dataclasses import replace
    kw = {}
    for part in name.split(":")[1:]:
        k, v = part.split("=")
        kw[{"tau": "tau", "b": "budget", "r": "max_requests"}[k]] = float(v) if k == "tau" else int(v)
    return replace(cfg, **kw)


def ours(cfg, model, proc, lid, session, question, tags):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PULL}]},
            {"role": "user", "content": [{"type": "text", "text": first_user(session, question, tags)}]}]
    reply = generate(model, proc, msgs, [], [], max_new=64)
    pl = None
    if cfg.tau > 0 and not LOOK_RE.match(reply):
        pl = p_look(model, proc, msgs, lid)
        if pl >= cfg.tau:
            reply = gen_prefix(model, proc, msgs, "LOOK:")
    images, audios, seen, tokens, requests = [], [], [], 0, []
    for _ in range(cfg.max_requests):
        req = parse_request(reply, session)
        if req is None or not req[1]:
            break
        budget = cfg.budget or req[0]
        new = [t for t in req[1] if t not in seen]
        if not new:
            break
        content, im, au = media_turn(cfg, session, budget, new)
        msgs += [{"role": "assistant", "content": [{"type": "text", "text": reply}]}, {"role": "user", "content": content}]
        images, audios, seen = images + im, audios + au, seen + new
        tokens += budget * sum(k == "img" for k, _ in new)
        requests.append(reply.strip())
        reply = generate(model, proc, msgs, images, audios, max_new=64)
    if LOOK_RE.match(reply):
        reply = generate(model, proc, msgs, images, audios, max_new=24, bad=[[lid]])
    return reply.strip(), {"files": sorted(seen), "photo_tokens": tokens, "requests": requests, "p_look": pl}


def answer_with(cfg, model, proc, session, question, tags, budget, files, preview=True):
    """Hand over a fixed set of files as if the model had asked for them, then answer (oracle, keyword, oneshot)."""
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PULL}]},
            {"role": "user", "content": [{"type": "text", "text": first_user(session, question, tags)}]}]
    if not files:
        return generate(model, proc, msgs, [], [], max_new=24, bad=[[look_id(proc)]]).strip(), \
            {"files": [], "photo_tokens": 0, "requests": []}
    content, images, audios = media_turn(cfg, session, budget, files)
    req = request_text(budget, files)
    msgs += [{"role": "assistant", "content": [{"type": "text", "text": req}]}, {"role": "user", "content": content}]
    pred = generate(model, proc, msgs, images, audios, max_new=24, bad=[[look_id(proc)]]).strip()
    return pred, {"files": sorted(files), "photo_tokens": budget * sum(k == "img" for k, _ in files), "requests": [req]}


def push(cfg, model, proc, session, question):
    content, images, audios = all_files_turn(cfg, session, question, cfg.push_side)
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]
    files = [("img", i) for i in range(len(session["images"]))] + [("aud", j) for j in range(len(session["segments"]))]
    tok = {112: 16, 224: 64, 448: 256}[cfg.push_side] * len(session["images"])
    try:
        pred = generate(model, proc, msgs, images, audios, max_new=24).strip()
        return pred, {"files": files, "photo_tokens": tok, "requests": [], "oom": False}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return "", {"files": files, "photo_tokens": tok, "requests": [], "oom": True}


AUDIO_WORDS = re.compile(r"\b(recording|sound|sounds|hear|heard|audio|noise|loud|quieter|louder)\b", re.I)
PHOTO_WORDS = re.compile(r"\b(photo|photos|picture|pictures|image|images|see|shown|colou?r)\b", re.I)


def keyword_files(session, question):
    files = []
    if PHOTO_WORDS.search(question):
        files += [("img", i) for i in range(len(session["images"]))]
    if AUDIO_WORDS.search(question):
        files += [("aud", j) for j in range(len(session["segments"]))]
    return files


# --- mmVB-style one-shot budgeter -----------------------------------------

NAMED = re.compile(r"\bphotos?\s*(\d+)", re.I)
TIME = re.compile(r"(\d+):(\d\d)\s*(?:and|-|to)\s*(\d+):(\d\d)")


def reference_flags(session, question):
    """Explicit references the question makes, parsed the way any real system would: 'photo 3' names photo 3, a
    time range 'between 1:00 and 1:30' names the recording part(s) it covers. One flag per file."""
    named = {int(m) - 1 for m in NAMED.findall(question)}
    parts = set()
    for a, b, c, d in TIME.findall(question):
        start, end = int(a) * 60 + int(b), int(c) * 60 + int(d)
        parts |= set(range(start // 30, max(start // 30 + 1, (end + 29) // 30)))
    return [float(i in named) for i in range(len(session["images"]))] + \
        [float(j in parts) for j in range(len(session["segments"]))]


class OneShot(torch.nn.Module):
    """mmVB-style budgeter, made as strong as we could: per-file score from the question embedding, the file's
    preview features, its kind and position, and explicit-reference flags, with question x file interaction; a size
    head on the question and the pooled previews picks {no files, @16, @64, @256}. Decides once, before the LLM."""
    SIZES = (0, 16, 64, 256)

    def __init__(self, q_dim, img_dim, aud_dim, hid=256, max_pos=16):
        super().__init__()
        self.img = torch.nn.Linear(img_dim, hid)
        self.aud = torch.nn.Linear(aud_dim, hid)
        self.q = torch.nn.Linear(q_dim, hid)
        self.pos = torch.nn.Embedding(max_pos, hid)
        self.kind = torch.nn.Embedding(2, hid)
        self.ref = torch.nn.Linear(1, hid)
        self.slot = torch.nn.Sequential(torch.nn.Linear(3 * hid, hid), torch.nn.ReLU(), torch.nn.Linear(hid, hid),
                                        torch.nn.ReLU(), torch.nn.Linear(hid, 1))
        self.size = torch.nn.Sequential(torch.nn.Linear(3 * hid, hid), torch.nn.ReLU(), torch.nn.Linear(hid, len(self.SIZES)))

    def forward(self, q, img, aud, ref):
        """q [D], img [n_img, Di], aud [n_aud, Da], ref [n_img + n_aud] -> slot logits, size logits [4]."""
        hq = self.q(q)
        parts = []
        pos = lambda n: self.pos(torch.arange(n).clamp(max=self.pos.num_embeddings - 1))  # outside benchmarks: up to 20 photos
        if len(img):
            parts.append(self.img(img) + pos(len(img)) + self.kind(torch.zeros(len(img), dtype=torch.long)))
        if len(aud):
            parts.append(self.aud(aud) + pos(len(aud)) + self.kind(torch.ones(len(aud), dtype=torch.long)))
        h = torch.cat(parts) + self.ref(ref[:, None])
        hq_ = hq.expand_as(h)
        slot = self.slot(torch.cat([h, hq_, h * hq_], -1)).squeeze(-1)
        return slot, self.size(torch.cat([hq, h.max(0).values, h.mean(0)]))


class OneShotRunner:
    def __init__(self, cfg):
        from sentence_transformers import SentenceTransformer
        self.enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        self.img_f = np.load(os.path.join(cfg.feat_dir, "images_mnv3.npy"), mmap_mode="r")
        self.img_ix = {k: i for i, k in enumerate(open(os.path.join(cfg.feat_dir, "images_ids.txt")).read().split("\n"))}
        self.aud_f = np.load(os.path.join(cfg.feat_dir, "clips_effat_logits.npy"), mmap_mode="r")
        self.aud_ix = {k: i for i, k in enumerate(open(os.path.join(cfg.feat_dir, "clips_ids.txt")).read().split("\n"))}
        self.net = OneShot(384, self.img_f.shape[1], self.aud_f.shape[1])
        self.thr = 0.5
        if cfg.oneshot_path and os.path.exists(cfg.oneshot_path):  # trained once, shared by every test job
            state = torch.load(cfg.oneshot_path, map_location="cpu")
            self.net.load_state_dict(state["net"])
            self.thr = state["thr"]
            self.net.eval()
            print(f"oneshot loaded from {cfg.oneshot_path} (threshold {self.thr}, rule {state.get('label_rule')})", flush=True)
        else:
            self.train(cfg)

    def save(self, path, label_rule):
        torch.save({"net": self.net.state_dict(), "thr": self.thr, "label_rule": label_rule}, path)

    def feats(self, session, question, q=None):
        ref = torch.tensor(reference_flags(session, question), dtype=torch.float32)
        q = torch.tensor(self.enc.encode(question) if q is None else q, dtype=torch.float32)
        img = torch.tensor(np.stack([self.img_f[self.img_ix[i]] for i in session["images"]]) if session["images"] else np.zeros((0, self.img_f.shape[1])), dtype=torch.float32)
        aud = torch.tensor(np.stack([self.aud_f[self.aud_ix[c]] for c in session["segments"]]) if session["segments"] else np.zeros((0, self.aud_f.shape[1])), dtype=torch.float32)
        return q, img, aud, ref

    def train(self, cfg, epochs=20):
        """Train on the oracle labels (same rule as ours); hold out 10% of the TRAIN rows to pick the file threshold."""
        rows = [json.loads(l) for l in open(cfg.oracle_path)]
        train_s = {s["session_id"]: s for s in read_sessions(os.path.join(cfg.train_bench_dir, "sessions_train.jsonl"))}
        qemb = self.enc.encode([r["question"] for r in rows], batch_size=128, show_progress_bar=False)
        data = []
        for r, qe in zip(rows, qemb):
            req, _ = oracle_label(r, cfg.conf_blind, cfg.label_rule)
            s = train_s[r["session"]]
            files = [] if req is None else [tuple(t) for t in req[1]]
            size = 0 if req is None else (req[0] or 64)
            y = [float(("img", i) in files) for i in range(len(s["images"]))] + \
                [float(("aud", j) in files) for j in range(len(s["segments"]))]
            data.append((self.feats(s, r["question"], qe), torch.tensor(y), OneShot.SIZES.index(size)))
        rng = random.Random(cfg.seed)
        rng.shuffle(data)
        held, data = data[: len(data) // 10], data[len(data) // 10:]
        opt = torch.optim.AdamW(self.net.parameters(), lr=3e-4, weight_decay=1e-4)
        best, best_state = -1.0, None
        for ep in range(epochs):
            self.net.train()
            rng.shuffle(data)
            tot = 0.0
            for (q, img, aud, ref), y, sz in data:
                sl, szl = self.net(q, img, aud, ref)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(sl, y) + \
                    torch.nn.functional.cross_entropy(szl[None], torch.tensor([sz]))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tot += loss.item()
            score, thr = self.held_out(held)
            print(f"oneshot epoch {ep} loss {tot / len(data):.3f}  held-out exact files {score:.3f} at threshold {thr}", flush=True)
            if score > best:
                best, best_state, self.thr = score, {k: v.clone() for k, v in self.net.state_dict().items()}, thr
        self.net.load_state_dict(best_state)
        self.net.eval()
        print(f"oneshot: best held-out exact-files {best:.3f}, threshold {self.thr}", flush=True)

    @torch.no_grad()
    def held_out(self, held):
        """Share of held-out train rows where the chosen file set equals the label's (no-file rows included)."""
        self.net.eval()
        out = []
        for (q, img, aud, ref), y, sz in held:
            sl, szl = self.net(q, img, aud, ref)
            out.append((torch.sigmoid(sl), int(szl.argmax()), y, sz))
        best = (-1.0, 0.5)
        for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            ok = 0
            for p, szp, y, sz in out:
                if szp == 0 or sz == 0:
                    ok += (szp == 0) == (sz == 0) and (sz == 0 or bool(((p > thr).float() == y).all()))
                    continue
                pick = (p > thr).float()
                if pick.sum() == 0:
                    pick[int(p.argmax())] = 1.0
                ok += bool((pick == y).all())
            best = max(best, (ok / len(out), thr))
        return best

    @torch.no_grad()
    def decide(self, session, question):
        q, img, aud, ref = self.feats(session, question)
        sl, szl = self.net(q, img, aud, ref)
        size = OneShot.SIZES[int(szl.argmax())]
        if size == 0:
            return 0, []
        p = torch.sigmoid(sl)
        keys = [("img", i) for i in range(len(session["images"]))] + [("aud", j) for j in range(len(session["segments"]))]
        files = [k for k, pi in zip(keys, p) if pi > self.thr] or [keys[int(p.argmax())]]
        return (size if any(k == "img" for k, _ in files) else 64), files


# --- running a split ------------------------------------------------------

def swapped(session, targets, pool, rng):
    """A copy of the session with one photo the question does not need replaced by an unseen photo."""
    need = {i for k, i in targets if k == "img"}
    free = [i for i in range(len(session["images"])) if i not in need]
    pool = [p for p in pool if p not in session["images"]]
    if not free or not pool:
        return None
    s = json.loads(json.dumps(session))
    i = rng.choice(free)
    s["images"][i] = rng.choice(pool)
    return s


def allowed_swaps(cfg, sessions):
    """swap_rule="rule": for a (session, turn), the photos that may replace an unneeded one without breaking the
    benchmark's rules, so the gold answer stays the same:
      image_ambiguous  no object name in common with the target photo (only the target shows the asked object)
      multihop         none of the session's sound categories (only one photo matches each sound)
      vhs_*            a distractor of another question with the same anchor object (VHs distractors lack it)
      other types      any photo of the split"""
    pool = sorted({i for s in sessions for i in s["images"]})
    if cfg.swap_rule == "any":
        return lambda s, t: pool
    names, cats = {}, {}
    if any(t["type"] in ("image_ambiguous", "multihop") for s in sessions for t in s["turns"]):
        from build_benchmark import image_categories
        names = {k: set(v) for k, v in json.load(open(os.path.join(cfg.bench_dir, "image_objects.json"))).items()}
        cats = {k: image_categories({"names": v}) for k, v in names.items()}
    vhs_neg = {}
    for s in sessions:
        for t in s["turns"]:
            if t["type"].startswith("vhs_"):
                need = {i for _, i in t["targets"]}
                vhs_neg.setdefault(t["meta"]["needle"], set()).update(p for j, p in enumerate(s["images"]) if j not in need)
    vhs_neg = {k: sorted(v) for k, v in vhs_neg.items()}

    def allowed(s, t):
        if t["type"] == "image_ambiguous":
            bad = names[s["images"][t["targets"][0][1]]]
            return [p for p in pool if not names[p] & bad]
        if t["type"] == "multihop":
            bad = {u["meta"]["category"] for u in s["turns"] if u["type"] == "multihop"}
            return [p for p in pool if not cats[p] & bad]
        if t["type"].startswith("vhs_"):
            return vhs_neg[t["meta"]["needle"]]
        return pool
    return allowed


def run(cfg):
    from peft import PeftModel
    os.makedirs(cfg.out_dir, exist_ok=True)
    t0 = time.time()
    tags = preview_tags(cfg)
    no_tags = ({}, {})
    thinker, proc = load_model(cfg.device)
    model = thinker if cfg.adapter_dir == "none" else PeftModel.from_pretrained(thinker, cfg.adapter_dir)
    model.eval()
    lid = look_id(proc)
    oneshot = OneShotRunner(cfg) if any(x.startswith("oneshot") for x in cfg.systems) else None
    print(f"ready in {time.time() - t0:.0f} s: splits {cfg.split} shard {cfg.shard}/{cfg.n_shards}, systems {cfg.systems}",
          flush=True)

    def one(name, s, t):
        q = t["question"]
        if name == "blind":
            return answer_with(cfg, model, proc, s, q, tags, 64, [])
        if name.startswith("ours"):
            return ours(variant(cfg, name + (cfg.ours_opts if name == "ours" else "")), model, proc, lid, s, q, tags)
        if name.startswith("nopreview"):
            return ours(variant(cfg, name + (cfg.ours_opts if name == "nopreview" else "")), model, proc, lid, s, q, no_tags)
        if name == "oracle":
            return answer_with(cfg, model, proc, s, q, tags, 256, [tuple(x) for x in t["targets"]])
        if name == "keyword":
            files = keyword_files(s, q)
            try:
                return answer_with(cfg, model, proc, s, q, tags, 256, files)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                return "", {"files": sorted(files), "photo_tokens": 256 * sum(k == "img" for k, _ in files),
                            "requests": [], "oom": True}
        if name.startswith("oneshot"):  # "oneshot:b=256" serves its photos at a fixed size (token-matched H5 check)
            b, files = oneshot.decide(s, q)
            if ":b=" in name and any(k == "img" for k, _ in files):
                b = int(name.split(":b=")[1])
            return answer_with(cfg, model, proc, s, q, tags, b, files)
        if name == "push":
            return push(cfg, model, proc, s, q)
        if name == "zeroshot":
            if cfg.adapter_dir == "none":
                return push(cfg, model, proc, s, q)
            with model.disable_adapter():
                return push(cfg, model, proc, s, q)
        raise ValueError(name)

    for split in cfg.split.split(","):
        run_split(replace(cfg, split=split), one, t0)


def run_split(cfg, one, t0):
    sessions = read_sessions(os.path.join(cfg.bench_dir, f"sessions_{cfg.split}.jsonl"))
    qs = [(s, t) for s in sessions for t in s["turns"] if t["focus"]]
    qs = qs[cfg.shard::cfg.n_shards]
    if cfg.limit:
        qs = qs[: cfg.limit]
    allowed = allowed_swaps(cfg, sessions) if cfg.swap else None
    rng = random.Random(cfg.seed)
    path = os.path.join(cfg.out_dir, f"rows_{cfg.split}_{cfg.shard}.jsonl")
    with open(path, "w") as f:
        for n, (s, t) in enumerate(qs):
            if cfg.max_minutes and (time.time() - t0) / 60 > cfg.max_minutes:
                print(f"time cap after {n} questions", flush=True)
                break
            s_sw = swapped(s, t["targets"], allowed(s, t), rng) if cfg.swap else None
            for name in cfg.systems:
                row = {"system": name, "split": cfg.split, "session": s["session_id"], "turn": t["turn"], "type": t["type"],
                       "n_slots": s["n_slots"], "n_img": len(s["images"]), "n_aud": len(s["segments"]),
                       "targets": t["targets"], "gold": t["answer"]}
                try:
                    tic = time.time()
                    generate.last_len = None
                    pred, info = one(name, s, t)
                    info["ctx_tokens"] = generate.last_len  # None when the call ran out of memory
                    gold = {normalize_answer(a) for a in t.get("accept", [t["answer"]])}
                    row.update(pred=pred, ok=normalize_answer(pred) in gold,
                               sec=round(time.time() - tic, 2), **info)
                    if s_sw is not None:
                        pred2, info2 = one(name, s_sw, t)
                        row.update(swap_pred=pred2, swap_flip=normalize_answer(pred2) != normalize_answer(pred),
                                   swap_ok=normalize_answer(pred2) in gold, swap_oom=bool(info2.get("oom")),
                                   swap_slot=next(j for j, (a, b) in enumerate(zip(s["images"], s_sw["images"])) if a != b))
                except Exception as e:  # one bad question must not lose the shard
                    torch.cuda.empty_cache()
                    row.update(error=repr(e)[:300], ok=False)
                f.write(json.dumps(row) + "\n")
            f.flush()
            if n < 2 or (n + 1) % 100 == 0:
                print(f"{n + 1}/{len(qs)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    summary = {"split": cfg.split, "shard": cfg.shard, "questions": len(qs), "minutes": round((time.time() - t0) / 60, 1),
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cfg.device.startswith("cuda") else None}
    json.dump(summary, open(os.path.join(cfg.out_dir, f"summary_{cfg.split}_{cfg.shard}.json"), "w"), indent=2)
    print(json.dumps(summary))
    return summary
