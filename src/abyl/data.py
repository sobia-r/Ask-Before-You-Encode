"""Turn benchmark sessions + cached features into token sequences for the LLM.

Prompt layout (Qwen chat template), with <|image_pad|> standing in for every
multimodal embedding (a preview token, then K budget tokens if the slot is encoded):

  system: You are a helpful assistant. ...
  user:   Attached files:
          Photo 1: [P][K tokens]
          ...
          Recording, 8 parts of 30 seconds each:
          Part 1 (0:00-0:30): [P][K tokens]
          ...
          <question 1>
  assistant: <answer 1>
  user: <question 2>
  ...
Loss is on answer tokens (+ <|im_end|>) only.
"""
import json
import os
import re

import numpy as np
import torch

PLACEHOLDER = "<|image_pad|>"
SYSTEM = ("You are a helpful assistant. The user has attached photos and a recording. "
          "Answer with a short phrase, a number, or a letter.")
NUM_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
             "seven": "7", "eight": "8", "nine": "9", "ten": "10"}


def mmss(sec):
    return f"{sec // 60}:{sec % 60:02d}"


class FeatureBank:
    """Read-only view of the 01c feature cache, indexed by photo id / clip file name."""

    def __init__(self, feat_dir, audio_preview="effat"):
        rd = lambda f: np.load(os.path.join(feat_dir, f), mmap_mode="r")
        self.img_ids = {x: i for i, x in enumerate(open(os.path.join(feat_dir, "images_ids.txt")).read().split("\n"))}
        self.clip_ids = {x: i for i, x in enumerate(open(os.path.join(feat_dir, "clips_ids.txt")).read().split("\n"))}
        self.siglip, self.mnv3 = rd("images_siglip.npy"), np.asarray(rd("images_mnv3.npy"), dtype=np.float32)
        self.whisper, self.whisper_len = rd("clips_whisper.npy"), np.asarray(rd("clips_whisper_len.npy"))
        if audio_preview == "effat":
            self.aud_prev = np.concatenate([np.asarray(rd("clips_effat.npy"), np.float32),
                                            np.asarray(rd("clips_effat_logits.npy"), np.float32)], 1)
        else:
            self.aud_prev = np.asarray(rd("clips_logmel.npy"), np.float32)
    def fit_norm(self, train_sessions):
        """Standardise preview vectors with statistics from training photos/clips only (no test leakage)."""
        img = sorted({self.img_ids[i] for s in train_sessions for i in s["images"]})
        aud = sorted({self.clip_ids[c] for s in train_sessions for c in s["segments"]})
        for name, rows in (("mnv3", img), ("aud_prev", aud)):
            a = getattr(self, name)
            mu, sd = a[rows].mean(0), a[rows].std(0) + 1e-5
            setattr(self, name, ((a - mu) / sd).astype(np.float32))

    @property
    def d_img_prev(self):
        return self.mnv3.shape[1]

    @property
    def d_aud_prev(self):
        return self.aud_prev.shape[1]


class SessionEncoder:
    def __init__(self, tokenizer, seg_seconds=30):
        self.tok = tokenizer
        self.ph_id = tokenizer.convert_tokens_to_ids(PLACEHOLDER)
        assert self.ph_id is not None and self.ph_id != tokenizer.unk_token_id, "tokenizer lacks <|image_pad|>"
        self.seg = seg_seconds

    def _ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def encode(self, session, budgets, last_turn=None, with_answer=True):
        """budgets: {("img", k) or ("aud", j): K} with K in {0, 8, 16, 32, 64}.

        Returns ids, labels, items; items = [(kind, media_id, K)] in placeholder order
        (kind in img_prev, aud_prev, img_full, aud_full). last_turn: stop after that turn
        (its answer is included only if with_answer, for generation).
        """
        ids, labels, items = [], [], []

        def text(t, train=False):
            x = self._ids(t)
            ids.extend(x)
            labels.extend(x if train else [-100] * len(x))

        def slot(kind, media_id, key):
            k = budgets.get(key, 0)
            ids.extend([self.ph_id] * (1 + k))
            labels.extend([-100] * (1 + k))
            items.append((f"{kind}_prev", media_id, 0))
            if k:
                items.append((f"{kind}_full", media_id, k))

        text(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nAttached files:\n")
        for k, iid in enumerate(session["images"]):
            text(f"Photo {k + 1}: ")
            slot("img", iid, ("img", k))
            text("\n")
        text(f"Recording, {len(session['segments'])} parts of {self.seg} seconds each:\n")
        for j, cid in enumerate(session["segments"]):
            text(f"Part {j + 1} ({mmss(j * self.seg)}-{mmss((j + 1) * self.seg)}): ")
            slot("aud", cid, ("aud", j))
            text("\n")
        turns = session["turns"] if last_turn is None else session["turns"][: last_turn + 1]
        for i, t in enumerate(turns):
            text(("\n" if i == 0 else "<|im_start|>user\n") + t["question"] + "<|im_end|>\n<|im_start|>assistant\n")
            if i == len(turns) - 1 and not with_answer:
                break
            text(t["answer"] + "<|im_end|>", train=True)
            text("\n")
        return ids, labels, items


def collate(encoded, bank, device="cpu"):
    """encoded: list of (ids, labels, items). Builds padded tensors and the mm dict for MultimodalLM."""
    n = max(len(e[0]) for e in encoded)
    pad = 0
    ids = torch.full((len(encoded), n), pad, dtype=torch.long)
    lab = torch.full((len(encoded), n), -100, dtype=torch.long)
    att = torch.zeros((len(encoded), n), dtype=torch.long)
    for b, (i, l, _) in enumerate(encoded):
        ids[b, : len(i)], lab[b, : len(l)], att[b, : len(i)] = torch.tensor(i), torch.tensor(l), 1
    rows = {"img_prev": [], "aud_prev": [], "img_full": [], "aud_full": []}
    order = []
    for _, _, items in encoded:
        for kind, mid, k in items:
            src = bank.img_ids[mid] if kind.startswith("img") else bank.clip_ids[mid]
            order.append((kind, len(rows[kind]), k))
            rows[kind].append(src)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
    mm = {"order": order,
          "img_prev": t(bank.mnv3[rows["img_prev"]]) if rows["img_prev"] else torch.empty(0),
          "aud_prev": t(bank.aud_prev[rows["aud_prev"]]) if rows["aud_prev"] else torch.empty(0)}
    if rows["img_full"]:
        mm["img_full"] = t(np.stack([bank.siglip[r] for r in rows["img_full"]]).astype(np.float32))
    else:
        mm["img_full"] = torch.empty(0)
    if rows["aud_full"]:
        mm["aud_full"] = t(np.stack([bank.whisper[r] for r in rows["aud_full"]]).astype(np.float32))
        lens = bank.whisper_len[rows["aud_full"]]
        mm["aud_pad"] = (torch.arange(mm["aud_full"].shape[1])[None] >= torch.from_numpy(lens.astype(np.int64))[:, None]).to(device)
    else:
        mm["aud_full"], mm["aud_pad"] = torch.empty(0), None
    return ids.to(device), att.to(device), lab.to(device), mm


def normalize_answer(a):
    a = str(a).lower().strip()
    a = re.sub(r"[^\w\s]", " ", a)
    words = [NUM_WORDS.get(w, w) for w in a.split() if w not in ("a", "an", "the")]
    return " ".join(words)


def read_sessions(path):
    with open(path) as f:
        return [json.loads(l) for l in f]
