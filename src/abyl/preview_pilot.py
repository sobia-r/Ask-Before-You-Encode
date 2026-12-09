"""Phase 1d: preview pilot, the cheap kill test for H4 (runs on CPU, minutes).

Question A: can a tiny model pick the right photo out of 4 using only the cheap
image previews? Text alone is at chance by construction (the target slot is random).
Gate 1 needs MobileNet-preview accuracy >= chance + 15 points on val photos.

Question B: which audio preview carries more about what a clip sounds like?
Linear probe from each candidate preview to our sound categories, scored on val
clips by macro AUC and "pick the matching segment out of 8" accuracy.

Never reads test photos or test clips.
"""
import collections
import json
import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

TEXT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class PilotConfig:
    bench_dir: str = "/kaggle/input/abyl-benchmark"
    feat_dir: str = "/kaggle/input/abyl-features"
    out_dir: str = "/kaggle/working/pilot"
    n_candidates: int = 4
    episodes_per_question: int = 2
    epochs: int = 8
    seed: int = 0
    device: str = "cpu"


# --- inputs ---------------------------------------------------------------

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


@torch.no_grad()
def encode_questions(texts, device, batch=256):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TEXT_ENCODER)
    model = AutoModel.from_pretrained(TEXT_ENCODER).to(device).eval()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        out.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu())
    return torch.cat(out)


def load_image_features(feat_dir):
    ids = open(os.path.join(feat_dir, "images_ids.txt")).read().split("\n")
    mnv3 = np.load(os.path.join(feat_dir, "images_mnv3.npy")).astype(np.float32)
    sig = np.load(os.path.join(feat_dir, "images_siglip.npy"), mmap_mode="r")
    sig_pool = np.concatenate([np.asarray(sig[i:i + 512], dtype=np.float32).mean(1) for i in range(0, len(ids), 512)])
    return {iid: k for k, iid in enumerate(ids)}, {"mnv3": mnv3, "siglip_pooled": sig_pool}


# --- question A: pick the photo -------------------------------------------

def make_episodes(pool, objects, index, n_cand, reps, rng):
    """Each episode: one question, its photo, and n_cand-1 photos that lack every object the question names."""
    photos = sorted(i for i in {r["image"] for r in pool} if i in index)
    names = {i: set(objects[i]) for i in photos}
    eps = []
    for qi, r in enumerate(pool):
        if r["image"] not in index:
            continue
        ref = set(r["ref_names"])
        for _ in range(reps):
            others, tries = [], 0
            while len(others) < n_cand - 1 and tries < 200:
                tries += 1
                o = rng.choice(photos)
                if o != r["image"] and o not in others and not (names[o] & ref):
                    others.append(o)
            if len(others) < n_cand - 1:
                continue
            cands = others + [r["image"]]
            rng.shuffle(cands)
            eps.append((qi, [index[c] for c in cands], cands.index(r["image"])))
    return eps


class SlotScorer(nn.Module):
    def __init__(self, q_dim, p_dim, hidden=256):
        super().__init__()
        self.p_norm = nn.LayerNorm(p_dim)
        self.q = nn.Linear(q_dim, hidden)
        self.p = nn.Linear(p_dim, hidden)
        self.out = nn.Sequential(nn.GELU(), nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, q, p):  # q (B, Dq), p (B, C, Dp) -> scores (B, C)
        hq = self.q(q).unsqueeze(1).expand(-1, p.shape[1], -1)
        hp = self.p(self.p_norm(p))
        return self.out(torch.cat([hq + hp, hq * hp], -1)).squeeze(-1)


def train_eval_slot(q_tr, ep_tr, q_va, ep_va, feats, cfg, shuffle_control=False):
    torch.manual_seed(cfg.seed)
    feats = torch.from_numpy(feats)
    if shuffle_control:  # previews permuted across photos: must fall to chance
        feats = feats[torch.randperm(len(feats))]
    model = SlotScorer(q_tr.shape[1], feats.shape[1]).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def batches(eps, qs, shuffle):
        order = list(range(len(eps)))
        if shuffle:
            random.Random(cfg.seed).shuffle(order)
        for i in range(0, len(order), 512):
            b = [eps[j] for j in order[i:i + 512]]
            yield (qs[[e[0] for e in b]].to(cfg.device), feats[[e[1] for e in b]].to(cfg.device),
                   torch.tensor([e[2] for e in b], device=cfg.device))

    for _ in range(cfg.epochs):
        model.train()
        for q, p, y in batches(ep_tr, q_tr, True):
            loss = F.cross_entropy(model(q, p), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    correct = 0
    with torch.no_grad():
        for q, p, y in batches(ep_va, q_va, False):
            correct += (model(q, p).argmax(-1) == y).sum().item()
    return correct / len(ep_va)


def question_a(cfg, rng):
    objects = json.load(open(os.path.join(cfg.bench_dir, "image_objects.json")))
    pool_tr = read_jsonl(os.path.join(cfg.bench_dir, "ambiguous_pool_train.jsonl"))
    pool_va = read_jsonl(os.path.join(cfg.bench_dir, "ambiguous_pool_val.jsonl"))
    index, feats = load_image_features(cfg.feat_dir)
    ep_tr = make_episodes(pool_tr, objects, index, cfg.n_candidates, cfg.episodes_per_question, rng)
    ep_va = make_episodes(pool_va, objects, index, cfg.n_candidates, 1, rng)
    print(f"question A: {len(ep_tr)} train episodes, {len(ep_va)} val episodes, {cfg.n_candidates} photos each")
    q_tr = encode_questions([r["question"] for r in pool_tr], cfg.device)
    q_va = encode_questions([r["question"] for r in pool_va], cfg.device)
    chance = 1.0 / cfg.n_candidates
    res = {"chance": chance, "text_only": chance, "n_val_episodes": len(ep_va)}
    for name, f in feats.items():
        res[name] = round(train_eval_slot(q_tr, ep_tr, q_va, ep_va, f, cfg), 4)
        print(f"  {name:14s} val acc {res[name]:.3f}")
    res["mnv3_shuffled_control"] = round(train_eval_slot(q_tr, ep_tr, q_va, ep_va, feats["mnv3"], cfg, shuffle_control=True), 4)
    print(f"  shuffled control val acc {res['mnv3_shuffled_control']:.3f} (should be ~{chance:.2f})")
    res["gate_mnv3_ge_chance_plus_15"] = res["mnv3"] >= chance + 0.15
    return res


# --- question B: which audio preview --------------------------------------

def question_b(cfg, rng):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    names = open(os.path.join(cfg.feat_dir, "clips_ids.txt")).read().split("\n")
    man = pd.read_csv(os.path.join(cfg.bench_dir, "manifest_clips.csv")).set_index("file_name")
    split = man.loc[names, "aqa_split"].values
    cats = [set(str(c).split(";")) - {"nan", ""} for c in man.loc[names, "cats"].values]
    tr, va = split == "train", split == "val"  # test clips are never touched
    labels = sorted(c for c, n in collections.Counter(c for k, s in zip(cats, tr) if s for c in k).items() if n >= 10)
    Y = np.array([[c in k for c in labels] for k in cats], dtype=int)
    wh = np.load(os.path.join(cfg.feat_dir, "clips_whisper.npy"), mmap_mode="r")
    wl = np.load(os.path.join(cfg.feat_dir, "clips_whisper_len.npy"))
    whisper_pooled = np.stack([np.asarray(wh[i, : max(1, wl[i])], dtype=np.float32).mean(0) for i in range(len(names))])
    cands = {
        "effat": np.concatenate([np.load(os.path.join(cfg.feat_dir, "clips_effat.npy")),
                                 np.load(os.path.join(cfg.feat_dir, "clips_effat_logits.npy"))], 1).astype(np.float32),
        "logmel": np.load(os.path.join(cfg.feat_dir, "clips_logmel.npy")).astype(np.float32),
        "whisper_pooled (upper ref.)": whisper_pooled,
    }
    res = {"labels": labels, "n_train_clips": int(tr.sum()), "n_val_clips": int(va.sum())}
    for name, X in cands.items():
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xs = (X - mu) / sd
        aucs, pick = [], []
        for j, c in enumerate(labels):
            if Y[va, j].sum() == 0 or Y[va, j].sum() == va.sum():
                continue
            clf = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced").fit(Xs[tr], Y[tr, j])
            s = clf.decision_function(Xs[va])
            aucs.append(roc_auc_score(Y[va, j], s))
            pos, neg = np.where(Y[va, j] == 1)[0], np.where(Y[va, j] == 0)[0]
            for p in pos:  # pick the matching segment among 8
                if len(neg) >= 7:
                    group = [p] + rng.sample(list(neg), 7)
                    pick.append(int(np.argmax(s[group]) == 0))
        res[name] = {"macro_auc": round(float(np.mean(aucs)), 4), "pick_1_of_8": round(float(np.mean(pick)), 4),
                     "n_categories_scored": len(aucs)}
        print(f"  {name:28s} macro AUC {res[name]['macro_auc']:.3f}  pick-1-of-8 {res[name]['pick_1_of_8']:.3f} (chance 0.125)")
    gap = res["effat"]["macro_auc"] - res["logmel"]["macro_auc"]
    res["choice"] = "effat" if gap > 0.02 else "logmel (within 0.02 AUC of effat and free)"
    return res


def run_pilot(cfg):
    os.makedirs(cfg.out_dir, exist_ok=True)
    rng = random.Random(cfg.seed)
    res = {"question_a_pick_photo": question_a(cfg, rng)}
    print("question B: audio preview candidates")
    res["question_b_audio_preview"] = question_b(cfg, rng)
    costs_path = os.path.join(cfg.feat_dir, "costs.json")
    if os.path.exists(costs_path):
        res["costs"] = json.load(open(costs_path))
    json.dump(res, open(os.path.join(cfg.out_dir, "pilot_results.json"), "w"), indent=2)
    return res
