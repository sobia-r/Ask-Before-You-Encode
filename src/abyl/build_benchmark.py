"""Phase 1a: build the Ask-Before-You-Look benchmark (CPU only, no GPU quota).

Produces multi-attachment, multi-turn sessions (up to 4 GQA images + one long
audio of up to 8 Clotho segments), every turn labelled with the slots it needs.

Outputs in cfg.out_dir:
  sessions_<split>.jsonl      one session per line
  manifest_images.csv         GQA image ids the later notebooks must fetch
  manifest_clips.csv          Clotho-AQA clips the later notebooks must fetch
  audit_<split>.csv           100 random focus turns per split for hand-checking
  stats.json                  counts per split / type / N, Gate 1 checks
  test_hashes.json            sha256 of every test file (freeze before training)
"""
import ast
import collections
import csv
import hashlib
import json
import os
import random
import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

GQA_Q_ZIP = "https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip"
GQA_SG_ZIP = "https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip"
AQA_URL = "https://zenodo.org/records/6473207/files/{name}?download=1"
CAPS_URL = "https://zenodo.org/records/4783391/files/clotho_captions_{split}.csv?download=1"
SQA_URL = "https://huggingface.co/api/datasets/derek-thomas/ScienceQA/parquet/default/{split}/0.parquet"


@dataclass
class Config:
    out_dir: str = "/kaggle/working/benchmark"
    raw_dir: str = "/kaggle/working/raw"
    seed: int = 0
    smoke: bool = False  # GQA val only + small sizes, for a quick local check
    n_train_sessions: int = 5000
    max_train_images: int = 12000
    val_questions: int = 1000
    mixed_questions: int = 4000
    ambiguous_questions: int = 1000
    multihop_questions: int = 1000
    matched_questions: int = 1000
    breakeven_questions_per_level: int = 400
    breakeven_levels: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)
    val_image_frac: float = 0.2  # share of GQA-val images used for our val split; the rest is test
    turns_min: int = 4
    turns_max: int = 6
    seg_seconds: int = 30
    configs: tuple = ((1, 2), (2, 4), (4, 8))  # (images, audio segments) -> N = 3, 6, 12 slots
    audit_rows: int = 100

    def scaled_for_smoke(self):
        if self.smoke:
            self.n_train_sessions = 300
            self.val_questions = 100
            self.mixed_questions = 300
            self.ambiguous_questions = 100
            self.multihop_questions = 100
            self.matched_questions = 100
            self.breakeven_questions_per_level = 40
        return self


# --- vocabularies ---------------------------------------------------------

COLORS = {
    "white", "black", "brown", "gray", "grey", "blue", "red", "green", "yellow", "orange",
    "pink", "purple", "silver", "tan", "gold", "beige", "maroon", "navy", "khaki", "cream",
}

# category -> (words that mark it in Clotho captions/keywords, GQA object names that can make that sound)
SOUND_CATEGORIES = {
    "dog": ({"dog", "dogs", "bark", "barks", "barking", "puppy"}, {"dog", "dogs", "puppy"}),
    "bird": ({"bird", "birds", "birdsong", "chirp", "chirping", "seagull", "seagulls", "gull", "gulls",
              "pigeon", "pigeons", "crow", "crows", "duck", "ducks", "geese", "goose", "chicken", "chickens"},
             {"bird", "birds", "seagull", "pigeon", "duck", "goose", "chicken", "crow", "parrot", "swan"}),
    "car": ({"car", "cars", "traffic", "honk", "honking"}, {"car", "cars", "truck", "bus", "taxi", "van", "suv"}),
    "train": ({"train", "trains", "railway", "tram", "subway"}, {"train", "tram", "locomotive"}),
    "water": ({"water", "river", "stream", "sea", "ocean", "waves", "waterfall", "fountain", "splash", "splashing"},
              {"water", "ocean", "river", "lake", "sea", "wave", "waves", "fountain", "waterfall"}),
    "bell": ({"bell", "bells", "chime", "chimes"}, {"bell", "clock tower"}),
    "boat": ({"boat", "boats", "ship", "harbor", "harbour"}, {"boat", "boats", "ship", "sailboat"}),
    "airplane": ({"airplane", "aeroplane", "plane", "aircraft", "jet", "airport"}, {"airplane", "plane", "jet", "aircraft"}),
    "motorcycle": ({"motorcycle", "motorbike", "scooter", "moped"}, {"motorcycle", "scooter", "motorbike"}),
    "door": ({"door", "doors"}, {"door", "doors"}),
    "sink": ({"faucet", "tap", "sink", "dishes"}, {"faucet", "sink", "dishes"}),
    "toilet": ({"toilet", "flush", "flushing"}, {"toilet"}),
    "cat": ({"cat", "cats", "meow", "meowing", "purring"}, {"cat", "cats", "kitten"}),
    "farm_animal": ({"horse", "horses", "hooves", "cow", "cows", "sheep", "goat", "goats"},
                    {"horse", "horses", "cow", "cows", "sheep", "goat"}),
    "bicycle": ({"bicycle", "bike", "bikes", "cycling"}, {"bicycle", "bike", "bikes"}),
    "keyboard": ({"keyboard", "typing"}, {"keyboard", "laptop"}),
    "phone": ({"phone", "telephone", "ringtone", "cellphone"}, {"phone", "cellphone", "telephone"}),
}

COUNTABLE = ["car", "dog", "cat", "horse", "bus", "train", "boat", "bird", "umbrella", "bicycle", "airplane",
             "clock", "chair", "table", "tree", "window", "door", "motorcycle", "truck", "sheep", "cow"]

WORD_RE = re.compile(r"[a-z]+")


# --- downloads ------------------------------------------------------------

def download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    import requests  # installed with remotezip; ships its own CA bundle
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "abyl-benchmark/0.1"}) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(tmp, path)
    return path


def extract_from_remote_zip(url, member, raw_dir):
    """Pull one member out of a remote zip with HTTP range reads (no full download)."""
    path = os.path.join(raw_dir, member)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    from remotezip import RemoteZip
    os.makedirs(raw_dir, exist_ok=True)
    with RemoteZip(url) as z:
        z.extract(member, raw_dir)
    return path


# --- source loading -------------------------------------------------------

def stable_frac(key):
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 10000 / 10000.0


def compact_gqa(questions, graphs, image_ids):
    """Per-image records with only what the generators need."""
    images = {}
    for iid in image_ids:
        g = graphs.get(iid)
        if g is None:
            continue
        objects = {}
        for oid, o in g["objects"].items():
            objects[oid] = (o["name"], sorted(a for a in o.get("attributes", []) if a in COLORS))
        images[iid] = {"id": iid, "objects": objects, "names": {n for n, _ in objects.values()}, "questions": []}
    for qid, q in questions.items():
        rec = images.get(q["imageId"])
        if rec is None:
            continue
        obj_ids = set()
        for v in q.get("annotations", {}).get("question", {}).values():
            obj_ids.update(x.strip() for x in str(v).split(","))
        rec["questions"].append({
            "qid": qid, "question": q["question"], "answer": q["answer"],
            "structural": q["types"]["structural"], "semantic": q["types"]["semantic"],
            "obj_ids": sorted(o for o in obj_ids if o in rec["objects"]),
        })
    return {k: v for k, v in images.items() if len(v["questions"]) >= 3}


def load_gqa(cfg, rng):
    """Returns {'train': images, 'val': images, 'test': images} with disjoint image ids."""
    sg_val = json.load(open(extract_from_remote_zip(GQA_SG_ZIP, "val_sceneGraphs.json", cfg.raw_dir)))
    q_val = json.load(open(extract_from_remote_zip(GQA_Q_ZIP, "val_balanced_questions.json", cfg.raw_dir)))
    val_ids = sorted({q["imageId"] for q in q_val.values()})

    if cfg.smoke:  # carve all three splits out of GQA val
        ids = {"train": [], "val": [], "test": []}
        for iid in val_ids:
            f = stable_frac(iid)
            ids["train" if f < 0.6 else "val" if f < 0.7 else "test"].append(iid)
        allimg = compact_gqa(q_val, sg_val, val_ids)
        return {s: {i: allimg[i] for i in v if i in allimg} for s, v in ids.items()}

    out = {}
    val_part = [i for i in val_ids if stable_frac(i) < cfg.val_image_frac]
    test_part = [i for i in val_ids if stable_frac(i) >= cfg.val_image_frac]
    out["val"] = compact_gqa(q_val, sg_val, val_part)
    out["test"] = compact_gqa(q_val, sg_val, test_part)
    del q_val, sg_val

    q_tr = json.load(open(extract_from_remote_zip(GQA_Q_ZIP, "train_balanced_questions.json", cfg.raw_dir)))
    tr_ids = sorted({q["imageId"] for q in q_tr.values()})
    tr_ids = rng.sample(tr_ids, min(cfg.max_train_images, len(tr_ids)))
    sg_tr = json.load(open(extract_from_remote_zip(GQA_SG_ZIP, "train_sceneGraphs.json", cfg.raw_dir)))
    out["train"] = compact_gqa(q_tr, sg_tr, tr_ids)
    del q_tr, sg_tr
    return out


def words(text):
    return set(WORD_RE.findall(str(text).lower()))


def load_clotho(cfg):
    """Returns {'train'|'val'|'test': {file_name: clip}} following Clotho-AQA's own split."""
    raw = os.path.join(cfg.raw_dir, "clotho")
    meta = pd.read_csv(download(AQA_URL.format(name="clotho_aqa_metadata.csv"), os.path.join(raw, "clotho_aqa_metadata.csv")))
    keywords = {r.file_name: set(str(r.keywords).lower().replace("-", " ").split(";")) for r in meta.itertuples()}
    caps = pd.concat([pd.read_csv(download(CAPS_URL.format(split=s), os.path.join(raw, f"captions_{s}.csv")))
                      for s in ("development", "validation", "evaluation")])
    captions = {r.file_name: [getattr(r, f"caption_{i}") for i in range(1, 6)] for r in caps.itertuples()}

    out = {}
    for split in ("train", "val", "test"):
        d = pd.read_csv(download(AQA_URL.format(name=f"clotho_aqa_{split}.csv"), os.path.join(raw, f"clotho_aqa_{split}.csv")))
        d["answer"] = d["answer"].astype(str).str.strip().str.lower()
        d["QuestionText"] = d["QuestionText"].astype(str).str.strip()
        clips = {}
        for (fn, qtext), grp in d.groupby(["file_name", "QuestionText"]):
            ans, n = collections.Counter(grp["answer"]).most_common(1)[0]
            if n < 2:  # no majority among the 3 annotators
                continue
            clip = clips.setdefault(fn, {"id": fn, "questions": [], "seen": set()})
            key = qtext.lower().rstrip("?")
            if key in clip["seen"]:
                continue
            clip["seen"].add(key)
            q = qtext[0].upper() + qtext[1:]
            clip["questions"].append({"question": q if q.endswith("?") else q + "?", "answer": ans})
        for fn, clip in clips.items():
            del clip["seen"]
            caps_fn = captions.get(fn)
            cats = set()
            for cat, (snd_words, _) in SOUND_CATEGORIES.items():
                if caps_fn is not None:
                    if sum(bool(words(c) & snd_words) for c in caps_fn) >= 2:
                        cats.add(cat)
                elif keywords.get(fn, set()) & snd_words:
                    cats.add(cat)
            clip["cats"] = cats
            clip["doc"] = " ".join(map(str, caps_fn or [])) + " " + " ".join(sorted(keywords.get(fn, set())))
        out[split] = {k: v for k, v in clips.items() if v["questions"]}
    return out


def load_scienceqa(cfg):
    """Text-only ScienceQA items per split, formatted as multiple choice with letter answers."""
    out = {}
    for ours, theirs in (("train", "train"), ("val", "validation"), ("test", "test")):
        path = download(SQA_URL.format(split=theirs), os.path.join(cfg.raw_dir, "scienceqa", f"{theirs}.parquet"))
        d = pd.read_parquet(path, columns=["image", "question", "choices", "answer", "hint", "subject"])
        d = d[d["image"].isna()]
        items = []
        for i, r in enumerate(d.itertuples()):
            choices = list(r.choices) if not isinstance(r.choices, str) else ast.literal_eval(r.choices)
            letters = "ABCDE"[: len(choices)]
            opts = " ".join(f"({l}) {c}" for l, c in zip(letters, choices))
            ctx = f"Context: {r.hint.strip()}\n" if isinstance(r.hint, str) and r.hint.strip() else ""
            items.append({"id": f"sqa-{theirs}-{i}", "question": f"{ctx}{r.question}\nOptions: {opts}\nAnswer with the letter.",
                          "answer": letters[int(r.answer)]})
        out[ours] = items
    return out


def image_categories(img):
    return {cat for cat, (_, obj_names) in SOUND_CATEGORIES.items() if img["names"] & obj_names}


# --- session building -----------------------------------------------------

def mmss(sec):
    return f"{sec // 60}:{sec % 60:02d}"


def article(name):
    return "an" if name[0] in "aeiou" else "a"


class SessionBuilder:
    def __init__(self, cfg, split, images, clips, sqa, rng, neighbors=None):
        self.cfg, self.split, self.rng = cfg, split, rng
        self.images, self.clips, self.sqa = images, clips, sqa
        self.image_ids, self.clip_ids = sorted(images), sorted(clips)
        for img in images.values():
            img["cats"] = image_categories(img)
        self.img_by_cat = collections.defaultdict(list)
        for iid, img in images.items():
            for c in img["cats"]:
                self.img_by_cat[c].append(iid)
        self.clip_by_cat = collections.defaultdict(list)
        for cid, clip in clips.items():
            for c in clip["cats"]:
                self.clip_by_cat[c].append(cid)
        self.mh_cats = sorted(c for c in SOUND_CATEGORIES if self.img_by_cat[c] and self.clip_by_cat[c])
        self.neighbors = neighbors  # {'img': {id: [ids]}, 'clip': {id: [ids]}} for the matched split
        self.counter = 0

    # media selection
    def _sample_excluding(self, pool, n, taken, bad_cats, attr):
        out, tries = [], 0
        while len(out) < n and tries < 2000:
            tries += 1
            x = self.rng.choice(pool)
            rec = attr[x]
            if x in taken or x in out or rec["cats"] & bad_cats:
                continue
            out.append(x)
        return out if len(out) == n else None

    def _color_of(self, img, cat):
        names = SOUND_CATEGORIES[cat][1]
        cols = set()
        for name, c in img["objects"].values():
            if name in names:
                if len(c) != 1:
                    return None
                cols.add(c[0])
        return cols.pop() if len(cols) == 1 else None

    def pick_media(self, n_img, n_seg, n_multihop=0, matched=False):
        specs, imgs, clips, used_cats = [], [], [], set()
        for c in self.rng.sample(self.mh_cats, len(self.mh_cats)):
            if len(specs) == n_multihop:
                break
            if c in used_cats:  # an already-chosen photo or segment would also match c
                continue
            cand_i = [i for i in self.img_by_cat[c] if not (self.images[i]["cats"] & used_cats)]
            cand_c = [k for k in self.clip_by_cat[c] if not (self.clips[k]["cats"] & used_cats)]
            if not cand_i or not cand_c:
                continue
            iid, cid = self.rng.choice(cand_i), self.rng.choice(cand_c)
            if self.images[iid]["cats"] & {s["cat"] for s in specs} or self.clips[cid]["cats"] & {s["cat"] for s in specs}:
                continue
            specs.append({"cat": c, "image": iid, "clip": cid, "color": self._color_of(self.images[iid], c)})
            imgs.append(iid)
            clips.append(cid)
            used_cats |= self.images[iid]["cats"] | self.clips[cid]["cats"]
        if len(specs) < n_multihop:
            return None
        bad = {s["cat"] for s in specs}
        if matched:
            seed_i = self.rng.choice(self.image_ids)
            seed_c = self.rng.choice(self.clip_ids)
            imgs = [seed_i] + self.rng.sample(self.neighbors["img"][seed_i], n_img - 1)
            clips = [seed_c] + self.rng.sample(self.neighbors["clip"][seed_c], n_seg - 1)
        else:
            more_i = self._sample_excluding(self.image_ids, n_img - len(imgs), set(imgs), bad, self.images)
            more_c = self._sample_excluding(self.clip_ids, n_seg - len(clips), set(clips), bad, self.clips)
            if more_i is None or more_c is None:
                return None
            imgs, clips = imgs + more_i, clips + more_c
        self.rng.shuffle(imgs)
        self.rng.shuffle(clips)
        for s in specs:
            s["img_slot"], s["seg_slot"] = imgs.index(s["image"]), clips.index(s["clip"])
        return imgs, clips, specs

    # turn generators: each returns a turn dict or None
    def t_image_named(self, S):
        k = self.rng.randrange(len(S["images"]))
        q = self._fresh(S, self.images[S["images"][k]]["questions"], lambda q: q["qid"])
        if q is None:
            return None
        return self._turn("image_named", f"About photo {k + 1}: {q['question']}", q["answer"], [["img", k]],
                          {"gqa_qid": q["qid"]})

    def t_image_ambiguous(self, S):
        order = list(range(len(S["images"])))
        self.rng.shuffle(order)
        for k in order:
            img = self.images[S["images"][k]]
            others = set().union(*[self.images[i]["names"] for j, i in enumerate(S["images"]) if j != k]) if len(order) > 1 else set()
            cands = [q for q in img["questions"]
                     if q["structural"] in ("query", "choose") and q["semantic"] != "global" and q["obj_ids"]
                     and not ({img["objects"][o][0] for o in q["obj_ids"]} & others)
                     and q["qid"] not in S["_used"]]
            if cands:
                q = self.rng.choice(cands)
                S["_used"].add(q["qid"])
                return self._turn("image_ambiguous", q["question"], q["answer"], [["img", k]], {"gqa_qid": q["qid"]})
        return None

    def t_audio_segment(self, S):
        j = self.rng.randrange(len(S["segments"]))
        clip_id = S["segments"][j]
        q = self._fresh(S, self.clips[clip_id]["questions"], lambda q: clip_id + "|" + q["question"])
        if q is None:
            return None
        a, b = j * self.cfg.seg_seconds, (j + 1) * self.cfg.seg_seconds
        return self._turn("audio_segment", f"In the recording, between {mmss(a)} and {mmss(b)}: {q['question']}",
                          q["answer"], [["aud", j]], {"clip": clip_id})

    def t_text_only(self, S):
        q = self._fresh(S, self.sqa, lambda q: q["id"])
        if q is None:
            return None
        return self._turn("text_only", q["question"], q["answer"], [], {"sqa_id": q["id"]})

    def t_multihop(self, S):
        specs = [s for s in S["_mh"] if not s.get("done")]
        if not specs:
            return None
        s = specs[0]
        s["done"] = True
        a, b = s["seg_slot"] * self.cfg.seg_seconds, (s["seg_slot"] + 1) * self.cfg.seg_seconds
        lead = f"One of the photos shows what is making the sound between {mmss(a)} and {mmss(b)} in the recording."
        if s["color"]:
            text, ans, kind = f"{lead} What colour is it?", s["color"], "color"
        else:
            text, ans, kind = f"{lead} Which photo is it? Answer with the photo number.", str(s["img_slot"] + 1), "which"
        return self._turn("multihop", text, ans, [["aud", s["seg_slot"]], ["img", s["img_slot"]]],
                          {"category": s["cat"], "variant": kind, "clip": s["clip"], "image": s["image"]})

    def t_global_count(self, S):
        if len(S["images"]) < 2:
            return None
        def has(i, n):
            return bool(self.images[i]["names"] & {n, n + "s"})
        present = [n for n in COUNTABLE if any(has(i, n) for i in S["images"])]
        name = self.rng.choice(present) if present and self.rng.random() < 0.8 else self.rng.choice(COUNTABLE)
        count = sum(has(i, name) for i in S["images"])
        return self._turn("global_count", f"In how many of the photos is there {article(name)} {name}? Answer with a number.",
                          str(count), [["img", k] for k in range(len(S["images"]))], {"object": name})

    def _fresh(self, S, pool, key):
        cands = [q for q in pool if key(q) not in S["_used"]]
        if not cands:
            return None
        q = self.rng.choice(cands)
        S["_used"].add(key(q))
        return q

    def _turn(self, ttype, question, answer, targets, meta):
        return {"type": ttype, "question": question, "answer": answer, "targets": targets, "meta": meta, "focus": True}

    def build(self, n_img, n_seg, plan, n_multihop=0, matched=False, focus_types=None):
        media = self.pick_media(n_img, n_seg, n_multihop, matched)
        if media is None:
            return None
        imgs, clips, specs = media
        S = {"images": imgs, "segments": clips, "_used": set(), "_mh": specs}
        gens = {"image_named": self.t_image_named, "image_ambiguous": self.t_image_ambiguous,
                "audio_segment": self.t_audio_segment, "text_only": self.t_text_only,
                "multihop": self.t_multihop, "global_count": self.t_global_count}
        turns = []
        for ttype in plan:
            t = gens[ttype](S) or self.t_image_named(S) or self.t_audio_segment(S)
            if t is None:
                continue
            if focus_types is not None:
                t["focus"] = t["type"] in focus_types
            t["turn"] = len(turns)
            turns.append(t)
        if not turns or (focus_types is not None and not any(t["focus"] for t in turns)):
            return None
        self.counter += 1
        return {"session_id": f"{self.split}-{self.counter:06d}", "split": self.split, "n_img": n_img, "n_seg": n_seg,
                "n_slots": n_img + n_seg, "images": imgs, "segments": clips, "turns": turns}


TRAIN_WEIGHTS = {"image_named": 0.25, "image_ambiguous": 0.2, "audio_segment": 0.3, "text_only": 0.12, "global_count": 0.08}


def plan_mixed(rng, cfg, n_img):
    n = rng.randint(cfg.turns_min, cfg.turns_max)
    weights = dict(TRAIN_WEIGHTS)
    if n_img < 2:
        weights.pop("global_count")
    kinds, w = zip(*weights.items())
    plan = list(rng.choices(kinds, weights=w, k=n))
    n_mh = 1 if n_img >= 2 and rng.random() < 0.5 else 0
    if n_mh:
        plan[rng.randrange(n)] = "multihop"
    return plan, n_mh


def generate_split(builder, cfg, rng, kind, target, level=None):
    """kind: mixed | ambiguous | multihop | matched | breakeven. target = focus turns (or sessions for train)."""
    sessions, focus = [], 0
    attempts = 0
    while focus < target and attempts < target * 50:
        attempts += 1
        if kind == "mixed":
            n_img, n_seg = rng.choice(cfg.configs)
            plan, n_mh = plan_mixed(rng, cfg, n_img)
            s = builder.build(n_img, n_seg, plan, n_mh)
        elif kind == "ambiguous":
            n_img, n_seg = rng.choice(cfg.configs[1:])
            plan = ["image_ambiguous"] * rng.randint(cfg.turns_min, cfg.turns_max)
            s = builder.build(n_img, n_seg, plan, focus_types={"image_ambiguous"})
        elif kind == "multihop":
            n_img, n_seg = rng.choice(cfg.configs[1:])
            n_mh = 2 if n_img == 4 else 1
            filler = rng.choices(["image_named", "audio_segment", "text_only"], k=rng.randint(2, 3))
            plan = filler + ["multihop"] * n_mh
            rng.shuffle(plan)
            s = builder.build(n_img, n_seg, plan, n_mh, focus_types={"multihop"})
        elif kind == "matched":
            n_img, n_seg = rng.choice(cfg.configs)
            plan = rng.choices(["image_named", "audio_segment"], k=rng.randint(cfg.turns_min, cfg.turns_max))
            s = builder.build(n_img, n_seg, plan, matched=True)
        elif kind == "breakeven":
            n_img, n_seg = cfg.configs[-1]
            plan = ["global_count" if rng.random() < level else rng.choice(["image_named", "audio_segment"])
                    for _ in range(rng.randint(cfg.turns_min, cfg.turns_max))]
            s = builder.build(n_img, n_seg, plan)
        else:
            raise ValueError(kind)
        if s is None:
            continue
        sessions.append(s)
        focus += sum(t["focus"] for t in s["turns"])
    return sessions


def build_neighbors(images, clips, k=30):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors

    def nn(ids, docs):
        x = TfidfVectorizer(min_df=2).fit_transform(docs)
        knn = NearestNeighbors(n_neighbors=min(k + 1, len(ids)), metric="cosine").fit(x)
        _, idx = knn.kneighbors(x)
        return {ids[i]: [ids[j] for j in row if j != i][:k] for i, row in enumerate(idx)}

    img_ids, clip_ids = sorted(images), sorted(clips)
    return {"img": nn(img_ids, [" ".join(sorted(images[i]["names"])) for i in img_ids]),
            "clip": nn(clip_ids, [clips[c]["doc"] for c in clip_ids])}


# --- checks and outputs ---------------------------------------------------

def keyword_slot_check(train_sessions, test_sessions):
    """Can question text alone pick the image slot on ambiguous turns? Should be near chance."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    def rows(sessions):
        xs, ys, chance = [], [], []
        for s in sessions:
            for t in s["turns"]:
                if t["type"] == "image_ambiguous" and t["focus"]:
                    xs.append(t["question"])
                    ys.append(t["targets"][0][1])
                    chance.append(1.0 / s["n_img"])
        return xs, ys, chance

    xtr, ytr, _ = rows(train_sessions)
    xte, yte, chance = rows(test_sessions)
    if len(set(ytr)) < 2 or not xte:
        return None
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(xtr), ytr)
    acc = float(np.mean(clf.predict(vec.transform(xte)) == np.array(yte)))
    return {"keyword_slot_acc": round(acc, 4), "chance": round(float(np.mean(chance)), 4), "n_test": len(xte)}


def write_jsonl(path, sessions):
    with open(path, "w") as f:
        for s in sessions:
            f.write(json.dumps(s) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_stats(sessions):
    turns = [t for s in sessions for t in s["turns"]]
    focus = [t for t in turns if t["focus"]]
    return {
        "sessions": len(sessions), "turns": len(turns), "focus_turns": len(focus),
        "by_type": dict(collections.Counter(t["type"] for t in focus)),
        "by_slots": dict(collections.Counter(str(s["n_slots"]) for s in sessions)),
        "multihop_variants": dict(collections.Counter(t["meta"]["variant"] for t in focus if t["type"] == "multihop")),
        "top_answers": collections.Counter(t["answer"] for t in focus).most_common(8),
        "unique_images": len({i for s in sessions for i in s["images"]}),
        "unique_clips": len({c for s in sessions for c in s["segments"]}),
    }


def build_all(cfg):
    cfg.scaled_for_smoke()
    rng = random.Random(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)

    print("loading GQA ...")
    gqa = load_gqa(cfg, rng)
    print({k: len(v) for k, v in gqa.items()}, "images")
    print("loading Clotho-AQA ...")
    clotho = load_clotho(cfg)
    print({k: len(v) for k, v in clotho.items()}, "clips")
    print("loading ScienceQA ...")
    sqa = load_scienceqa(cfg)
    print({k: len(v) for k, v in sqa.items()}, "text-only questions")

    splits = {}
    b_train = SessionBuilder(cfg, "train", gqa["train"], clotho["train"], sqa["train"], rng)
    splits["train"], attempts = [], 0
    while len(splits["train"]) < cfg.n_train_sessions and attempts < cfg.n_train_sessions * 20:
        attempts += 1
        n_img, n_seg = rng.choice(cfg.configs)
        plan, n_mh = plan_mixed(rng, cfg, n_img)
        s = b_train.build(n_img, n_seg, plan, n_mh)
        if s:
            splits["train"].append(s)

    b_val = SessionBuilder(cfg, "val", gqa["val"], clotho["val"], sqa["val"], rng)
    splits["val"] = generate_split(b_val, cfg, rng, "mixed", cfg.val_questions)

    neighbors = build_neighbors(gqa["test"], clotho["test"])
    b_test = SessionBuilder(cfg, "test", gqa["test"], clotho["test"], sqa["test"], rng, neighbors)
    for kind, target in (("mixed", cfg.mixed_questions), ("ambiguous", cfg.ambiguous_questions),
                         ("multihop", cfg.multihop_questions), ("matched", cfg.matched_questions)):
        b_test.split = f"test_{kind}"
        b_test.counter = 0
        splits[f"test_{kind}"] = generate_split(b_test, cfg, rng, kind, target)
    for level in cfg.breakeven_levels:
        name = f"test_breakeven_p{int(level * 100):03d}"
        b_test.split, b_test.counter = name, 0
        splits[name] = generate_split(b_test, cfg, rng, "breakeven", cfg.breakeven_questions_per_level, level)

    hashes, stats = {}, {"config": asdict(cfg), "splits": {}}
    for name, sessions in splits.items():
        path = os.path.join(cfg.out_dir, f"sessions_{name}.jsonl")
        write_jsonl(path, sessions)
        stats["splits"][name] = split_stats(sessions)
        if name.startswith("test"):
            hashes[os.path.basename(path)] = sha256(path)
        focus = [(s, t) for s in sessions for t in s["turns"] if t["focus"]]
        sample = rng.sample(focus, min(cfg.audit_rows, len(focus)))
        with open(os.path.join(cfg.out_dir, f"audit_{name}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["session_id", "turn", "type", "question", "answer", "targets", "images", "segments", "meta",
                        "ok (y/n)", "note"])
            for s, t in sample:
                w.writerow([s["session_id"], t["turn"], t["type"], t["question"], t["answer"], json.dumps(t["targets"]),
                            " ".join(s["images"]), " | ".join(s["segments"]), json.dumps(t["meta"]), "", ""])

    images_needed, clips_needed = {}, {}
    for name, sessions in splits.items():
        src = "train" if name == "train" and not cfg.smoke else "val"
        for s in sessions:
            for i in s["images"]:
                images_needed[i] = src
            for c in s["segments"]:
                clips_needed[c] = "train" if name == "train" else "val" if name == "val" else "test"
    pd.DataFrame(sorted(images_needed.items()), columns=["image_id", "gqa_split"]).to_csv(
        os.path.join(cfg.out_dir, "manifest_images.csv"), index=False)
    all_clips = {**clotho["train"], **clotho["val"], **clotho["test"]}
    pd.DataFrame([(c, sp, ";".join(sorted(all_clips[c]["cats"]))) for c, sp in sorted(clips_needed.items())],
                 columns=["file_name", "aqa_split", "cats"]).to_csv(os.path.join(cfg.out_dir, "manifest_clips.csv"), index=False)

    # Extra material for the preview pilot (01d) and later training: object names per photo, and every
    # "ambiguous-eligible" question on train/val photos (never test photos).
    all_imgs = {**gqa["train"], **gqa["val"], **gqa["test"]}
    json.dump({i: sorted(all_imgs[i]["names"]) for i in sorted(images_needed)},
              open(os.path.join(cfg.out_dir, "image_objects.json"), "w"))
    for name in ("train", "val"):
        used = sorted({i for s in splits[name] for i in s["images"]})
        with open(os.path.join(cfg.out_dir, f"ambiguous_pool_{name}.jsonl"), "w") as f:
            for iid in used:
                img = all_imgs[iid]
                for q in img["questions"]:
                    if q["structural"] in ("query", "choose") and q["semantic"] != "global" and q["obj_ids"]:
                        f.write(json.dumps({"qid": q["qid"], "image": iid, "question": q["question"], "answer": q["answer"],
                                            "ref_names": sorted({img["objects"][o][0] for o in q["obj_ids"]})}) + "\n")

    stats["keyword_check"] = keyword_slot_check(splits["train"], splits["test_ambiguous"])
    tr_imgs = {i for s in splits["train"] for i in s["images"]}
    te_imgs = {i for n, ss in splits.items() if n.startswith("test") for s in ss for i in s["images"]}
    va_imgs = {i for s in splits["val"] for i in s["images"]}
    tr_clips = {c for s in splits["train"] for c in s["segments"]}
    te_clips = {c for n, ss in splits.items() if n.startswith("test") for s in ss for c in s["segments"]}
    kc = stats["keyword_check"] or {}
    stats["gate1"] = {
        "train_sessions_ge_5000": len(splits["train"]) >= 5000,
        "no_image_overlap_train_test": not (tr_imgs & te_imgs),
        "no_image_overlap_val_test": not (va_imgs & te_imgs),
        "no_clip_overlap_train_test": not (tr_clips & te_clips),
        "keyword_near_chance": bool(kc) and kc["keyword_slot_acc"] <= kc["chance"] + 0.05,
        "audit_agreement_ge_90": "pending: fill the audit_*.csv files by hand",
        "preview_pilot": "pending: notebook 01c",
    }
    stats["media"] = {"images": len(images_needed), "clips": len(clips_needed)}
    json.dump(stats, open(os.path.join(cfg.out_dir, "stats.json"), "w"), indent=2, default=str)
    json.dump(hashes, open(os.path.join(cfg.out_dir, "test_hashes.json"), "w"), indent=2)
    return stats


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="benchmark")
    p.add_argument("--raw_dir", default="raw")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    st = build_all(Config(out_dir=a.out_dir, raw_dir=a.raw_dir, smoke=a.smoke))
    print(json.dumps({k: st[k] for k in ("gate1", "keyword_check", "media")}, indent=2, default=str))
    for name, s in st["splits"].items():
        print(name, {k: s[k] for k in ("sessions", "focus_turns", "by_type", "by_slots")})
