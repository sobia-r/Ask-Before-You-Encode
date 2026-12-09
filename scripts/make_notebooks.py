"""Generate self-contained Kaggle notebooks from the modules in src/abyl.

Kaggle notebooks cannot import this repo, so each notebook embeds its module
with %%writefile. Edit src/abyl/*.py, then rerun:  python scripts/make_notebooks.py
"""
import json
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def module_cell(name):
    src = open(os.path.join(ROOT, "src", "abyl", f"{name}.py")).read()
    return code(f"%%writefile {name}.py\n{src}")


KAGGLE_USER = os.environ.get("KAGGLE_USERNAME", "your-kaggle-username")


def write(nb_name, cells, slug, gpu=False, sources=(), datasets=()):
    """Write notebooks/<nb_name> and a Kaggle job folder kaggle/<slug>/ ready for `kaggle kernels push`."""
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    path = os.path.join(ROOT, "notebooks", nb_name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
    job = os.path.join(ROOT, "kaggle", slug)
    os.makedirs(job, exist_ok=True)
    with open(os.path.join(job, nb_name), "w") as f:
        json.dump(nb, f, indent=1)
    meta = {"id": f"{KAGGLE_USER}/{slug}", "title": slug, "code_file": nb_name, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": [d if "/" in d else f"{KAGGLE_USER}/{d}" for d in datasets], "competition_sources": [], "model_sources": [],
            "kernel_sources": [f"{KAGGLE_USER}/{s}" for s in sources]}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"  # GPU T4 x2
    with open(os.path.join(job, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote", path, "and", job)


def nb_01a():
    write("01a_build_questions.ipynb", slug="abyl-01a-build-questions", cells=[
        md("""
# 01a · Build the benchmark (CPU only)

Builds the multi-attachment, multi-turn sessions for **Ask Before You Look**: up to 4 GQA photos and one long
recording of up to 8 Clotho segments per session. Every question carries the slots it needs.

**Kaggle settings:** Accelerator **None** (CPU — uses no GPU quota) · Internet **On**.
Expected run time: about 20–40 min, mostly downloading and parsing GQA's 812 MB train question file.

**Outputs** (in `/kaggle/working/benchmark`, about 50 MB):
`sessions_<split>.jsonl`, `manifest_images.csv`, `manifest_clips.csv`, `audit_<split>.csv`, `stats.json`, `test_hashes.json`.

Raw downloads go to `/tmp` so they are not saved with the notebook output.
"""),
        code("!pip install -q remotezip==0.12.6"),
        module_cell("build_benchmark"),
        md("Set `SMOKE = True` for a 3-minute dry run on GQA val only. Use `False` for the real benchmark."),
        code("""
import json
import sys
import shutil
from build_benchmark import Config, build_all

SMOKE = False
cfg = Config(out_dir="/kaggle/working/benchmark", raw_dir="/tmp/abyl_raw", smoke=SMOKE)
stats = build_all(cfg)
shutil.rmtree(cfg.raw_dir, ignore_errors=True)
"""),
        code("""
print(json.dumps({k: stats[k] for k in ("gate1", "keyword_check", "media")}, indent=2, default=str))
for name, s in stats["splits"].items():
    print(f"{name:24s} sessions={s['sessions']:5d} focus={s['focus_turns']:5d} slots={s['by_slots']} types={s['by_type']}")
"""),
        code("""
import random
sessions = [json.loads(l) for l in open("/kaggle/working/benchmark/sessions_test_multihop.jsonl")]
for s in random.sample(sessions, 3):
    print(s["session_id"], "photos:", s["images"])
    for t in s["turns"]:
        print(("  * " if t["focus"] else "    ") + t["question"][:120], "->", t["answer"], t["targets"])
"""),
        md("""
## Next steps

1. Notebooks 01b–01d read this notebook's output directly (attached as a notebook input).
2. Check that `test_hashes.json` matches the copy in the project's `data/benchmark/` folder.
3. Download the `audit_*.csv` files. Two people each mark 100 rows per split `ok (y/n)`; Gate 1 needs ≥ 90% agreement.
   Notebook 01b fetches the photos and clips, so do the audit after it runs.
4. Keep `test_hashes.json`: the test files must not change after this point.
"""),
    ])


FIND_INPUT = '''
import glob, os
def find_input(marker):
    """Locate an attached Kaggle dataset by a file it contains (mount paths vary)."""
    hits = glob.glob(f"/kaggle/input/**/{marker}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"attach the dataset that contains {marker} (Add Input in the right panel)")
    return os.path.dirname(hits[0])
'''


def nb_01b():
    write("01b_fetch_media.ipynb", slug="abyl-01b-fetch-media", sources=["abyl-01a-build-questions"], cells=[
        md("""
# 01b · Fetch photos and clips (CPU only)

Downloads only the ~11.8k GQA photos and ~2k Clotho clips the benchmark uses, out of archives of 21.8 GB and 3.1 GB,
with HTTP range reads. Photos are resized to max side 512; clips become 16 kHz mono 16-bit WAV.

**Kaggle settings:** Accelerator **None** · Internet **On** · Input: the output of notebook **01a** (attached as a notebook input).
Expected run time: roughly 30–60 min. It is resumable: if the session stops, run it again and finished files are skipped.

**Outputs** (`/kaggle/working/media`, about 2–3 GB): `images/`, `audio/`, `fetch_failures.json`,
and `audit_<split>.html` pages for the hand-check.
"""),
        code("!pip install -q remotezip==0.12.6"),
        module_cell("fetch_media"),
        code(FIND_INPUT + '''
import json
import sys
from fetch_media import FetchConfig, fetch_all

cfg = FetchConfig(bench_dir=find_input("manifest_images.csv"), out_dir="/kaggle/working/media", workers=4)
failed = fetch_all(cfg)
print({k: len(v) for k, v in failed.items()}, "failures")
'''),
        md("""
## Next steps

1. If any failures are listed, run the fetch cell again (it only retries what is missing).
2. Notebook 01c reads this notebook's output directly (attached as a notebook input).
3. Download the `audit_*.html` pages, view them in a browser, and mark the matching `audit_*.csv` rows (Gate 1: ≥ 90% agreement).
"""),
    ])


def nb_01b2():
    write("01b2_fetch_missing.ipynb", slug="abyl-01b2-fetch-missing", sources=["abyl-01b-fetch-media"], cells=[
        md("""
# 01b2 · Fetch what 01b missed (CPU only)

01b got 11,602 of 11,795 photos and 1,965 of 1,966 clips. The rest failed because the GQA server answered 503 (busy),
plus one clip whose name is spelled with accents in the archive. This notebook fetches only those items, one at a time
with pauses, and writes them to `/kaggle/working/media_patch` under the manifest's names. 01c reads both folders.

**Kaggle settings:** Accelerator **None** · Internet **On** · Input: output of **01b**. Expected time: about 10 min.
"""),
        code("!pip install -q remotezip==0.12.6"),
        module_cell("fetch_media"),
        code(FIND_INPUT + '''
import json, os, shutil
from fetch_media import fetch_missing

src = find_input("fetch_failures.json")
still = fetch_missing(os.path.join(src, "fetch_failures.json"), "/kaggle/working/media_patch")
os.makedirs("/kaggle/working/summary", exist_ok=True)
shutil.copy("/kaggle/working/media_patch/patch_failures.json", "/kaggle/working/summary/")
print({k: len(v) for k, v in still.items()}, "still missing")
'''),
    ])


def nb_01c(smoke=False):
    """smoke=True: same code on Kaggle CPU with 16 photos/clips, to catch library breakage before spending GPU time."""
    write("01c_cache_features_smoke.ipynb" if smoke else "01c_cache_features.ipynb",
          slug="abyl-01c-cache-smoke" if smoke else "abyl-01c-cache-features", gpu=not smoke,
          sources=["abyl-01a-build-questions", "abyl-01b-fetch-media", "abyl-01b2-fetch-missing"], cells=[
        md("""
# 01c · Cache encoder features (GPU T4)

Runs every frozen encoder once over the benchmark's photos and clips and stores fp16 arrays.
After this, no heavy encoder runs again: training and evaluation read these files.

**Kaggle settings:** Accelerator **GPU T4** · Internet **On** · Inputs: outputs of notebooks **01a**, **01b** and **01b2**.
Expected GPU time: about 20–40 min. Output: `/kaggle/working/features` (about 5 GB) plus `costs.json`
(FLOPs and T4 latency of each encoder and preview, used for the efficiency tables).
"""),
        module_cell("cache_features"),
        code(FIND_INPUT + '''
import json, sys, torch, transformers
from cache_features import CacheConfig, cache_all

SMOKE = ''' + str(smoke) + '''
print(sys.version, "torch", torch.__version__, "transformers", transformers.__version__)
device = "cpu" if SMOKE else "cuda"
if not SMOKE:
    print(torch.cuda.get_device_name(0))
cfg = CacheConfig(bench_dir=find_input("manifest_images.csv"),
                  media_dirs=(find_input("fetch_failures.json"), find_input("patch_failures.json")),
                  out_dir="/kaggle/working/features", device=device,
                  limit=16 if SMOKE else 0, num_workers=2 if SMOKE else 4)
costs = cache_all(cfg)
'''),
        code('''
import numpy as np, os
for f in sorted(os.listdir(cfg.out_dir)):
    if f.endswith(".npy"):
        a = np.load(os.path.join(cfg.out_dir, f), mmap_mode="r")
        sample = np.asarray(a[: min(64, len(a))], dtype=np.float32)
        print(f"{f:28s} {str(a.shape):22s} finite={np.isfinite(sample).all()} mean|x|={np.abs(sample).mean():.4f}")
import shutil
os.makedirs("/kaggle/working/summary", exist_ok=True)
for f in ("costs.json", "images_ids.txt", "clips_ids.txt"):
    shutil.copy(os.path.join(cfg.out_dir, f), "/kaggle/working/summary/")
'''),
    ])


def nb_01d():
    write("01d_preview_pilot.ipynb", slug="abyl-01d-preview-pilot",
          sources=["abyl-01a-build-questions", "abyl-01c-cache-features"], cells=[
        md("""
# 01d · Preview pilot (CPU only)

The cheap kill test for H4, run before any LLM training.

- **A.** Can a tiny model pick the right photo out of 4 from the cheap MobileNet previews alone?
  Gate 1 needs accuracy ≥ chance + 15 points (≥ 40%) on val photos. SigLIP-pooled is shown as an upper reference,
  and shuffled previews as a sanity control that must sit at chance.
- **B.** Which audio preview (EfficientAT or free log-mel stats) tells more about what a clip sounds like?

Never touches test photos or clips. **Kaggle settings:** Accelerator **None** · Internet **On** · Inputs: outputs of **01a** and **01c**.
"""),
        module_cell("preview_pilot"),
        code(FIND_INPUT + '''
import json
import sys
from preview_pilot import PilotConfig, run_pilot

cfg = PilotConfig(bench_dir=find_input("ambiguous_pool_train.jsonl"), feat_dir=find_input("images_ids.txt"),
                  out_dir="/kaggle/working/pilot", device="cpu")
res = run_pilot(cfg)
print(json.dumps({k: v for k, v in res.items() if k != "costs"}, indent=2))
print(json.dumps(res.get("costs", {}), indent=2))
import shutil, os
os.makedirs("/kaggle/working/summary", exist_ok=True)
shutil.copy("/kaggle/working/pilot/pilot_results.json", "/kaggle/working/summary/")
'''),
    ])


def nb_02a(smoke=False, seed=0, diag=False, resume=False):
    """Push model training. smoke=True: Kaggle CPU, 4 sessions, checks the full train+eval path for free.
    diag=True: shorter GPU run (alignment + 1 epoch, 100 val sessions) to check the model really uses the media."""
    tag = "smoke" if smoke else "diag4" if resume else "diag" if diag else f"seed{seed}"
    slug = f"abyl-02a-push-{tag}"
    settings = ("device='cpu', limit_sessions=4, epochs=1, batch_sessions=2, grad_accum=1, val_limit=2, warmup_steps=1, "
                "align_steps=3, align_batch=2, probe_every=1" if smoke else
                "device='cuda', epochs=1, val_limit=100, max_minutes=5 * 60, align_steps=0, "
                "init_from=os.path.join(find_input('aligned.pt'), 'aligned.pt')" if resume else
                "device='cuda', epochs=1, val_limit=100, max_minutes=5 * 60" if diag else
                f"device='cuda', seed={seed}, max_minutes=7 * 60")
    write(f"02a_train_push_{tag}.ipynb", slug=slug, gpu=not smoke,
          sources=["abyl-01a-build-questions", "abyl-01c-cache-features"] + (["abyl-02a-push-diag"] if resume else []), cells=[
        md(f"""
# 02a · Train the budget-randomized push model ({tag})

Qwen2.5-1.5B-Instruct (frozen, fp16) + LoRA r=16 + preview adapters + budget projectors. Every photo and audio
segment gets a random budget K ∈ {{0, 8, 16, 32, 64}} per session, so this one model serves every push-style baseline
and the oracle labelling. Ends with validation accuracy under four settings: all files at K=64, all at K=16,
previews only, and only the needed files at K=64.

**Kaggle settings:** {'Accelerator **None**' if smoke else 'Accelerator **GPU T4**'} · Internet **On** · Inputs: outputs of **01a** and **01c**.
"""),
        code("!pip uninstall -y -q torchao  # Kaggle's torchao 0.10 breaks current peft; we don't use it\n!pip install -q peft"),
        module_cell("data"),
        module_cell("model"),
        module_cell("train_push"),
        code(FIND_INPUT + f'''
import json, os, shutil, sys, torch, transformers, peft
print(sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
from train_push import TrainConfig, train

cfg = TrainConfig(bench_dir=find_input("sessions_train.jsonl"), feat_dir=find_input("images_ids.txt"),
                  out_dir="/kaggle/working/push", {settings})
# Kaggle throws away every output file of a run that ends in an error, so a crash must not end the
# notebook: print the traceback and finish normally, keeping aligned.pt and any checkpoints.
import traceback
os.makedirs("/kaggle/working/summary", exist_ok=True)
try:
    summary = train(cfg)
    print(json.dumps(summary["val"], indent=2))
except Exception:
    traceback.print_exc()
    open("/kaggle/working/summary/FAILED.txt", "w").write(traceback.format_exc())
if os.path.exists("/kaggle/working/push/summary.json"):
    shutil.copy("/kaggle/working/push/summary.json", "/kaggle/working/summary/")
'''),
    ])


def nb_02o(smoke=False):
    """Gate 0 for the Qwen2.5-Omni-3B backbone. smoke=True: Kaggle CPU, 3 questions, checks loading and the processor."""
    tag = "smoke" if smoke else "gpu"
    settings = "device='cpu', limit=3" if smoke else "device='cuda', limit=500"
    write(f"02o_omni_zeroshot_{tag}.ipynb", slug=f"abyl-02o-omni-zeroshot-{tag}", gpu=not smoke,
          sources=["abyl-01a-build-questions", "abyl-01b-fetch-media", "abyl-01b2-fetch-missing"], cells=[
        md(f"""
# 02o · Qwen2.5-Omni-3B zero-shot check ({tag})

Before training anything on the new backbone: ask val questions with no attachments, then with only the files
each question needs (photos at 448 / 224 / 112 px). Gate 0 passes if the photo gain is ≥ 10 points and the audio
gain is ≥ 5 points.

**Kaggle settings:** {'Accelerator **None**' if smoke else 'Accelerator **GPU T4**'} · Internet **On** · Inputs: outputs of **01a**, **01b**, **01b2**.
"""),
        module_cell("data"),
        module_cell("omni_zeroshot"),
        code(FIND_INPUT + f'''
import json, os, shutil, sys, traceback, torch, transformers
print(sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__)
from omni_zeroshot import ZeroShotConfig, run

cfg = ZeroShotConfig(bench_dir=find_input("sessions_val.jsonl"),
                     media_dirs=(find_input("fetch_failures.json"), find_input("patch_failures.json")),
                     out_dir="/kaggle/working/omni", {settings})
# A run that ends in an error loses all its files on Kaggle, so report the error and finish normally.
os.makedirs("/kaggle/working/summary", exist_ok=True)
try:
    run(cfg)
except Exception:
    traceback.print_exc()
    open("/kaggle/working/summary/FAILED.txt", "w").write(traceback.format_exc())
for f in ("zeroshot.json", "answers.jsonl"):
    if os.path.exists(os.path.join(cfg.out_dir, f)):
        shutil.copy(os.path.join(cfg.out_dir, f), "/kaggle/working/summary/")
'''),
    ])


def nb_02b(smoke=False):
    """Oracle labels with Qwen2.5-Omni-3B. smoke=True: Kaggle CPU, 2 questions."""
    tag = "smoke" if smoke else "gpu"
    settings = "device='cpu', n_questions=2" if smoke else "device='cuda', n_questions=6000, max_minutes=150"
    write(f"02b_omni_oracle_{tag}.ipynb", slug=f"abyl-02b-omni-oracle-{tag}", gpu=not smoke,
          sources=["abyl-01a-build-questions", "abyl-01b-fetch-media", "abyl-01b2-fetch-missing"], cells=[
        md(f"""
# 02b · Oracle labels with Qwen2.5-Omni-3B ({tag})

For sampled train questions, ask Omni with no files, then with the needed files at 16 / 64 / 256 photo tokens,
and save every answer with its confidence. The cheapest view that answers right becomes the request the
ask-then-look model learns to write.

**Kaggle settings:** {'Accelerator **None**' if smoke else 'Accelerator **GPU T4**'} · Internet **On** · Inputs: outputs of **01a**, **01b**, **01b2**.
"""),
        module_cell("data"),
        module_cell("omni_zeroshot"),
        module_cell("omni_oracle"),
        code(FIND_INPUT + f'''
import json, os, shutil, sys, traceback, torch, transformers
print(sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__)
from omni_oracle import OracleConfig, run

cfg = OracleConfig(bench_dir=find_input("sessions_train.jsonl"),
                   media_dirs=(find_input("fetch_failures.json"), find_input("patch_failures.json")),
                   out_dir="/kaggle/working/oracle", {settings})
# A run that ends in an error loses all its files on Kaggle, so report the error and finish normally.
os.makedirs("/kaggle/working/summary", exist_ok=True)
try:
    run(cfg)
except Exception:
    traceback.print_exc()
    open("/kaggle/working/summary/FAILED.txt", "w").write(traceback.format_exc())
for f in ("oracle_summary.json", "oracle_rows.jsonl"):
    if os.path.exists(os.path.join(cfg.out_dir, f)):
        shutil.copy(os.path.join(cfg.out_dir, f), "/kaggle/working/summary/")
'''),
    ])


def nb_03a(smoke=False, mini=False):
    """Ask-then-look model on Qwen2.5-Omni-3B. smoke=True: Kaggle CPU, 2 train rows (from the oracle smoke), 2 val questions.
    mini=True: ~10 min on the GPU (32 train rows, 10 val questions) to check the whole path; CPU training is too slow."""
    tag = "smoke" if smoke else "mini" if mini else "gpu"
    settings = ("device='cpu', limit_train=2, val_limit=2, grad_accum=1, warmup=1" if smoke else
                "device='cuda', limit_train=32, val_limit=10, grad_accum=4, warmup=2" if mini else
                "device='cuda', val_limit=500, max_minutes=300")
    oracle = "abyl-02b-omni-oracle-smoke" if smoke else "abyl-02b-omni-oracle-gpu"
    write(f"03a_pull_omni_{tag}.ipynb", slug=f"abyl-03a-pull-omni-{tag}", gpu=not smoke,
          sources=["abyl-01a-build-questions", "abyl-01b-fetch-media", "abyl-01b2-fetch-missing",
                   "abyl-01c-cache-features", oracle], cells=[
        md(f"""
# 03a · Ask-then-look model on Qwen2.5-Omni-3B ({tag})

The model sees word previews of every file, writes `LOOK: photo 2 @64, part 3` or answers directly, gets only
the requested files, then answers. LoRA training on the 02b oracle labels, then evaluation on the gate-0 val
questions with LoRA on (`pull`) and off (`prompted`).

**Kaggle settings:** {'Accelerator **None**' if smoke else 'Accelerator **GPU T4**'} · Internet **On** · Inputs: outputs of **01a**, **01b**, **01b2**, **01c**, **02b**.
"""),
        code("!pip uninstall -y -q torchao  # Kaggle's torchao 0.10 breaks current peft; we don't use it\n!pip install -q peft"),
        module_cell("data"),
        module_cell("omni_zeroshot"),
        module_cell("pull_omni"),
        code(FIND_INPUT + f'''
import json, os, shutil, sys, traceback, torch, transformers, peft
print(sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
from pull_omni import PullConfig, run

cfg = PullConfig(bench_dir=find_input("sessions_train.jsonl"), feat_dir=find_input("images_ids.txt"),
                 oracle_path=os.path.join(find_input("oracle_rows.jsonl"), "oracle_rows.jsonl"),
                 media_dirs=(find_input("fetch_failures.json"), find_input("patch_failures.json")),
                 out_dir="/kaggle/working/pull", {settings})
# A run that ends in an error loses all its files on Kaggle, so report the error and finish normally.
os.makedirs("/kaggle/working/summary", exist_ok=True)
try:
    summary = run(cfg)
    print(json.dumps(summary["val"], indent=2))
except Exception:
    traceback.print_exc()
    open("/kaggle/working/summary/FAILED.txt", "w").write(traceback.format_exc())
for f in ("pull_summary.json", "pull_answers.jsonl"):
    if os.path.exists(os.path.join(cfg.out_dir, f)):
        shutil.copy(os.path.join(cfg.out_dir, f), "/kaggle/working/summary/")
'''),
    ])


def nb_03b(mini=False):
    """Accuracy-vs-cost sweep of the trained 03a adapter plus encode-everything baselines (see pull_sweep.py).
    mini=True: 5 val questions on the GPU to check the whole path."""
    tag = "mini" if mini else "gpu"
    settings = "val_limit=5" if mini else "val_limit=500"
    write(f"03b_pull_sweep_{tag}.ipynb", slug=f"abyl-03b-pull-sweep-{tag}", gpu=True,
          sources=["abyl-01a-build-questions", "abyl-01b-fetch-media", "abyl-01b2-fetch-missing",
                   "abyl-01c-cache-features", "abyl-03a-pull-omni-gpu"], cells=[
        md(f"""
# 03b · Accuracy-vs-cost sweep of the ask-then-look model ({tag})

For each val question: how strongly the trained model wants to look, its answer without files, the files it
asks for, its answer at each photo size, its answer given the needed files, and untrained Omni with every
file encoded (448 px and 224 px). Any "ask if p_look >= tau, at size b" policy is then scored offline.

**Kaggle settings:** Accelerator **GPU T4** · Internet **On** · Inputs: outputs of **01a**, **01b**, **01b2**, **01c**, **03a (gpu)**.
"""),
        code("!pip uninstall -y -q torchao  # Kaggle's torchao 0.10 breaks current peft; we don't use it\n!pip install -q peft"),
        module_cell("data"),
        module_cell("omni_zeroshot"),
        module_cell("pull_omni"),
        module_cell("pull_sweep"),
        code(FIND_INPUT + f'''
import json, os, shutil, sys, traceback, torch, transformers, peft
print(sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
from pull_sweep import SweepConfig, run

cfg = SweepConfig(bench_dir=find_input("sessions_train.jsonl"), feat_dir=find_input("images_ids.txt"),
                  adapter_dir=find_input("adapter_config.json"),
                  media_dirs=(find_input("fetch_failures.json"), find_input("patch_failures.json")),
                  out_dir="/kaggle/working/sweep", {settings})
# A run that ends in an error loses all its files on Kaggle, so report the error and finish normally.
os.makedirs("/kaggle/working/summary", exist_ok=True)
try:
    run(cfg)
except Exception:
    traceback.print_exc()
    open("/kaggle/working/summary/FAILED.txt", "w").write(traceback.format_exc())
for f in ("sweep_rows.jsonl", "sweep_summary.json"):
    if os.path.exists(os.path.join(cfg.out_dir, f)):
        shutil.copy(os.path.join(cfg.out_dir, f), "/kaggle/working/summary/")
'''),
    ])



def nb_train(slug, title, settings, oracle="abyl-02b-omni-oracle-gpu"):
    """A 03c/03d training job: pull v3 (LoRA on the ask-then-look chats) or push (LoRA with every file attached),
    trained on the 02b oracle questions, then evaluated on the gate-0 val questions."""
    write(f"{slug.removeprefix('abyl-').replace('-', '_')}.ipynb", slug=slug, gpu=True,
          sources=["abyl-01a-build-questions", "abyl-01b-fetch-media", "abyl-01b2-fetch-missing",
                   "abyl-01c-cache-features", oracle], cells=[
        md(f"""
# {title}

Settings: `{settings}`

**Kaggle settings:** Accelerator **GPU T4** · Internet **On** · Inputs: outputs of **01a**, **01b**, **01b2**, **01c**, **02b**.
"""),
        code("!pip uninstall -y -q torchao  # Kaggle's torchao 0.10 breaks current peft; we don't use it\n!pip install -q peft"),
        module_cell("data"),
        module_cell("omni_zeroshot"),
        module_cell("pull_omni"),
        code(FIND_INPUT + f'''
import json, os, shutil, sys, traceback, torch, transformers, peft
print(sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
from pull_omni import PullConfig, run

cfg = PullConfig(bench_dir=find_input("sessions_train.jsonl"), feat_dir=find_input("images_ids.txt"),
                 oracle_path=os.path.join(find_input("oracle_rows.jsonl"), "oracle_rows.jsonl"),
                 media_dirs=(find_input("fetch_failures.json"), find_input("patch_failures.json")),
                 out_dir="/kaggle/working/pull", {settings})
# A run that ends in an error loses all its files on Kaggle, so report the error and finish normally.
os.makedirs("/kaggle/working/summary", exist_ok=True)
try:
    summary = run(cfg)
    print(json.dumps(summary["val"], indent=2))
except Exception:
    traceback.print_exc()
    open("/kaggle/working/summary/FAILED.txt", "w").write(traceback.format_exc())
for f in ("pull_summary.json", "pull_answers.jsonl"):
    if os.path.exists(os.path.join(cfg.out_dir, f)):
        shutil.copy(os.path.join(cfg.out_dir, f), "/kaggle/working/summary/")
'''),
    ])


MINI = "device='cuda', limit_train=48, val_limit=12, grad_accum=4, warmup=2"
TRAIN_JOBS = {
    "abyl-03c-pull-v3-mini": ("03c · Ask-then-look v3 (mini check)", MINI),
    "abyl-03c-pull-v3-gpu": ("03c · Ask-then-look v3: plan label rule, two-step multi-hop", "device='cuda', val_limit=500, max_minutes=330"),
    "abyl-03c-pull-v3-s1": ("03c · Ask-then-look v3, seed 1", "device='cuda', val_limit=500, max_minutes=330, seed=1"),
    "abyl-03c-pull-v3-s2": ("03c · Ask-then-look v3, seed 2", "device='cuda', val_limit=500, max_minutes=330, seed=2"),
    "abyl-03c-pull-v4-gpu": ("03c · Ask-then-look v4: look whenever a file is needed (stable size rule), two-step multi-hop", "device='cuda', val_limit=500, max_minutes=330, label_rule='look'"),
    "abyl-03c-pull-v4-s1": ("03c · Ask-then-look v4, seed 1", "device='cuda', val_limit=500, max_minutes=330, label_rule='look', seed=1"),
    "abyl-03c-pull-v4-s2": ("03c · Ask-then-look v4, seed 2", "device='cuda', val_limit=500, max_minutes=330, label_rule='look', seed=2"),
    "abyl-03d-push-mini": ("03d · Push baseline: LoRA with every file attached (mini check)", MINI + ", mode='push'"),
    "abyl-03d-push-gpu": ("03d · Push baseline: LoRA with every file attached (224 px)", "device='cuda', val_limit=500, max_minutes=600, mode='push'"),
}



def nb_eval(slug, title, settings, adapter_job, datasets=(), modules=()):
    """A phase-4 evaluation job (eval_systems.py) using the adapter saved by adapter_job ("none": untrained Omni)."""
    sources = ["abyl-01a-build-questions", "abyl-01b-fetch-media", "abyl-01b2-fetch-missing", "abyl-01c-cache-features",
               "abyl-02b-omni-oracle-gpu"] + ([adapter_job] if adapter_job != "none" else [])
    adapter = 'find_input("adapter_config.json")' if adapter_job != "none" else '"none"'
    write(f"{slug.removeprefix('abyl-').replace('-', '_')}.ipynb", slug=slug, gpu=True, sources=sources, datasets=datasets, cells=[
        md(f"""
# {title}

Settings: `{settings}` · adapter from `{adapter_job}`

**Kaggle settings:** Accelerator **GPU T4** · Internet **On**.
"""),
        code("!pip uninstall -y -q torchao  # Kaggle's torchao 0.10 breaks current peft; we don't use it\n!pip install -q peft sentence-transformers"),
        module_cell("data"),
        module_cell("omni_zeroshot"),
        module_cell("pull_omni"),
        module_cell("eval_systems"),
        *[module_cell(m) for m in modules],
        code(FIND_INPUT + f'''
import glob, json, os, shutil, sys, traceback, torch, transformers, peft
print(sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
from eval_systems import EvalConfig, run

bench = find_input("sessions_train.jsonl")
cfg = EvalConfig(bench_dir=bench, train_bench_dir=bench, feat_dir=find_input("images_ids.txt"),
                 oracle_path=os.path.join(find_input("oracle_rows.jsonl"), "oracle_rows.jsonl"),
                 media_dirs=(find_input("fetch_failures.json"), find_input("patch_failures.json")),
                 adapter_dir={adapter}, out_dir="/kaggle/working/eval", {settings})
# A run that ends in an error loses all its files on Kaggle, so report the error and finish normally.
os.makedirs("/kaggle/working/summary", exist_ok=True)
try:
    run(cfg)
except Exception:
    traceback.print_exc()
    open("/kaggle/working/summary/FAILED.txt", "w").write(traceback.format_exc())
for f in glob.glob(os.path.join(cfg.out_dir, "*")):
    shutil.copy(f, "/kaggle/working/summary/")
'''),
    ])


VAL_SYS = "('blind', 'ours', 'ours:tau=0.05', 'ours:tau=0.05:b=256', 'ours:tau=0.2:b=256', 'oracle', 'keyword', 'oneshot', 'push')"
ALL_SYS = "('blind', 'ours', 'nopreview', 'oracle', 'keyword', 'oneshot', 'push', 'zeroshot')"
EVAL_JOBS = {
    "abyl-04-zs-b": ("04 · Test: untrained Omni, every file at 224 px (ambiguous, multi-hop, matched)",
                     "split='test_ambiguous,test_multihop,test_matched', systems=('zeroshot',), max_minutes=680", "none"),
    "abyl-04-zs-a": ("04 · Test: untrained Omni, every file at 224 px (mixed, with swap test)",
                     "split='test_mixed', systems=('zeroshot',), max_minutes=680", "none"),
    "abyl-04-zs-c": ("04 · Test: untrained Omni, every file at 224 px (break-even sweep)",
                     "split='test_breakeven_p000,test_breakeven_p025,test_breakeven_p050,test_breakeven_p075,test_breakeven_p100', systems=('zeroshot',), max_minutes=680", "none"),
    "abyl-04-val-v3-s0": ("04 · Val round: v3 settings and every baseline (shard 0 of 2)",
                          f"split='val', systems={VAL_SYS}, shard=0, n_shards=2, max_minutes=680", "abyl-03c-pull-v3-gpu"),
    "abyl-04-val-v3-s1": ("04 · Val round: v3 settings and every baseline (shard 1 of 2)",
                          f"split='val', systems={VAL_SYS}, shard=1, n_shards=2, max_minutes=680", "abyl-03c-pull-v3-gpu"),
    "abyl-04-val-oneshot": ("04 · Val: the strengthened one-shot budgeter and the keyword router (full val)",
                            "split='val', systems=('oneshot', 'keyword'), max_minutes=680", "abyl-03c-pull-v3-gpu"),
    "abyl-04-val-v4-s0": ("04 · Val round: v4 at its own size, @64 and @256 (shard 0 of 2)",
                          "split='val', systems=('ours', 'ours:b=64', 'ours:b=256'), shard=0, n_shards=2, max_minutes=680", "abyl-03c-pull-v4-gpu"),
    "abyl-04-val-v4-s1": ("04 · Val round: v4 at its own size, @64 and @256 (shard 1 of 2)",
                          "split='val', systems=('ours', 'ours:b=64', 'ours:b=256'), shard=1, n_shards=2, max_minutes=680", "abyl-03c-pull-v4-gpu"),
    "abyl-04-eval-mini": ("04 · Evaluation harness check (4 val questions, v2 adapter)",
                          f"split='val', systems={ALL_SYS}, limit=4, swap=True, tau=0.05", "abyl-03a-pull-omni-gpu"),
}



# --- the one-time test evaluation -------------------------------------------
# LOCK is set from the val round (docs/autopilot_state.md). Change it in ONE place before pushing any test job.
LOCK = {"adapter_job": "abyl-03c-pull-v3-gpu", "ours_opts": ":tau=0.05", "label_rule": "stable"}  # label_rule: the one-shot trains on the same labels as ours
T = (f"max_minutes=680, ours_opts={LOCK['ours_opts']!r}, label_rule={LOCK['label_rule']!r}, "
     f"oneshot_path=os.path.join(find_input('oneshot_{LOCK['label_rule']}.pt'), 'oneshot_{LOCK['label_rule']}.pt')")
ONESHOT_DS = ("abyl-oneshot",)  # private Kaggle dataset with the one-shot trained once (scripts: see autopilot_state)
TEST_JOBS = {
    # H1/H2: mixed, all N; 4 shards of ~1,000 questions
    **{f"abyl-05-test-mixed-{i}": (f"05 · Test mixed (H1, H2), shard {i} of 4",
                                    f"split='test_mixed', systems=('blind', 'ours', 'oracle', 'keyword', 'oneshot', 'push'), shard={i}, n_shards=4, {T}")
       for i in range(4)},
    # H5: multi-hop; ours:r=1 = single-request ablation
    **{f"abyl-05-test-multihop-{i}": (f"05 · Test multi-hop (H5), shard {i} of 2",
                                       f"split='test_multihop', systems=('blind', 'ours', 'ours:r=1', 'oracle', 'keyword', 'oneshot', 'oneshot:b=256', 'push'), shard={i}, n_shards=2, {T}")
       for i in range(2)},
    # H4: ambiguous; nopreview = previews removed
    **{f"abyl-05-test-ambiguous-{i}": (f"05 · Test ambiguous (H4), shard {i} of 2",
                                        f"split='test_ambiguous', systems=('blind', 'ours', 'nopreview', 'oracle', 'keyword', 'oneshot', 'push'), shard={i}, n_shards=2, {T}")
       for i in range(2)},
    # H3: swap test on a quarter of mixed
    "abyl-05-test-swap": ("05 · Test swap (H3): one unneeded photo replaced, flip rate",
                          f"split='test_mixed', systems=('ours', 'push'), swap=True, shard=0, n_shards=4, {T}"),
    "abyl-05-test-matched": ("05 · Test matched distractors",
                             f"split='test_matched', systems=('blind', 'ours', 'oracle', 'oneshot', 'push'), {T}"),
    **{f"abyl-05-test-breakeven-{i}": (f"05 · Test break-even sweep, part {i} of 2",
                                        f"split='{sp}', systems=('blind', 'ours', 'oracle', 'push'), {T}")
       for i, sp in enumerate(["test_breakeven_p000,test_breakeven_p025,test_breakeven_p050",
                               "test_breakeven_p075,test_breakeven_p100"])},
}


TEST_JOBS_CHECK = {"abyl-04-eval-mini2": ("04 · Harness check with the exact test settings (6 val questions)",
                                         f"split='val', systems=('blind', 'ours', 'oracle', 'keyword', 'oneshot', 'push'), limit=6, swap=True, {T}")}

# seeds: ours only, on the three main splits (the locked recipe retrained with seed 1 and 2)
SEED_JOBS = {f"abyl-05-seed{k}-{sp.split('_')[1]}": (f"05 · Test {sp}, ours, training seed {k}",
                                                      f"split='{sp}', systems=('ours',), {T}", f"{LOCK['adapter_job'].rsplit('-', 1)[0]}-s{k}")
             for k in (1, 2) for sp in ("test_mixed", "test_multihop", "test_ambiguous")}


# --- outside benchmark: Visual Haystacks (real COCO photos), the locked system, no retraining ----------------------
VHS_SYS = "('blind', 'ours', 'nopreview', 'oracle', 'oneshot', 'push')"
VHS_JOBS = {
    "abyl-06-vhs-mini": ("06 · Visual Haystacks harness check (3 questions per split)",
                         f"split='vhs_single_5,vhs_single_10,vhs_single_20,vhs_multi_10', systems={VHS_SYS}, limit=3, {T}"),
    "abyl-06-vhs-a": ("06 · Visual Haystacks: single needle, 5 and 20 photos",
                      f"split='vhs_single_5,vhs_single_20', systems={VHS_SYS}, {T}"),
    "abyl-06-vhs-b": ("06 · Visual Haystacks: single needle 10 photos, multi needle 10 photos",
                      f"split='vhs_single_10,vhs_multi_10', systems={VHS_SYS}, {T}"),
}


def nb_vhs(slug, title, settings):
    """eval_systems on Visual Haystacks: link the needed COCO train2017 photos, compute their previews, then run."""
    sources = ["abyl-01c-cache-features", LOCK["adapter_job"]]
    write(f"{slug.removeprefix('abyl-').replace('-', '_')}.ipynb", slug=slug, gpu=True, sources=sources,
          datasets=ONESHOT_DS + ("abyl-vhs", "awsaf49/coco-2017-dataset"), cells=[
        md(f"""
# {title}

Settings: `{settings}` · adapter from `{LOCK['adapter_job']}` (locked test settings, no retraining)

**Kaggle settings:** Accelerator **GPU T4** · Internet **On**.
"""),
        code("!pip uninstall -y -q torchao  # Kaggle's torchao 0.10 breaks current peft; we don't use it\n!pip install -q peft sentence-transformers"),
        module_cell("data"),
        module_cell("omni_zeroshot"),
        module_cell("pull_omni"),
        module_cell("eval_systems"),
        module_cell("vhs"),
        code('''
import glob, json, os, shutil, sys, traceback, torch, transformers, peft
from dataclasses import replace
print(sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
SKIP = {"train2017", "val2017", "test2017"}  # COCO folders: 160k files, never walk them
def find_input(marker):
    for root, dirs, files in os.walk("/kaggle/input"):
        dirs[:] = [d for d in dirs if d not in SKIP]
        if marker in files:
            return root
    raise FileNotFoundError(f"attach the dataset that contains {marker}")
def find_coco():
    """Every COCO train2017 / val2017 folder attached (photos not found there are downloaded)."""
    out = []
    for root, dirs, files in os.walk("/kaggle/input"):
        out += [os.path.join(root, d) for d in dirs if d in ("train2017", "val2017")]
        dirs[:] = [d for d in dirs if d not in SKIP]
    print("COCO folders:", out, flush=True)
    return out
from eval_systems import EvalConfig, run
import vhs
os.makedirs("/kaggle/working/summary", exist_ok=True)
try:
    cfg = EvalConfig(bench_dir=find_input("sessions_vhs_single_5.jsonl"), feat_dir="/tmp/vhs_feat", media_dirs=("/tmp/vhs_media",),
                     adapter_dir=find_input("adapter_config.json"), out_dir="/kaggle/working/eval", ''' + settings + ''')
    ids = vhs.link_media(cfg.bench_dir, cfg.split.split(","), find_coco(), "/tmp/vhs_media")
    vhs.cache_previews(ids, "/tmp/vhs_media", find_input("clips_ids.txt"), cfg.feat_dir)
    run(cfg)
except Exception:  # a run that ends in an error loses all its files on Kaggle: report and finish normally
    traceback.print_exc()
    open("/kaggle/working/summary/FAILED.txt", "w").write(traceback.format_exc())
for f in glob.glob("/kaggle/working/eval/*"):
    shutil.copy(f, "/kaggle/working/summary/")
'''),
    ])


# --- round 7: corrected swap test (H3), MuirBench, breakdowns of the VHs rows -------------------------------------
SWAP_RULE = "swap=True, swap_rule='rule'"
R7_EVAL = {  # nb_eval jobs: same questions as abyl-05-test-swap (shard 0 of 4), swaps that keep the benchmark rules
    "abyl-07-swap-mini": ("07 · Corrected swap test (H3), harness check (12 questions)",
                          f"split='test_mixed', systems=('ours', 'push'), {SWAP_RULE}, shard=0, n_shards=4, limit=12, {T}"),
    "abyl-07-swap-rule": ("07 · Corrected swap test (H3): the replacement photo keeps the benchmark rules",
                          f"split='test_mixed', systems=('ours', 'push'), {SWAP_RULE}, shard=0, n_shards=4, {T}"),
}
R7_VHS = {  # nb_vhs jobs: swap a distractor for a distractor of another question with the same anchor object
    "abyl-07-vhs-swap-mini": ("07 · Visual Haystacks swap test, harness check",
                              f"split='vhs_single_10', systems=('ours', 'push'), {SWAP_RULE}, limit=3, {T}"),
    "abyl-07-vhs-swap": ("07 · Visual Haystacks swap test (single needle, 10 photos)",
                         f"split='vhs_single_10', systems=('ours', 'push'), {SWAP_RULE}, {T}"),
}
MUIR_SYS = "('blind', 'ours', 'nopreview', 'oracle', 'oneshot', 'push')"
R7_MUIR = {
    "abyl-07-muir-mini": ("07 · MuirBench harness check (13 questions across tasks)",
                          f"split='muirbench', systems={MUIR_SYS}, shard=0, n_shards=200, {T}"),
    **{f"abyl-07-muir-{i}": (f"07 · MuirBench, shard {i} of 2", f"split='muirbench', systems={MUIR_SYS}, shard={i}, n_shards=2, {T}")
       for i in range(2)},
}


def nb_muir(slug, title, settings):
    """eval_systems on MuirBench: download it from Hugging Face, save the images, compute their previews, then run."""
    sources = ["abyl-01c-cache-features", LOCK["adapter_job"]]
    write(f"{slug.removeprefix('abyl-').replace('-', '_')}.ipynb", slug=slug, gpu=True, sources=sources, datasets=ONESHOT_DS, cells=[
        md(f"""
# {title}

Settings: `{settings}` · adapter from `{LOCK['adapter_job']}` (locked test settings, no retraining)

**Kaggle settings:** Accelerator **GPU T4** · Internet **On**.
"""),
        code("!pip uninstall -y -q torchao  # Kaggle's torchao 0.10 breaks current peft; we don't use it\n!pip install -q peft sentence-transformers"),
        module_cell("data"),
        module_cell("omni_zeroshot"),
        module_cell("pull_omni"),
        module_cell("eval_systems"),
        module_cell("vhs"),
        module_cell("muir"),
        code(FIND_INPUT + '''
import glob, json, os, shutil, sys, traceback, torch, transformers, peft
print(sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
from eval_systems import EvalConfig, run
import muir, vhs
os.makedirs("/kaggle/working/summary", exist_ok=True)
try:
    cfg = EvalConfig(bench_dir="/tmp/muir_bench", feat_dir="/tmp/muir_feat", media_dirs=("/tmp/muir_media",),
                     adapter_dir=find_input("adapter_config.json"), out_dir="/kaggle/working/eval", ''' + settings + ''')
    ids = muir.build(cfg.bench_dir, "/tmp/muir_media")
    shutil.copy(os.path.join(cfg.bench_dir, "sessions_muirbench.jsonl"), "/kaggle/working/summary/")
    vhs.cache_previews(ids, "/tmp/muir_media", find_input("clips_ids.txt"), cfg.feat_dir)
    run(cfg)
except Exception:  # a run that ends in an error loses all its files on Kaggle: report and finish normally
    traceback.print_exc()
    open("/kaggle/working/summary/FAILED.txt", "w").write(traceback.format_exc())
for f in glob.glob("/kaggle/working/eval/*"):
    shutil.copy(f, "/kaggle/working/summary/")
'''),
    ])


def nb_analysis(slug, sources, datasets, sessions_glob, rows_glob):
    """analysis.py on finished rows (CPU, no GPU quota)."""
    write(f"{slug.removeprefix('abyl-').replace('-', '_')}.ipynb", slug=slug, gpu=False, sources=sources, datasets=datasets, cells=[
        md(f"""
# {slug}: breakdowns of finished evaluation rows

**Kaggle settings:** Accelerator **None** (CPU, no GPU quota).
"""),
        module_cell("analysis"),
        code(f'''
import os
os.makedirs("/kaggle/working/summary", exist_ok=True)
!python analysis.py /kaggle/working/summary/analysis.json "{sessions_glob}" "{rows_glob}" | tee /kaggle/working/summary/analysis.txt
'''),
    ])


if __name__ == "__main__" and sys.argv[1:] == ["round7"]:
    for slug, (title, settings) in R7_EVAL.items():
        nb_eval(slug, title, settings, LOCK["adapter_job"], ONESHOT_DS, modules=("build_benchmark",))
    for slug, (title, settings) in R7_VHS.items():
        nb_vhs(slug, title, settings)
    for slug, (title, settings) in R7_MUIR.items():
        nb_muir(slug, title, settings)
    nb_analysis("abyl-07-vhs-analysis", ["abyl-06-vhs-a", "abyl-06-vhs-b"], ["abyl-vhs"],
                "/kaggle/input/**/sessions_vhs_*.jsonl", "/kaggle/input/**/rows_vhs_*.jsonl")
elif __name__ == "__main__" and sys.argv[1:] == ["vhs"]:
    for slug, (title, settings) in VHS_JOBS.items():
        nb_vhs(slug, title, settings)
elif __name__ == "__main__":
    for slug, (title, settings) in {**TEST_JOBS_CHECK, **TEST_JOBS}.items():
        nb_eval(slug, title, settings, LOCK["adapter_job"], ONESHOT_DS)
    for slug, (title, settings, adapter_job) in SEED_JOBS.items():
        nb_eval(slug, title, settings, adapter_job, ONESHOT_DS)
    for slug, (title, settings, adapter_job) in EVAL_JOBS.items():
        nb_eval(slug, title, settings, adapter_job)
    for slug, (title, settings) in TRAIN_JOBS.items():
        nb_train(slug, title, settings)
    nb_03b(mini=True)
    nb_03b()
    nb_03a(smoke=True)
    nb_03a(mini=True)
    nb_03a()
    nb_02b(smoke=True)
    nb_02b()
    nb_02o(smoke=True)
    nb_02o()
    nb_02a(smoke=True)
    nb_02a(diag=True)
    nb_02a(resume=True)
    nb_02a(seed=0)
    nb_01a()
    nb_01b()
    nb_01b2()
    nb_01c()
    nb_01c(smoke=True)
    nb_01d()
