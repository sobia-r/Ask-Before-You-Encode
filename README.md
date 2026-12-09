# Ask Before You Encode (ABYE)

Code, benchmark and per-question results for the paper *Ask Before You Encode: Preview-Conditioned, Model-Issued
Token Budgeting for Multimodal LLMs with Many Attachments*.

Multimodal LLMs encode every attachment before they read the question. ABYE lets the language model decide what to
encode. The model first reads a few-word preview of each photo and each 30-second recording part. Small taggers write
these previews at under 1.3% of an encoder's FLOPs. The model then requests, in plain text, the files, image sizes and
audio segments it needs, for example `LOOK: photo 2 @256, part 3`. It may ask again after seeing them. Only the
requested files are encoded. The backbone is Qwen2.5-Omni-3B with LoRA adapters trained on request labels from a
stable-view rule.

## Main results

- With 12 attachments, ABYE encodes 1.26 files instead of 12 and uses 84% fewer context tokens. It never runs out of
  memory on a 16 GB GPU.
- It is 8.0 points more accurate than encoding everything on the mixed test split.
- When the needed photo depends on an audio segment, it beats an mmVB-style one-shot budgeter by 27.2 points.
- Without retraining, it matches encoding everything on Visual Haystacks with up to 5x fewer image tokens.

## Repository layout

```
src/abyl/          the modules: benchmark builder, media fetching, preview taggers and feature cache,
                   request labels, training, evaluation of every system, Visual Haystacks and MuirBench
notebooks/         one self-contained notebook per job (generated from src/abyl by scripts/make_notebooks.py)
scripts/           scoring, statistics, the paper's tables and figures, notebook generation, job queue helpers
data/benchmark/    the benchmark question files (media identifiers only), leakage audits, frozen test-set hashes
data/vhs/          Visual Haystacks questions in the same session format
kaggle_runs/       the saved per-question results of every job (<job>/summary/) and the scored files
```

## Reproduce the paper's numbers (no GPU)

```bash
pip install numpy matplotlib
bash scripts/collect_test.sh
```

This rescores the saved per-question rows in `kaggle_runs/`. It writes the scored files, `kaggle_runs/hypotheses.json`
(the pre-specified hypothesis checks) and `kaggle_runs/paper_stats.json` (every number of the paper, with 95%
session-clustered bootstrap intervals). It then regenerates the tables (`manuscript/tables/*.tex`) and figures
(`manuscript/figures/*.pdf`). It takes about two minutes on a laptop CPU. The output matches the paper exactly.

## Rerun the experiments

Install the requirements (`pip install -r requirements.txt`; Python 3.13, PyTorch 2.11, Transformers 5.16, PEFT 0.20).
The code downloads the models from Hugging Face and clones EfficientAT at a fixed commit. Every reported job ran on one
NVIDIA T4 (16 GB). The whole project used about 100 T4 GPU-hours.

Each notebook is self-contained. It embeds the modules it needs (`%%writefile`) and finds its inputs, the outputs of
earlier jobs, by file name under `/kaggle/input`. We ran them as Kaggle jobs, with the earlier jobs attached as inputs.
`python scripts/make_notebooks.py` regenerates `notebooks/` and the job folders `kaggle/<job>/` (set `KAGGLE_USERNAME`
first). `bash scripts/queue_kaggle.sh <job> ...` pushes jobs and pulls each finished job's `summary/` into
`kaggle_runs/`.

| Step | Notebooks | What it does |
|---|---|---|
| 1. Benchmark | `01a_build_questions` | Builds the sessions, questions, splits, leakage audits and test hashes (`data/benchmark/`). |
| 2. Media | `01b_fetch_media`, `01b2_fetch_missing` | Downloads the GQA photos and Clotho clips named in the question files. |
| 3. Previews | `01c_cache_features` | Runs the preview taggers (MobileNetV3-Small, EfficientAT `mn04`) and caches their outputs. |
| 4. Request labels | `02b_omni_oracle_gpu` | The untrained model answers each sampled training question blind and with its needed files at 112, 224 and 448 px. |
| 5. Training | `03c_pull_v3_gpu` (seed 0), `03c_pull_v3_s1` (seed 1) | Applies the stable-view rule and trains the LoRA adapters. |
| 6. Validation | `04_val_v3_s0`, `04_val_v3_s1`, `04_val_oneshot` | Fixes the threshold and checks every baseline on the validation split. |
| 7. Test | `05_test_mixed_0`-`3`, `05_test_multihop_0`-`1`, `05_test_ambiguous_0`-`1`, `04_zs_b`, `05_seed1_*` | Every system on the three test splits, the untrained model, and the second training seed. |
| 8. Swap tests | `05_test_swap`, `07_swap_rule`, `07_vhs_swap` | Replaces an unneeded photo and counts changed answers. |
| 9. Transfer | `06_vhs_a`, `06_vhs_b`, `07_vhs_analysis`, `07_muir_0`, `07_muir_1` | Visual Haystacks and MuirBench, without retraining. |

The other notebooks are harness checks (`*_smoke`, `*_mini`, `04_eval_mini*`), pilots (`01d`, `02o`, `03d`), earlier
designs (`02a`, `03a`, `03b`) and the `v4` label variant, which scored lower than v3 on validation. `03c_pull_v3_s2`,
`03c_pull_v4_s1`, `03c_pull_v4_s2`, `04_zs_a`, `04_zs_c`, `05_seed2_*`, `05_test_breakeven_*` and `05_test_matched`
were prepared but are not part of the reported results.

**One-shot baseline.** `OneShotRunner` in `src/abyl/eval_systems.py` implements the mmVB-style one-shot budgeter. It
trains on the same request labels as ABYE whenever the notebook's `oneshot_path` points to no file. For the paper we
trained it once, saved it with `OneShotRunner.save` as `oneshot_stable.pt` and attached that file to every test job.
All test jobs therefore share one budgeter.

**Frozen test sets.** `data/benchmark/test_hashes.json` holds the SHA-256 of every test file, fixed before any test run:

```bash
python -c "import hashlib,json; h=json.load(open('data/benchmark/test_hashes.json')); print(all(hashlib.sha256(open('data/benchmark/'+f,'rb').read()).hexdigest()==v for f,v in h.items()))"
```

## Data and models

The question files contain text and media identifiers only. No photo or recording is redistributed.
`data/README.md` lists the sources and their licences. The models are downloaded at run time:

| Model | Role | Licence |
|---|---|---|
| Qwen2.5-Omni-3B | backbone (thinker), image and audio encoders | Qwen Research License |
| MobileNetV3-Small (timm) | image previews | Apache 2.0 |
| EfficientAT `mn04` | audio previews | MIT |
| all-MiniLM-L6-v2 | question encoder of the one-shot budgeter | Apache 2.0 |
