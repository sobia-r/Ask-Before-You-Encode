# Data

These are the benchmark question files of ABYE. They hold text and media identifiers only. No photo or recording is
included. `src/abyl/fetch_media.py` (notebooks `01b` and `01b2`) downloads the media named here from the original
sources. `src/abyl/build_benchmark.py` (notebook `01a`) builds every file in `benchmark/`.

## Files

| File | Content |
|---|---|
| `benchmark/sessions_{train,val,test_mixed,test_multihop,test_ambiguous}.jsonl` | One session per line: `session_id`, `split`, `n_img`, `n_seg`, `n_slots`, `images` (GQA image ids), `segments` (Clotho file names, one 30-second part each) and `turns`. Each turn has a `type`, `question`, `answer`, `targets` (the needed files) and `meta`. |
| `benchmark/sessions_test_matched.jsonl`, `benchmark/sessions_test_breakeven_p*.jsonl` | Two further test splits, built but not part of the reported results. |
| `benchmark/test_hashes.json` | SHA-256 of every test file, frozen before training. |
| `benchmark/manifest_images.csv`, `benchmark/manifest_clips.csv` | The GQA images and Clotho clips the later jobs fetch. |
| `benchmark/image_objects.json` | Object names per photo, from the GQA scene graphs. |
| `benchmark/ambiguous_pool_{train,val}.jsonl` | GQA questions about one object on training and validation photos (never test photos). |
| `benchmark/audit_*.csv` | 100 random questions per split, laid out for a manual check. |
| `benchmark/stats.json` | Build settings and counts per split, question type and number of attachments. |
| `vhs/sessions_vhs_{single_5,single_10,single_20,multi_10}.jsonl` | Visual Haystacks questions in the same session format, with COCO photos (`src/abyl/vhs.py`). |

MuirBench is loaded from its public Hugging Face release at run time (`src/abyl/muir.py`).

## Sources and licences

| Source | Used for | Licence |
|---|---|---|
| GQA (Visual Genome images) | photos, photo questions, scene graphs | CC BY 4.0 |
| Clotho, Clotho-AQA | audio clips, audio questions | Freesound licences; MIT |
| ScienceQA | text-only questions | CC BY-NC-SA 4.0 |
| Visual Haystacks (COCO) | transfer test | CC BY 4.0 |
| MuirBench | transfer test | CC BY 4.0 |

The question files reuse questions and answers from these datasets and are shared under the same terms. The
ScienceQA items are shared under CC BY-NC-SA 4.0.
