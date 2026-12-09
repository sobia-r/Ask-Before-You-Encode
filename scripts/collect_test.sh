#!/bin/bash
# Score the finished test jobs and rebuild every number, table and figure of the paper from the saved rows:
# kaggle_runs/{test,swap,seed1,seed2}_scored.json, kaggle_runs/hypotheses.json, kaggle_runs/paper_stats.json,
# manuscript/tables/*.tex and manuscript/figures/*.pdf.   Usage: bash scripts/collect_test.sh   (no GPU needed)
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
main=$(ls kaggle_runs/abyl-05-test-*/summary/rows_*.jsonl kaggle_runs/abyl-04-zs-*/summary/rows_*.jsonl 2>/dev/null | grep -v swap)
$PY scripts/score_eval.py kaggle_runs/test_scored.json $main > kaggle_runs/test_scored.txt && cat kaggle_runs/test_scored.txt
swap=$(ls kaggle_runs/abyl-05-test-swap/summary/rows_*.jsonl 2>/dev/null)
[ -n "$swap" ] && $PY scripts/score_eval.py kaggle_runs/swap_scored.json $swap > kaggle_runs/swap_scored.txt && cat kaggle_runs/swap_scored.txt
for k in 1 2; do
  f=$(ls kaggle_runs/abyl-05-seed$k-*/summary/rows_*.jsonl 2>/dev/null)
  [ -n "$f" ] && $PY scripts/score_eval.py kaggle_runs/seed${k}_scored.json $f > kaggle_runs/seed${k}_scored.txt && grep -E "===|^ours" kaggle_runs/seed${k}_scored.txt
done
$PY scripts/check_hypotheses.py kaggle_runs/test_scored.json $( [ -f kaggle_runs/swap_scored.json ] && echo kaggle_runs/swap_scored.json)
$PY scripts/paper_stats.py
$PY scripts/make_manuscript_tables.py
$PY scripts/make_manuscript_figures.py
