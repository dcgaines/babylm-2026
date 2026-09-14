#!/bin/bash
# Full official eval for the new adaptive run (equal 3e-4 A/B learning rates, full
# student->teacher mapping). Same 7-step flow as the other models: HF upload
# (final -> main + 14 chck branches, tokenizer fix) -> zero-shot (incl COMPS +
# reading) -> GLUE -> fast-all-revisions -> GlobalPIQA -> AoA -> collate.
# 5-ep run reaches ~50M words (14 ckpts) so collation flags missing chck_60M..100M -- expected.
set -u
cd /home/sislam22/babylm-eval/strict || exit 1
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
PY=/home/sislam22/venvs/babylm2026/bin/python
UP=/home/sislam22/babylm2026_final/scripts/hf_upload_model.py
BASE=/home/sislam22/babylm2026_final/models/preprocess_adaptive_synth_lrA3e-4B3e-4_A5B5
L=/home/sislam22/babylm2026_final/logs
REPO="ksu-help/babylm2026-strict-small-adaptive-lr3e-4-ep5"
TAG=adaptive_mapped_ep5full

echo "===== HF UPLOAD ($TAG) $(date) ====="
$PY "$UP" "$BASE" "$REPO" > "$L/${TAG}_hf_upload.log" 2>&1
grep -q "ALL DONE" "$L/${TAG}_hf_upload.log" || { echo "UPLOAD FAIL $(date)"; exit 1; }
echo "upload done $(date)"
echo "===== ZERO-SHOT ($TAG) $(date) ====="
bash scripts/eval_zero_shot.sh "$REPO" causal > "$L/${TAG}_zeroshot.log" 2>&1; echo "ZS rc=$? $(date)"
echo "===== GLUE ($TAG) $(date) ====="
bash scripts/eval_finetuning.sh --model_path "$REPO" > "$L/${TAG}_glue.log" 2>&1; echo "GLUE rc=$? $(date)"
echo "===== FAST ALL REVISIONS ($TAG) $(date) ====="
bash scripts/eval_zero_shot_fast_all_revisions.sh "$REPO" causal strict-small > "$L/${TAG}_fast.log" 2>&1; echo "FAST rc=$? $(date)"
echo "===== GLOBAL PIQA ($TAG) $(date) ====="
bash scripts/eval_zero_shot_global_piqa.sh "$REPO" causal strict-small > "$L/${TAG}_gpiqa.log" 2>&1; echo "GPIQA rc=$? $(date)"
echo "===== AOA ($TAG) $(date) ====="
bash scripts/eval_aoa.sh "$REPO" causal strict-small > "$L/${TAG}_aoa.log" 2>&1; echo "AOA rc=$? $(date)"
echo "===== COLLATE ($TAG) $(date) ====="
bash scripts/collate_preds.sh "$REPO" causal strict-small > "$L/${TAG}_collate.log" 2>&1; echo "COLLATE rc=$? $(date)"
echo "===== ADAPTIVE MAPPED EP5 FULL EVAL DONE $(date) ====="
