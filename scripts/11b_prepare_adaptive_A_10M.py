"""
11b_prepare_adaptive_A_10M.py

Split each phase_data/{phase}_10M_v3.txt 50/50 to create A-subphase training data
for the adaptive curriculum (script 12). The B half is generated iteratively
by the dual teacher during training, so total exposure stays at 10M words.

v3 phase totals (corpus_stats_v3.json):
  infant  2,360,361  ->  A 1,180,180  +  B 1,180,181
  toddler 3,819,819  ->  A 1,909,909  +  B 1,909,910
  child   3,819,820  ->  A 1,909,910  +  B 1,909,910
                         A+B total = 10,000,000

Output:
  phase_data/infant_A_10M_v3.txt
  phase_data/toddler_A_10M_v3.txt
  phase_data/child_A_10M_v3.txt

Usage:
  python scripts/11b_prepare_adaptive_A_10M.py
"""

import os
import random

random.seed(42)

TARGETS = {
    "infant":  (1_180_180, "phase_data/infant_10M_v3.txt",  "phase_data/infant_A_10M_v3.txt"),
    "toddler": (1_909_909, "phase_data/toddler_10M_v3.txt", "phase_data/toddler_A_10M_v3.txt"),
    "child":   (1_909_910, "phase_data/child_10M_v3.txt",   "phase_data/child_A_10M_v3.txt"),
}

for phase, (target_words, src, dst) in TARGETS.items():
    if not os.path.exists(src):
        raise FileNotFoundError(f"Missing source file: {src}")

    with open(src, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    random.shuffle(lines)

    written_words = 0
    written_lines = 0

    with open(dst, "w", encoding="utf-8") as fout:
        for line in lines:
            wc = len(line.split())
            if written_words + wc > target_words:
                continue
            fout.write(line + "\n")
            written_words += wc
            written_lines += 1
            if written_words >= target_words - 10:
                break

    print(f"{phase}: {written_lines:,} lines, {written_words:,} words -> {dst}")

print("A-subphase files created.")
