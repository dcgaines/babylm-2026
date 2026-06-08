"""
11b_prepare_adaptive_A_10M.py

Split each phase_data/{phase}_10M_v2.txt 50/50 to create A-subphase training data
for the adaptive curriculum (script 12). The B half is generated iteratively
by the dual teacher during training.

Output:
  phase_data/infant_A_10M.txt   (~1,451,754 words)
  phase_data/toddler_A_10M.txt  (~1,774,123 words)
  phase_data/child_A_10M.txt    (~1,774,120 words)

Usage:
  python scripts/11b_prepare_adaptive_A_10M.py
"""

import os
import random

random.seed(42)

TARGETS = {
    "infant":  (1_451_754, "phase_data/infant_10M_v2.txt",  "phase_data/infant_A_10M.txt"),
    "toddler": (1_774_123, "phase_data/toddler_10M_v2.txt", "phase_data/toddler_A_10M.txt"),
    "child":   (1_774_120, "phase_data/child_10M_v2.txt",   "phase_data/child_A_10M.txt"),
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
