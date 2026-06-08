"""
14b_build_10M_v3.py

Downsample the v3 14M pool files (seed-based generation, no word-count bounds)
to a 10M training corpus.

Sources (permanent archive — NOT modified):
  phase_data/infant_14M_v3.txt   (2,360,361 words)
  phase_data/toddler_14M_v3.txt  (4,974,500 words)
  phase_data/child_14M_v3.txt    (4,999,122 words)

Strategy — adaptive, same as script 14b_v2:
  Infant:  take ALL available words (exhausted phase after dedup)
  Remaining = 10,000,000 - infant_words
  Toddler:  remaining // 2
  Child:    remaining - toddler  (handles odd remainder)

Expected targets:
  infant:  ~2,360,361 words  (full pool)
  toddler: ~3,819,819 words
  child:   ~3,819,820 words
  total:   ~10,000,000 words

Output:
  phase_data/infant_10M_v3.txt
  phase_data/toddler_10M_v3.txt
  phase_data/child_10M_v3.txt
  phase_data/corpus_stats_v3.json

Usage:
  python scripts/14b_build_10M_v3.py
"""

import os
import re
import json
import random

random.seed(42)

TOTAL_TARGET = 10_000_000

SOURCES = {
    "infant":  "phase_data/infant_14M_v3.txt",
    "toddler": "phase_data/toddler_14M_v3.txt",
    "child":   "phase_data/child_14M_v3.txt",
}

# Strip embedded markdown bold/italic artifacts (e.g. **text** or __text__)
# The 14M files are the permanent archive and are left untouched;
# this cleanup is applied only to the sampled output.
MARKDOWN_BOLD = re.compile(r"\*{1,2}|_{1,2}")

def clean_for_output(line):
    return MARKDOWN_BOLD.sub("", line).strip()

os.makedirs("phase_data", exist_ok=True)
stats = {}
phase_targets = {}

for phase in ["infant", "toddler", "child"]:
    print(f"\n{'='*55}")
    src = SOURCES[phase]

    if not os.path.exists(src):
        raise FileNotFoundError(f"Missing source: {src}")

    with open(src, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    total_words = sum(len(l.split()) for l in lines)
    print(f"PHASE: {phase.upper()}")
    print(f"  Loaded {len(lines):,} lines ({total_words:,} words) from {src}")

    # Compute target adaptively
    if phase == "infant":
        target = total_words   # take everything — infant is exhausted
        remaining = TOTAL_TARGET - target
        phase_targets["infant"]  = target
        phase_targets["toddler"] = remaining // 2
        phase_targets["child"]   = remaining - (remaining // 2)
        print(f"  Infant exhausted — adaptive targets:")
        print(f"    infant:  {phase_targets['infant']:,}")
        print(f"    toddler: {phase_targets['toddler']:,}")
        print(f"    child:   {phase_targets['child']:,}")
        print(f"    total:   {sum(phase_targets.values()):,}")
    else:
        target = phase_targets[phase]

    print(f"  Target: {target:,} words")

    # Shuffle then greedy-sample to word budget
    random.shuffle(lines)

    if total_words <= target:
        selected = lines
        written_words = total_words
    else:
        selected = []
        written_words = 0
        for line in lines:
            wc = len(line.split())
            if written_words + wc > target:
                continue
            selected.append(line)
            written_words += wc
            if target - written_words < 3:
                break

    out_file = f"phase_data/{phase}_10M_v3.txt"
    with open(out_file, "w", encoding="utf-8") as f:
        for line in selected:
            f.write(clean_for_output(line) + "\n")

    stats[phase] = {
        "source_file": src,
        "source_lines": len(lines),
        "source_words": total_words,
        "selected_lines": len(selected),
        "selected_words": written_words,
        "output_file": out_file,
    }
    print(f"  Written: {written_words:,} words ({len(selected):,} lines) -> {out_file}")

total_written = sum(s["selected_words"] for s in stats.values())
stats["total_words"] = total_written

with open("phase_data/corpus_stats_v3.json", "w") as f:
    json.dump(stats, f, indent=2)

print(f"\n{'='*55}")
print(f"CORPUS BUILD COMPLETE")
print(f"{'='*55}")
for p, s in stats.items():
    if p == "total_words":
        continue
    print(f"  {p:8s}: {s['selected_words']:>10,} words  ({s['output_file']})")
print(f"  {'TOTAL':8s}: {total_written:>10,} words")
print(f"\nStats: phase_data/corpus_stats_v3.json")
