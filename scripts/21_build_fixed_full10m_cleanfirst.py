"""
21_build_fixed_full10m_cleanfirst.py

Build the FULL-10M fixed-curriculum corpus with the CORRECT order:
CLEAN FIRST, then downsample.

Background: the old preprocess_{phase}_10M_v3.txt files (9.85M total) were made
by downsampling the raw pool to 10M FIRST and cleaning AFTER, so cleaning shaved
~1.5% off and left 9.85M. This script reverses the order: clean the full raw
pool, then downsample the CLEAN pool to the 10M budget, so the training corpus
lands at ~10.0M (budget-matched to the adaptive/baseline runs).

Cleaners applied (all three, matching the original clean fixed pipeline
18 -> 14b-markdown -> 19-refusal, so the corpus is identical in KIND to the
existing preprocess_{phase}_10M_v3.txt, only fuller):
  - script 18 clean(): CHILDES speaker tags, [brackets], xxx/yyy/www, wiki '=',
    subtitle dashes, @/% header lines, whitespace collapse.
  - 14b markdown-bold strip: ** / __ artifacts.
  - script 19 REFUSAL filter: drop leaked teacher-refusal / assistant-meta lines.

Downsample strategy (identical to 14b_build_10M_v3.py, seed 42):
  Infant:  take ALL cleaned words (exhausted phase; caps ~2.30M)
  Remaining = 10,000,000 - infant_clean_words
  Toddler:  remaining // 2
  Child:    remaining - toddler
So infant's shortfall is auto-absorbed by toddler+child -> total ~10.0M.

Sources (permanent archive, untouched):
  phase_data/{infant,toddler,child}_14M_v3.txt   (~12.33M words total)

Output:
  phase_data/preprocess_{infant,toddler,child}_10M_v3_full.txt
  phase_data/corpus_stats_v3_full.json

Usage:
  python scripts/21_build_fixed_full10m_cleanfirst.py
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

# ─── cleaners (script 18 clean() + 14b markdown strip) ──────────────
SPEAKER_TAG   = re.compile(r"^\s*\*[A-Z]{2,4}:\s*")
HEADER_LINE   = re.compile(r"^\s*[@%]")
UNINTELLIG    = re.compile(r"\b(?:xxx|yyy|www)\b")
WIKI_HDR      = re.compile(r"(?:^|\s)=+(?=\s|$)")
SUBTITLE      = re.compile(r"^\s*-\s+")
BRACKETS      = re.compile(r"\[[^\]]*\]")
MARKDOWN_BOLD = re.compile(r"\*{1,2}|_{1,2}")
WS            = re.compile(r"\s+")

# script 19 refusal / assistant-meta filter (exact copy) — drops matching lines
REFUSAL = re.compile(
    r"\bas an ai\b|\ba language model\b|"
    r"\bi can'?t (generate|create|produce|assist|fulfill|comply)\b|"
    r"\bi cannot (generate|create|produce|assist|help|fulfill|provide)\b|"
    r"\bi (can'?t|cannot|am not able to) fulfill\b|"
    r"\bi'?m sorry,? but i (can'?t|cannot|am unable)\b|"
    r"\bsource passage\b|\bprovided (source )?(passage|text)\b|"
    r"\bthe (given|provided) (source )?(text|passage)\b|"
    r"\bsuitable for (very )?young children\b|\bsuitable for children aged\b|\bsuitable for toddlers\b|"
    r"\bage.?appropriate\b|\bdevelopmental (level|stage)\b|"
    r"\bhere are (some|the|a few|these|several) (simple |well.?formed |new )?(example|sentence)|"
    r"\bhere'?s (a |an |some |the )?(example sentence|sentence example|list of)|"
    r"\bthis sentence uses\b|\buses present tense\b|"
    r"\bis there anything else i can (help|do)\b|\bi will not generate\b|"
    r"\bthe requested content\b|\bthe rules provided\b|\bthe specified (style|guidelines)\b|"
    r"\bplease provide (the|more|a|us) (source|passage|context|detail|full|required)|"
    r"\bi'?ll (try to )?(generate|create) (new |simple )?sentences\b|"
    r"\bi'?d be happy to (help|assist) (you )?(with |generate|create)|"
    r"\bappropriate (sentences|examples)\b",
    re.IGNORECASE,
)


def clean(line):
    if HEADER_LINE.match(line):
        return ""
    line = SPEAKER_TAG.sub("", line)
    line = BRACKETS.sub(" ", line)
    line = UNINTELLIG.sub(" ", line)
    line = WIKI_HDR.sub(" ", line)
    line = SUBTITLE.sub("", line)
    line = MARKDOWN_BOLD.sub("", line)
    line = WS.sub(" ", line).strip()
    if line and REFUSAL.search(line) is not None:
        return ""   # drop leaked refusal / assistant-meta line
    return line


os.makedirs("phase_data", exist_ok=True)
stats = {}
phase_targets = {}

for phase in ["infant", "toddler", "child"]:
    print(f"\n{'='*55}")
    src = SOURCES[phase]
    if not os.path.exists(src):
        raise FileNotFoundError(f"Missing source: {src}")

    # ── CLEAN FIRST ──
    with open(src, encoding="utf-8") as f:
        raw_lines = sum(1 for _ in f)
    with open(src, encoding="utf-8") as f:
        lines = []
        for raw in f:
            c = clean(raw)
            if c:
                lines.append(c)

    clean_words = sum(len(l.split()) for l in lines)
    print(f"PHASE: {phase.upper()}")
    print(f"  Raw lines {raw_lines:,} -> clean lines {len(lines):,} "
          f"({clean_words:,} clean words) from {src}")

    # ── adaptive targets from CLEAN infant total ──
    if phase == "infant":
        target = clean_words   # infant exhausted -> take all clean words
        remaining = TOTAL_TARGET - target
        phase_targets["infant"]  = target
        phase_targets["toddler"] = remaining // 2
        phase_targets["child"]   = remaining - (remaining // 2)
        print(f"  Infant exhausted (clean) — adaptive targets:")
        print(f"    infant:  {phase_targets['infant']:,}")
        print(f"    toddler: {phase_targets['toddler']:,}")
        print(f"    child:   {phase_targets['child']:,}")
        print(f"    total:   {sum(phase_targets.values()):,}")
    else:
        target = phase_targets[phase]
    print(f"  Target: {target:,} words")

    # ── DOWNSAMPLE (shuffle seed 42 + greedy word budget) ──
    random.shuffle(lines)
    if clean_words <= target:
        selected = lines
        written_words = clean_words
        print(f"  NOTE: clean pool ({clean_words:,}) <= target — using all.")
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

    out_file = f"phase_data/preprocess_{phase}_10M_v3_full.txt"
    with open(out_file, "w", encoding="utf-8") as f:
        for line in selected:
            f.write(line + "\n")

    stats[phase] = {
        "source_file": src,
        "source_raw_lines": raw_lines,
        "clean_lines": len(lines),
        "clean_words": clean_words,
        "target_words": target,
        "selected_lines": len(selected),
        "selected_words": written_words,
        "output_file": out_file,
    }
    print(f"  Written: {written_words:,} words ({len(selected):,} lines) -> {out_file}")

total_written = sum(s["selected_words"] for s in stats.values())
stats["total_words"] = total_written

with open("phase_data/corpus_stats_v3_full.json", "w") as f:
    json.dump(stats, f, indent=2)

print(f"\n{'='*55}")
print("FULL-10M FIXED CORPUS BUILD COMPLETE (clean-first)")
print(f"{'='*55}")
for p, s in stats.items():
    if p == "total_words":
        continue
    print(f"  {p:8s}: {s['selected_words']:>10,} words  ({s['output_file']})")
print(f"  {'TOTAL':8s}: {total_written:>10,} words")
print(f"\nStats: phase_data/corpus_stats_v3_full.json")
