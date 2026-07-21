"""Drop leaked teacher refusals / assistant meta-text from phase data via .filter(). Dry-run unless --apply."""
import re
import argparse
from datasets import load_dataset

# Match AI-specific wording that never occurs in real child speech; word-boundaried
# so it can't hit substrings like "has an airport". Position-independent.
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

FILES = []
for p in ["infant", "toddler", "child"]:
    FILES.append(f"phase_data/preprocess_{p}_A_10M_v3.txt")
    FILES.append(f"phase_data/preprocess_{p}_10M_v3.txt")


def keep(batch):
    return [REFUSAL.search(t) is None for t in batch["text"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write cleaned files (default: dry run)")
    ap.add_argument("--review", type=int, default=6,
                    help="in dry-run, show flagged lines at or under this word count (false-positive review)")
    args = ap.parse_args()

    for f in FILES:
        ds = load_dataset("text", data_files={"train": f})["train"]
        flagged = [t for t in ds["text"] if REFUSAL.search(t)]
        if args.apply:
            ds = ds.filter(keep, batched=True, num_proc=4)
            with open(f, "w", encoding="utf-8") as g:
                g.write("\n".join(ds["text"]) + "\n")
            print(f"{f}: removed {len(flagged)}, kept {len(ds)}")
        else:
            short = [t for t in flagged if len(t.split()) <= args.review]
            print(f"\n{f}: would remove {len(flagged)} of {len(ds)} lines; "
                  f"{len(short)} are short (<= {args.review} words) and shown below for review")
            for line in short[:12]:
                print("    " + line)


if __name__ == "__main__":
    main()
