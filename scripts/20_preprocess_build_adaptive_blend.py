"""Build adaptive A-subphase files per phase, shuffled. --real_frac sets the mix (0.5=blend, 0.0=full synthetic); --ratio sets A's share of the A+B budget (50=even, 75=75%% A / 25%% B)."""

import argparse
import random
from pathlib import Path

random.seed(42)
PROJECT = Path(__file__).resolve().parents[1]

PHASES    = ["infant", "toddler", "child"]
REAL_FILE = PROJECT / "data/preprocess_babylm10m_clean.txt"
SYNTH     = {p: PROJECT / f"phase_data/preprocess_{p}_10M_v3.txt" for p in PHASES}

# per-phase A word target (~5M total; B mirrors it -> ~9.98M run, safely < 10M)
A_TARGET = {"infant": 1_180_000, "toddler": 1_910_000, "child": 1_900_000}


def load_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def take_words(lines, cursor, target):
    out, w = [], 0
    while cursor < len(lines) and w < target:
        ln = lines[cursor]
        cursor += 1
        out.append(ln)
        w += len(ln.split())
    return out, cursor, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_frac", type=float, default=0.5,
                    help="fraction of A drawn from the real corpus (0.5=blend, 0.0=full synthetic)")
    ap.add_argument("--ratio", type=int, default=50,
                    help="A's share of the ~10M A+B budget (50=even A:B, 75=75%% A / 25%% B). "
                         "Scales A_TARGET by ratio/50; B (generated in training) fills the rest.")
    args = ap.parse_args()

    factor = args.ratio / 50.0
    base   = "blend" if args.real_frac > 0 else "synth"
    tag    = base if args.ratio == 50 else f"{base}{args.ratio}"
    real   = load_lines(REAL_FILE) if args.real_frac > 0 else []
    random.shuffle(real)
    rcur = 0
    for phase in PHASES:
        total        = round(A_TARGET[phase] * factor)
        synth_target = round(total * (1 - args.real_frac))
        real_target  = total - synth_target
        synth = load_lines(SYNTH[phase])
        random.shuffle(synth)
        synth_sel, _, sw = take_words(synth, 0, synth_target)
        real_sel, rcur, rw = take_words(real, rcur, real_target) if real_target else ([], rcur, 0)
        sel = synth_sel + real_sel
        random.shuffle(sel)
        out = PROJECT / f"phase_data/{tag}_{phase}_A.txt"
        with open(out, "w", encoding="utf-8") as g:
            g.write("\n".join(sel) + "\n")
        print(f"{phase}: synth {sw:,}w + real {rw:,}w = {sw + rw:,}w | {len(sel):,} lines -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
