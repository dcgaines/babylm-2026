"""Apply the corpus cleaning regexes to the A-subphase phase_data files (preprocess run)."""

import re

PHASES = ["infant", "toddler", "child"]

SPEAKER_TAG = re.compile(r"^\s*\*[A-Z]{2,4}:\s*")
HEADER_LINE = re.compile(r"^\s*[@%]")
UNINTELLIG  = re.compile(r"\b(?:xxx|yyy|www)\b")
WIKI_HDR    = re.compile(r"(?:^|\s)=+(?=\s|$)")
SUBTITLE    = re.compile(r"^\s*-\s+")
BRACKETS    = re.compile(r"\[[^\]]*\]")
WS          = re.compile(r"\s+")


def clean(line):
    if HEADER_LINE.match(line):
        return ""
    line = SPEAKER_TAG.sub("", line)
    line = BRACKETS.sub(" ", line)
    line = UNINTELLIG.sub(" ", line)
    line = WIKI_HDR.sub(" ", line)
    line = SUBTITLE.sub("", line)
    return WS.sub(" ", line).strip()


FILES = []
for phase in PHASES:
    FILES.append((f"phase_data/{phase}_A_10M_v3.txt", f"phase_data/preprocess_{phase}_A_10M_v3.txt"))
    FILES.append((f"phase_data/{phase}_10M_v3.txt",   f"phase_data/preprocess_{phase}_10M_v3.txt"))

for src, dst in FILES:
    n_in = n_out = w_out = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for raw in f:
            n_in += 1
            c = clean(raw)
            if c:
                g.write(c + "\n")
                n_out += 1
                w_out += len(c.split())
    print(f"{src} -> {dst}: lines {n_in:,} -> {n_out:,} | words {w_out:,}", flush=True)
