"""Preprocess BabyLM-10M: strip CHILDES speaker tags and markup residue before tokenizer training."""

import re
from datasets import load_dataset

RAW_FILE   = "data/babylm10m_raw.txt"
CLEAN_FILE = "data/preprocess_babylm10m_clean.txt"

SPEAKER_TAG = re.compile(r"^\s*\*[A-Z]{2,4}:\s*")     # *MOT:\t -> strip prefix, keep utterance
HEADER_LINE = re.compile(r"^\s*[@%]")                 # CHAT @header / %tier lines -> drop
UNINTELLIG  = re.compile(r"\b(?:xxx|yyy|www)\b")
WIKI_HDR    = re.compile(r"(?:^|\s)=+(?=\s|$)")
SUBTITLE    = re.compile(r"^\s*-\s+")
BRACKETS    = re.compile(r"\[[^\]]*\]")
WS          = re.compile(r"\s+")


def clean_batch(batch):
    out = []
    for line in batch["text"]:
        if HEADER_LINE.match(line):
            out.append("")
            continue
        line = SPEAKER_TAG.sub("", line)
        line = BRACKETS.sub(" ", line)
        line = UNINTELLIG.sub(" ", line)
        line = WIKI_HDR.sub(" ", line)
        line = SUBTITLE.sub("", line)
        out.append(WS.sub(" ", line).strip())
    return {"text": out}


def keep_nonempty(batch):
    return [len(t.strip()) > 0 for t in batch["text"]]


def main():
    ds = load_dataset("text", data_files={"train": RAW_FILE})["train"]
    n_before = len(ds)
    ds = ds.map(clean_batch, batched=True, num_proc=4)
    ds = ds.filter(keep_nonempty, batched=True, num_proc=4)
    texts = ds["text"]
    with open(CLEAN_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(texts) + "\n")
    n_words  = sum(len(t.split()) for t in texts)
    residual = sum(1 for t in texts if SPEAKER_TAG.match(t))
    print(f"lines {n_before:,} -> {len(texts):,} | words {n_words:,} | "
          f"residual speaker tags {residual} | wrote {CLEAN_FILE}", flush=True)


if __name__ == "__main__":
    main()
