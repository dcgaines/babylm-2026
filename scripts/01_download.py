"""Download BabyLM 2026 strict-small data and  official baselines.
Saves the 10M training corpus to data/babylm10m_raw.txt as one line per example.
Downloads the official GPT-2 baselines"""

import os
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 1) Training set (Strict-Small, 10M words)
print("Downloading BabyLM-2026-Strict-Small ...")
ds = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small")
print(ds)
print("First example:", ds["train"][0])

out_path = "data/babylm10m_raw.txt"
with open(out_path, "w", encoding="utf-8") as f:
    for ex in ds["train"]:
        text = ex.get("text", "").strip()
        if text:
            f.write(text + "\n")

with open(out_path) as f:
    n_words = sum(len(line.split()) for line in f)
print(f"Saved {out_path} with {n_words:,} whitespace words.\n")

# 2) Official baselines (for evaluation comparison; we will NOT retrain)
for name in [
    "BabyLM-community/BabyLM-2026-Baseline-GPT2-Strict-Small",
    "BabyLM-community/BabyLM-2026-Baseline-Strict-Small-Interaction",
]:
    short = name.split("/")[-1]
    target = f"models/{short}"
    if os.path.exists(target):
        print(f"Already have {short}, skipping.")
        continue
    print(f"Downloading {short} ...")
    AutoModelForCausalLM.from_pretrained(name).save_pretrained(target)
    AutoTokenizer.from_pretrained(name).save_pretrained(target)
    print(f"  Saved to {target}")

# 3) Dev set for later sanity checks
print("Downloading BabyLM-dev ...")
dev = load_dataset("BabyLM-community/BabyLM-dev")
dev["train"].to_json("data/babylm_dev.jsonl")
print("All downloads complete.")