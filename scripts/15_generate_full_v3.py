"""
15_generate_full_v3.py

Generate the full ~14M word dataset using v2 prompts (seed-based, no word-count bounds).
  infant:  4,000,000 words  (2M per model)
  toddler: 5,000,000 words  (2.5M per model)
  child:   5,000,000 words  (2.5M per model)

Models: Llama-3.2-1B-Instruct (GPU0) + Qwen2.5-1.5B-Instruct (GPU1), parallel.

Prompts loaded from prompts/{phase}_instruct.txt (written by 03_write_prompts.py).
Each call appends a random seed sentence after the "Source passage:" lead-in.
No per-sentence word-count bounds — levels defined by grammatical complexity only.

Output (per phase, per model then merged):
  phase_data/{phase}_llama_v3.txt
  phase_data/{phase}_qwen_v3.txt
  phase_data/{phase}_14M_v3.txt  <-- full merged pool, kept for later downsampling

Usage:
  nohup python -u scripts/15_generate_full_v3.py > logs/generate_full_v3.log 2>&1 &
"""

import os
import re
import random
import argparse
from pathlib import Path

import torch
import torch.multiprocessing as mp
from transformers import AutoTokenizer, AutoModelForCausalLM

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)

PHASE_NUM = {"infant": 1, "toddler": 2, "child": 3}

TARGETS = {
    "infant":  4_000_000,
    "toddler": 5_000_000,
    "child":   5_000_000,
}

MODELS = [
    ("llama", "meta-llama/Llama-3.2-1B-Instruct", 0),
    ("qwen",  "Qwen/Qwen2.5-1.5B-Instruct",       1),
]

LEAD_BULLET   = re.compile(r"^\s*(?:[\*\-•–—]+|\d+[\.\)])\s*")
MARKDOWN_BOLD = re.compile(r"\*{1,2}|_{1,2}")

BAD_STARTS = [
    "here are", "below are", "examples", "source passage",
    "note", "sentence", "generate", "output", "sure",
]


def clean_line(line):
    """Strip formatting artifacts. No word-count bounds — length is not a filter."""
    line = line.strip()
    line = LEAD_BULLET.sub("", line)
    line = MARKDOWN_BOLD.sub("", line)
    line = re.sub(r"([.!?])(?=[A-Z])", r"\1 ", line)
    line = line.strip().strip('"').strip("'").strip()

    if not line:
        return None

    low = line.lower()
    if any(low.startswith(x) for x in BAD_STARTS):
        return None

    if len(line.split()) < 3:
        return None

    if not line.endswith((".", "!", "?")):
        line += "."

    return line


def generate_phase(phase, gpu_id, model_name, teacher, target, batch_size):
    """Runs in its own subprocess on gpu_id, writes phase_data/{phase}_{model_name}_v3.txt."""
    torch.cuda.set_device(gpu_id)

    # Load prompt template (ends with "Source passage:")
    prompt_file = f"prompts/phase{PHASE_NUM[phase]}_{phase}_instruct.txt"
    with open(prompt_file, encoding="utf-8") as f:
        prompt_template = f.read()

    # Load seed sentences from corpus
    seeds = []
    with open("data/babylm10m_raw.txt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line and 3 <= len(line.split()) <= 80:
                seeds.append(line)
    print(f"[{phase}|{model_name}|GPU{gpu_id}] Loaded {len(seeds):,} seed sentences", flush=True)

    print(f"[{phase}|{model_name}|GPU{gpu_id}] Loading model ...", flush=True)
    tok = AutoTokenizer.from_pretrained(teacher)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        teacher, torch_dtype=torch.bfloat16
    ).to(f"cuda:{gpu_id}").eval()

    print(f"[{phase}|{model_name}|GPU{gpu_id}] ready — target={target:,} words", flush=True)

    out_file = Path(f"phase_data/{phase}_{model_name}_v3.txt")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    written = 0
    calls = 0
    seen = set()

    with open(out_file, "w", encoding="utf-8") as fout:
        while written < target:

            # Build batch: each item gets a different random seed
            prompts = []
            for _ in range(batch_size):
                seed = random.choice(seeds)
                user_msg = prompt_template + "\n" + seed.strip()
                chat = tok.apply_chat_template(
                    [{"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prompts.append(chat)

            inputs = tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
                return_token_type_ids=False,
            ).to(f"cuda:{gpu_id}")

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=300,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.9,
                    pad_token_id=pad_id,
                )

            input_len = inputs["input_ids"].shape[1]
            for seq in outputs:
                gen = tok.decode(seq[input_len:], skip_special_tokens=True)
                for raw_line in gen.splitlines():
                    line = clean_line(raw_line)
                    if line is None:
                        continue
                    key = line.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    fout.write(line + "\n")
                    written += len(line.split())
                    if written >= target:
                        break
                if written >= target:
                    break

            calls += 1

            # Reset seen set for infant to avoid saturation on short sentences
            if phase == "infant" and len(seen) > 30_000:
                seen.clear()
                print(f"  [{phase}|{model_name}|GPU{gpu_id}] seen-set reset at calls={calls}", flush=True)

            if calls % 50 == 0:
                print(
                    f"  [{phase}|{model_name}|GPU{gpu_id}] calls={calls} "
                    f"words={written:,}/{target:,}",
                    flush=True,
                )

    print(
        f"  [{phase}|{model_name}|GPU{gpu_id}] DONE -> {out_file} ({written:,} words)",
        flush=True,
    )


def merge_phase(phase):
    sources = [Path(f"phase_data/{phase}_{name}_v3.txt") for name, _, _ in MODELS]
    out = Path(f"phase_data/{phase}_14M_v3.txt")
    seen = set()
    total = 0
    with open(out, "w", encoding="utf-8") as fout:
        for src in sources:
            if not src.exists():
                print(f"  [merge] {src} not found, skipping", flush=True)
                continue
            for line in src.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                key = line.lower()
                if key in seen:
                    continue
                seen.add(key)
                fout.write(line + "\n")
                total += len(line.split())
    print(
        f"  [merge|{phase}] -> {out} ({total:,} words, {len(seen):,} unique sentences)",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument(
        "--phases", nargs="+", default=["infant", "toddler", "child"],
        choices=["infant", "toddler", "child"],
    )
    args = ap.parse_args()

    os.makedirs("phase_data", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    mp.set_start_method("spawn")

    print("Full v3 generation — prompts from prompts/*_instruct.txt (seed-based, no word-count bounds)", flush=True)
    print(f"batch_size={args.batch_size}  models={[m[0] for m in MODELS]}", flush=True)
    for phase in args.phases:
        half = TARGETS[phase] // 2
        print(f"  {phase}: {half:,} words x 2 models = {TARGETS[phase]:,} total", flush=True)
    print(flush=True)

    for phase in args.phases:
        half = TARGETS[phase] // 2
        print(f"\n{'='*60}", flush=True)
        print(f"PHASE: {phase.upper()}  —  Llama(GPU0) + Qwen(GPU1) in parallel", flush=True)
        print(f"{'='*60}", flush=True)

        workers = []
        for model_name, teacher, gpu_id in MODELS:
            p = mp.Process(
                target=generate_phase,
                args=(phase, gpu_id, model_name, teacher, half, args.batch_size),
            )
            p.start()
            workers.append(p)

        for p in workers:
            p.join()

        merge_phase(phase)

    print(f"\n{'='*60}", flush=True)
    print("Generation complete.", flush=True)
    print("Full v3 pools stored in:", flush=True)
    for phase in args.phases:
        p = Path(f"phase_data/{phase}_14M_v3.txt")
        if p.exists():
            wc = sum(len(l.split()) for l in p.read_text().splitlines() if l.strip())
            print(f"  {p}  ({wc:,} words)", flush=True)
    print(f"{'='*60}", flush=True)
