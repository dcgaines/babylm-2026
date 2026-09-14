"""Teacher rates each student sentence into three categories.

Grammatically correct | Incoherent | Coherent but with errors
Examples only -- no category descriptions.
"""

import os
import glob
import json
import argparse

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

PROJECT = "/home/sislam22/babylm2026_final"
os.chdir(PROJECT)

STUDENTS_GLOB = "phase_data/*lrA3e-4B3e-4*_students.jsonl"
OUT_DIR = "analysis"

TEACHERS = {
    "llama": "meta-llama/Llama-3.2-1B-Instruct",
    "qwen":  "Qwen/Qwen2.5-1.5B-Instruct",
}

PROMPT = """Decide which of the three categories fits the sentence best: Grammatically
correct, Incoherent, or Coherent but with errors.

Examples:
"the the baby was very happy." -> Coherent but with errors
"They got us a new game." -> Grammatically correct
"the when park going that is" -> Incoherent
"what are you waiting for?" -> Grammatically correct
"it was a on the day." -> Incoherent
"He go to school." -> Coherent but with errors
"The Great War was parked outside." -> Incoherent
"And I'd have trouble remembering what I had planned." -> Grammatically correct
"where are the book." -> Coherent but with errors
"she gave you the name." -> Grammatically correct
"was I alive is my favorite food." -> Incoherent
"Well,how fast were with you?" -> Coherent but with errors

Answer with only one of these three: Grammatically correct, Incoherent, or
Coherent but with errors. No explanation needed

Sentence:
{sentence}"""

LABELS = ["grammatically_correct", "coherent_with_errors", "incoherent"]


def parse_label(text):
    """INCOHERENT must be tested before COHERENT -- it contains it as a substring."""
    t = text.strip().upper()
    if "INCOHERENT" in t:
        return "incoherent"
    if "COHERENT" in t or "ERROR" in t:
        return "coherent_with_errors"
    if "CORRECT" in t or "GRAMMATICAL" in t:
        return "grammatically_correct"
    return "unparsed"


def load_records(limit):
    recs = []
    for f in sorted(glob.glob(STUDENTS_GLOB)):
        for ln in open(f, encoding="utf-8"):
            r = json.loads(ln)
            recs.append({"id": r["id"], "phase": r["phase"],
                         "iteration": r["iteration"], "student": r["student"]})
    return recs[:limit] if limit else recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=list(TEACHERS), required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = f"cuda:{args.gpu}"
    records = load_records(args.limit)
    print(f"{len(records):,} sentences | {args.teacher} | 3-way | GPU{args.gpu}", flush=True)

    tok = AutoTokenizer.from_pretrained(TEACHERS[args.teacher])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        TEACHERS[args.teacher], dtype=torch.bfloat16).to(device).eval()

    tag = f"full_{args.teacher}"
    out_jsonl = f"{OUT_DIR}/threeway_{tag}.jsonl"
    counts = {k: 0 for k in LABELS + ["unparsed"]}

    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for i in range(0, len(records), args.batch_size):
            chunk = records[i:i + args.batch_size]
            chats = [tok.apply_chat_template(
                        [{"role": "user", "content": PROMPT.format(sentence=r["student"])}],
                        tokenize=False, add_generation_prompt=True) for r in chunk]
            enc = tok(chats, return_tensors="pt", padding=True, truncation=True,
                      max_length=1200, return_token_type_ids=False).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=12, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            plen = enc["input_ids"].shape[1]
            for r, row in zip(chunk, gen):
                raw = tok.decode(row[plen:], skip_special_tokens=True).strip()
                label = parse_label(raw)
                counts[label] += 1
                fout.write(json.dumps({
                    "id": r["id"], "phase": r["phase"], "iteration": r["iteration"],
                    "student": r["student"], "label": label,
                    "raw_output": raw, "teacher": args.teacher,
                }, ensure_ascii=False) + "\n")
            done = min(i + args.batch_size, len(records))
            if done % (args.batch_size * 50) == 0 or done == len(records):
                print(f"  {done:,}/{len(records):,}", flush=True)

    total = sum(counts.values())
    print(f"\nDONE {tag} — {total:,} rated")
    for k in LABELS + ["unparsed"]:
        print(f"  {k:22} {counts[k]:7,}  ({100*counts[k]/max(1,total):5.1f}%)")
    print(f"  -> {out_jsonl}")


if __name__ == "__main__":
    main()
