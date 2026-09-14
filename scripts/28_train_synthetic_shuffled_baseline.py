"""
28_train_synthetic_shuffled_baseline.py  —  shuffled-synthetic control 

Isolates the CURRICULUM-ORDERING effect from the data-source effect. Uses the
EXACT same 9,999,997-word synthetic corpus as the fixed curriculum
(scripts/24_train_fixed_epochs.py, the ep5 run), but sums the three
phase files and shuffles them at the sentence level BEFORE training instead of
presenting them as ordered stages. Everything else (architecture, tokenizer,
sequence length, batch size, LR, schedule, epochs, seed) is identical to
fixed_ep5, so it is directly comparable:

  baseline_ep5        (real corpus,      random order)
  fixed_ep5           (synthetic corpus, infant->toddler->child order)
  synthetic_shuffled_ep5  (synthetic corpus, random order)   <-- this script

  fixed_ep5   vs synthetic_shuffled_ep5  =  effect of ORDERING alone
  synthetic_shuffled_ep5 vs baseline_ep5 =  effect of DATA SOURCE alone


                                        9,999,997 words

Output: models/preprocess_synthetic_shuffled_baseline_ep5

"""

import os
import json
import random
import argparse

import torch
from datasets import load_dataset
from tokenizers.processors import TemplateProcessing
from transformers import (
    LlamaConfig, LlamaForCausalLM, AutoTokenizer, PreTrainedTokenizerFast,
    DataCollatorForLanguageModeling, Trainer, TrainingArguments, TrainerCallback,
)

PROJECT = "/home/sislam22/babylm2026_final"
os.chdir(PROJECT)

TOKENIZER_DIR = "tokenizers/preprocess_clean_16k_hf"
MAX_LEN       = 128
SEED          = 42

# Same three source files as the fixed curriculum (script 24) — merged, not staged.
SOURCE_FILES = [
    "phase_data/preprocess_infant_10M_v3_full.txt",
    "phase_data/preprocess_toddler_10M_v3_full.txt",
    "phase_data/preprocess_child_10M_v3_full.txt",
]

# Same word-milestone checkpoints as fixed_ep5, for a like-for-like eval sweep.
MILESTONES = [m * 1_000_000 for m in
              [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]]


def milestone_name(words):
    return f"chck_{words // 1_000_000}M"


ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=5,
                help="Epochs (5 = matches baseline_ep5 / fixed_ep5 / adaptive_ep5).")
ap.add_argument("--lr", type=str, default="3e-4")
args = ap.parse_args()

EPOCHS   = args.epochs
LR       = float(args.lr)
ROOT_OUT = f"models/preprocess_synthetic_shuffled_baseline_ep{EPOCHS}"
os.makedirs(ROOT_OUT, exist_ok=True)

# ─── tokenizer with <s> $A </s> post-processor (identical to script 24) ─────
print("Loading tokenizer + <s> $A </s> post-processor ...")
try:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
except (ValueError, KeyError):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(TOKENIZER_DIR, "tokenizer.json"),
        bos_token="<s>", eos_token="</s>", unk_token="<unk>",
        pad_token="<pad>", mask_token="<mask>", model_max_length=1024,
    )
bos, eos = tokenizer.bos_token, tokenizer.eos_token
tokenizer._tokenizer.post_processor = TemplateProcessing(
    single=f"{bos} $A {eos}",
    special_tokens=[(bos, tokenizer.bos_token_id), (eos, tokenizer.eos_token_id)],
)
_chk = tokenizer("The cat sat.")["input_ids"]
print(f"  check wrap: {_chk}  (starts {tokenizer.bos_token_id}, ends {tokenizer.eos_token_id})")
assert _chk[0] == tokenizer.bos_token_id and _chk[-1] == tokenizer.eos_token_id

# ─── build the merged + shuffled corpus ─────────────────────────────────────
MERGED_FILE = f"{ROOT_OUT}/merged_shuffled_corpus.txt"
print(f"\nMerging + shuffling source files (seed={SEED}) ...")
lines = []
for f in SOURCE_FILES:
    with open(f, encoding="utf-8") as fh:
        phase_lines = [ln.rstrip("\n") for ln in fh if ln.strip()]
    print(f"  {f}: {len(phase_lines):,} lines, {sum(len(l.split()) for l in phase_lines):,} words")
    lines.extend(phase_lines)

random.seed(SEED)
random.shuffle(lines)

os.makedirs(ROOT_OUT, exist_ok=True)
with open(MERGED_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

n_words = sum(len(l.split()) for l in lines)
n_lines = len(lines)
print(f"  merged + shuffled: {n_lines:,} lines, {n_words:,} words -> {MERGED_FILE}")
assert n_words == 9_999_997, f"expected 9,999,997 words, got {n_words:,} — check source files"

# ─── effective batch 256 across visible GPUs (identical to script 24) ───────
TARGET_EFFECTIVE_BATCH = 256
PER_DEVICE_BSZ = 64
_n_gpu     = max(1, torch.cuda.device_count())
GRAD_ACCUM = max(1, TARGET_EFFECTIVE_BATCH // (_n_gpu * PER_DEVICE_BSZ))
EFF_BATCH  = PER_DEVICE_BSZ * _n_gpu * GRAD_ACCUM
print(f"\nEpochs: {EPOCHS}   LR: {LR}   Output: {ROOT_OUT}")
print(f"Effective batch: {EFF_BATCH} "
      f"(per_device={PER_DEVICE_BSZ} x n_gpu={_n_gpu} x grad_accum={GRAD_ACCUM})")


class WordMilestoneCallback(TrainerCallback):
    """Snapshot the model when cumulative WORDS-SEEN crosses each milestone."""

    def __init__(self, milestones, root_out, tokenizer, eff_batch, wpe):
        self.milestones = sorted(milestones)
        self.root_out   = root_out
        self.tokenizer  = tokenizer
        self.eff_batch  = eff_batch
        self.wpe        = wpe
        self.cum_words  = 0.0
        self.next_idx   = 0
        self._last_step = 0

    def on_step_end(self, args_, state, control, **kwargs):
        delta = state.global_step - self._last_step
        self._last_step = state.global_step
        self.cum_words += delta * self.eff_batch * self.wpe
        model = kwargs["model"]
        to_save = model.module if hasattr(model, "module") else model
        while (self.next_idx < len(self.milestones)
               and self.cum_words >= self.milestones[self.next_idx]):
            m   = self.milestones[self.next_idx]
            out = f"{self.root_out}/{milestone_name(m)}"
            to_save.save_pretrained(out)
            self.tokenizer.save_pretrained(out)
            print(f"  [milestone] ~{self.cum_words/1e6:.2f}M words seen "
                  f"-> saved {out}", flush=True)
            self.next_idx += 1


print("\nBuilding BabyLlama-58M from scratch ...")
config = LlamaConfig(
    vocab_size=tokenizer.vocab_size, hidden_size=512, intermediate_size=1024,
    num_hidden_layers=16, num_attention_heads=8, num_key_value_heads=8,
    max_position_embeddings=512, rms_norm_eps=1e-5, rope_theta=10000.0,
    bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id, tie_word_embeddings=False, use_cache=False,
)
model = LlamaForCausalLM(config)
print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

# ─── tokenize the merged, shuffled corpus (one pass, no phase structure) ────
print("\nLoading + tokenizing merged corpus (one sentence per example, NO concatenation) ...")
raw = load_dataset("text", data_files={"train": MERGED_FILE})
raw = raw.filter(lambda b: [len(t.strip()) > 0 for t in b["text"]], batched=True)

def tok_fn(b):
    return tokenizer(b["text"], truncation=True, max_length=MAX_LEN)  # <s>..</s> auto

train_ds = raw.map(tok_fn, batched=True, remove_columns=["text"], num_proc=4)["train"]
wpe = n_words / max(1, n_lines)

cb = WordMilestoneCallback(MILESTONES, ROOT_OUT, tokenizer, EFF_BATCH, wpe)
data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir=ROOT_OUT, num_train_epochs=EPOCHS,
    per_device_train_batch_size=PER_DEVICE_BSZ, gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR, warmup_ratio=0.05, weight_decay=0.1,
    lr_scheduler_type="cosine", logging_steps=100, save_strategy="no",
    bf16=True, dataloader_num_workers=4, report_to="none", seed=SEED,
)
trainer = Trainer(
    model=model, args=training_args, train_dataset=train_ds,
    processing_class=tokenizer, data_collator=data_collator, callbacks=[cb],
)

print(f"\n{'='*60}")
print(f"SHUFFLED-SYNTHETIC BASELINE ({EPOCHS} epochs)  —  {n_words:,} words, "
      f"{n_lines:,} sentences, NO phase ordering")
print(f"{'='*60}")
print("Starting training ...")
trainer.train()
trainer.save_model(ROOT_OUT)
tokenizer.save_pretrained(ROOT_OUT)

with open(f"{ROOT_OUT}/train_word_count.json", "w") as f:
    json.dump({"source_files": SOURCE_FILES, "epochs": EPOCHS,
               "train_words": n_words, "shuffle_seed": SEED}, f, indent=2)

print(f"\n{'='*60}")
print(f"SHUFFLED-SYNTHETIC BASELINE ({EPOCHS} epochs, LR {LR}) COMPLETE")
print(f"Final model: {ROOT_OUT}")
print(f"Total training words: {n_words:,}")
print(f"Milestone checkpoints saved: {cb.next_idx}/{len(MILESTONES)} "
      f"(cum words ~{cb.cum_words/1e6:.2f}M)")
print(f"{'='*60}")
