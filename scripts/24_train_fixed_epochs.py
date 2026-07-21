"""
24_train_fixed_epochs.py  —  epochs-ablation of the fixed curriculum (full 10M)

Identical recipe to scripts/22_train_fixed_full10m.py (clean tokenizer,
single-sentence <s></s>, full-10M clean data, effective batch 256,
WORD-MILESTONE checkpoints) EXCEPT the epochs-per-phase is a CLI argument.
Only knob that moves is --epochs; learning rate / schedule / data / arch are
untouched, so the run is directly comparable to the 10-epoch reference
(models/preprocess_curriculum_babyllama_58m_full10m).

Output: models/preprocess_curriculum_babyllama_58m_full10m_ep{N}

Run one config per GPU:
  CUDA_VISIBLE_DEVICES=0 nohup python -u scripts/24_train_fixed_epochs.py --epochs 5 > logs/fixed_ep5.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 nohup python -u scripts/24_train_fixed_epochs.py --epochs 1 > logs/fixed_ep1.log 2>&1 &
Resume from a later phase:
  CUDA_VISIBLE_DEVICES=0 python -u scripts/24_train_fixed_epochs.py --epochs 5 --start_phase 2
"""

import os
import json
import argparse

import torch
from datasets import load_dataset
from tokenizers.processors import TemplateProcessing
from transformers import (
    LlamaConfig, LlamaForCausalLM, AutoTokenizer,
    DataCollatorForLanguageModeling, Trainer, TrainingArguments, TrainerCallback,
)

PROJECT = "/home/sislam22/babylm2026_final"
os.chdir(PROJECT)

TOKENIZER_DIR = "tokenizers/preprocess_clean_16k_hf"
MAX_LEN       = 128

PHASES = [
    ("phase1_infant",  "phase_data/preprocess_infant_10M_v3_full.txt"),
    ("phase2_toddler", "phase_data/preprocess_toddler_10M_v3_full.txt"),
    ("phase3_child",   "phase_data/preprocess_child_10M_v3_full.txt"),
]

# Leaderboard checkpoints at these words-SEEN milestones (log-spaced 1M..100M).
# A shorter run simply stops crossing the list early (ep5 -> up to 50M, ep1 -> 10M).
MILESTONES = [m * 1_000_000 for m in
              [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]]


def milestone_name(words):
    return f"chck_{words // 1_000_000}M"


ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=10,
                help="Epochs per phase (10 = the reference; try 5, 1).")
ap.add_argument("--lr", type=str, default="3e-4",
                help="Peak LR (isolate the LR lever by keeping --epochs at the original 10).")
ap.add_argument("--start_phase", type=int, default=1, choices=[1, 2, 3],
                help="Phase to start from (1=infant, 2=toddler, 3=child).")
args = ap.parse_args()

EPOCHS   = args.epochs
LR       = float(args.lr)
_base    = f"models/preprocess_curriculum_babyllama_58m_full10m_ep{EPOCHS}"
ROOT_OUT = _base if args.lr == "3e-4" else f"{_base}_lr{args.lr}"
os.makedirs(ROOT_OUT, exist_ok=True)

# ─── tokenizer with <s> $A </s> post-processor ──────────────────────
print("Loading tokenizer + <s> $A </s> post-processor ...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
bos, eos = tokenizer.bos_token, tokenizer.eos_token
tokenizer._tokenizer.post_processor = TemplateProcessing(
    single=f"{bos} $A {eos}",
    special_tokens=[(bos, tokenizer.bos_token_id), (eos, tokenizer.eos_token_id)],
)
_chk = tokenizer("The cat sat.")["input_ids"]
print(f"  check wrap: {_chk}  (starts {tokenizer.bos_token_id}, ends {tokenizer.eos_token_id})")
assert _chk[0] == tokenizer.bos_token_id and _chk[-1] == tokenizer.eos_token_id

# ─── effective batch 256 across visible GPUs ────────────────────────
TARGET_EFFECTIVE_BATCH = 256
PER_DEVICE_BSZ = 64
_n_gpu     = max(1, torch.cuda.device_count())
GRAD_ACCUM = max(1, TARGET_EFFECTIVE_BATCH // (_n_gpu * PER_DEVICE_BSZ))
EFF_BATCH  = PER_DEVICE_BSZ * _n_gpu * GRAD_ACCUM
print(f"Epochs/phase: {EPOCHS}   LR: {LR}   Output: {ROOT_OUT}")
print(f"Effective batch: {EFF_BATCH} "
      f"(per_device={PER_DEVICE_BSZ} x n_gpu={_n_gpu} x grad_accum={GRAD_ACCUM})")


class WordMilestoneCallback(TrainerCallback):
    """Snapshot the model when cumulative WORDS-SEEN crosses each milestone.

    A single instance is shared across all phases, so the count is global.
    Call set_phase(words_per_example) before each phase's Trainer.train().
    """

    def __init__(self, milestones, root_out, tokenizer, eff_batch):
        self.milestones = sorted(milestones)
        self.root_out   = root_out
        self.tokenizer  = tokenizer
        self.eff_batch  = eff_batch
        self.cum_words  = 0.0
        self.wpe        = 0.0   # words per example for the current phase
        self.next_idx   = 0
        self._last_step = 0

    def set_phase(self, words_per_example):
        self.wpe        = words_per_example
        self._last_step = 0     # global_step restarts with each new Trainer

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


def build_fresh_model():
    print("Building BabyLlama-58M from scratch ...")
    config = LlamaConfig(
        vocab_size=tokenizer.vocab_size, hidden_size=512, intermediate_size=1024,
        num_hidden_layers=16, num_attention_heads=8, num_key_value_heads=8,
        max_position_embeddings=512, rms_norm_eps=1e-5, rope_theta=10000.0,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id, tie_word_embeddings=False, use_cache=False,
    )
    return LlamaForCausalLM(config)


def prepare_dataset(data_file):
    raw = load_dataset("text", data_files={"train": data_file})
    raw = raw.filter(lambda b: [len(t.strip()) > 0 for t in b["text"]], batched=True)
    def tok_fn(b):
        return tokenizer(b["text"], truncation=True, max_length=MAX_LEN)  # <s>..</s> auto
    return raw.map(tok_fn, batched=True, remove_columns=["text"], num_proc=4)["train"]


def word_count(data_file):
    n_words = n_lines = 0
    with open(data_file, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                n_words += len(ln.split())
                n_lines += 1
    return n_words, n_lines


# ─── build / resume model + global milestone counter ────────────────
cb = WordMilestoneCallback(MILESTONES, ROOT_OUT, tokenizer, EFF_BATCH)

if args.start_phase == 1:
    model = build_fresh_model()
else:
    prev_dir = f"{ROOT_OUT}/{PHASES[args.start_phase - 2][0]}"
    print(f"Resuming: loading checkpoint from {prev_dir}")
    model = LlamaForCausalLM.from_pretrained(prev_dir)
    # seed the global word counter with the phases we are skipping (EPOCHS each)
    for i in range(args.start_phase - 1):
        w, _ = word_count(PHASES[i][1])
        cb.cum_words += w * EPOCHS
    while (cb.next_idx < len(cb.milestones)
           and cb.cum_words >= cb.milestones[cb.next_idx]):
        cb.next_idx += 1   # don't re-save milestones already passed

print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
total_train_words = 0

for phase_idx, (phase_name, data_file) in enumerate(PHASES, start=1):
    if phase_idx < args.start_phase:
        print(f"Skipping {phase_name} (start_phase={args.start_phase})")
        continue

    out_dir = f"{ROOT_OUT}/{phase_name}"
    train_ds = prepare_dataset(data_file)
    n_words, n_lines = word_count(data_file)
    total_train_words += n_words
    wpe = n_words / max(1, n_lines)
    cb.set_phase(wpe)

    print(f"\n{'='*60}")
    print(f"PHASE {phase_idx}: {phase_name}  ({EPOCHS} epochs)")
    print(f"  {n_words:,} words, {n_lines:,} sentences (wpe={wpe:.2f})")
    print(f"  cumulative words seen so far: ~{cb.cum_words/1e6:.2f}M")
    print(f"{'='*60}")

    training_args = TrainingArguments(
        output_dir=out_dir, num_train_epochs=EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BSZ, gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR, warmup_ratio=0.05, weight_decay=0.1,
        lr_scheduler_type="cosine", logging_steps=100, save_strategy="no",
        bf16=True, dataloader_num_workers=4, report_to="none", seed=42,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_ds,
        processing_class=tokenizer, data_collator=data_collator, callbacks=[cb],
    )
    print(f"Starting phase {phase_idx} training ...")
    trainer.train()
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Phase {phase_idx} ({phase_name}) DONE -> {out_dir}")
    model = trainer.model

with open(f"{ROOT_OUT}/train_word_count.json", "w") as f:
    json.dump({"phases": [p[0] for p in PHASES], "epochs": EPOCHS,
               "train_words": total_train_words}, f, indent=2)

print(f"\n{'='*60}")
print(f"FIXED CURRICULUM (FULL 10M, {EPOCHS} epochs, LR {LR}) COMPLETE")
print(f"Final model: {ROOT_OUT}/phase3_child")
print(f"Total training words: {total_train_words:,}")
print(f"Milestone checkpoints saved: {cb.next_idx}/{len(MILESTONES)} "
      f"(cum words ~{cb.cum_words/1e6:.2f}M)")
print(f"{'='*60}")
