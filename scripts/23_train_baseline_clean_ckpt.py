"""
23_train_baseline_clean_ckpt.py  —  CLEAN 9.02M baseline WITH milestone checkpoints

Same recipe as latest_09_train_baseline.py (clean tokenizer, clean 9.02M corpus,
single-sentence, <s></s>, no packing, effective batch 256, 10 epochs, seed 42),
but adds the WordMilestoneCallback so the baseline saves the 19 chck_* revisions
(chck_1M..chck_100M) like the fixed + adaptive models — giving a consistent
checkpoint-sweep leaderboard row. NOTE: 9.02M words x 10 epochs ~= 90.2M words
seen, so chck_100M is NOT reached (18/19 checkpoints expected) — inherent to the
smaller cleaned-real budget, not a bug.

Output: models/preprocess_baseline_babyllama_58m_ckpt  (new dir; the older
preprocess_baseline_babyllama_58m is preserved).

Run (GPU0 only):
  CUDA_VISIBLE_DEVICES=0 python -u scripts/23_train_baseline_clean_ckpt.py
"""
import os
import json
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

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=10)
EPOCHS = parser.parse_args().epochs

TOKENIZER_DIR = "tokenizers/preprocess_clean_16k_hf"
DATA_FILE     = "data/preprocess_babylm10m_clean.txt"
OUTPUT_DIR    = "models/preprocess_baseline_babyllama_58m_ckpt"
if EPOCHS != 10:
    OUTPUT_DIR += f"_ep{EPOCHS}"
MAX_LEN       = 128

MILESTONES = [m * 1_000_000 for m in
              [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]]


def milestone_name(words):
    return f"chck_{words // 1_000_000}M"


os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading tokenizer + <s> $A </s> post-processor ...")
try:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
except (ValueError, KeyError):
    # tokenizer_config.json declares TokenizersBackend (saved under transformers 5.x);
    # transformers 4.x can't resolve it, so load the real tokenizer from tokenizer.json.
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

print("Building BabyLlama-58M ...")
config = LlamaConfig(
    vocab_size=tokenizer.vocab_size, hidden_size=512, intermediate_size=1024,
    num_hidden_layers=16, num_attention_heads=8, num_key_value_heads=8,
    max_position_embeddings=512, rms_norm_eps=1e-5, rope_theta=10000.0,
    bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id, tie_word_embeddings=False, use_cache=False,
)
model = LlamaForCausalLM(config)
print(f"  params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

print("Loading data (one sentence per example, NO concatenation) ...")
raw = load_dataset("text", data_files={"train": DATA_FILE})
raw = raw.filter(lambda b: [len(t.strip()) > 0 for t in b["text"]], batched=True)
def tok_fn(b):
    return tokenizer(b["text"], truncation=True, max_length=MAX_LEN)
ds = raw.map(tok_fn, batched=True, remove_columns=["text"], num_proc=4)["train"]

n_words = n_lines = 0
with open(DATA_FILE, encoding="utf-8") as f:
    for ln in f:
        if ln.strip():
            n_words += len(ln.split()); n_lines += 1
wpe = n_words / max(1, n_lines)
print(f"  training examples (sentences): {len(ds):,} | words {n_words:,} | wpe {wpe:.2f}")

TARGET_EFFECTIVE_BATCH = 256
PER_DEVICE_BSZ = 64
_n_gpu     = max(1, torch.cuda.device_count())
GRAD_ACCUM = max(1, TARGET_EFFECTIVE_BATCH // (_n_gpu * PER_DEVICE_BSZ))
EFF_BATCH  = PER_DEVICE_BSZ * _n_gpu * GRAD_ACCUM
print(f"Effective batch: {EFF_BATCH} "
      f"(per_device={PER_DEVICE_BSZ} x n_gpu={_n_gpu} x grad_accum={GRAD_ACCUM})")


class WordMilestoneCallback(TrainerCallback):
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
        m_ = kwargs["model"]
        to_save = m_.module if hasattr(m_, "module") else m_
        while (self.next_idx < len(self.milestones)
               and self.cum_words >= self.milestones[self.next_idx]):
            out = f"{self.root_out}/{milestone_name(self.milestones[self.next_idx])}"
            to_save.save_pretrained(out)
            self.tokenizer.save_pretrained(out)
            print(f"  [milestone] ~{self.cum_words/1e6:.2f}M words seen -> saved {out}", flush=True)
            self.next_idx += 1


cb = WordMilestoneCallback(MILESTONES, OUTPUT_DIR, tokenizer, EFF_BATCH, wpe)

args = TrainingArguments(
    output_dir=OUTPUT_DIR, num_train_epochs=EPOCHS,
    per_device_train_batch_size=PER_DEVICE_BSZ, gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=3e-4, warmup_ratio=0.05, weight_decay=0.1,
    lr_scheduler_type="cosine", logging_steps=100, save_strategy="no",
    bf16=True, dataloader_num_workers=4, report_to="none", seed=42,
)
trainer = Trainer(
    model=model, args=args, train_dataset=ds, processing_class=tokenizer,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False), callbacks=[cb],
)
print("Training clean baseline (with milestone checkpoints) ...")
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
with open(f"{OUTPUT_DIR}/train_word_count.json", "w") as f:
    json.dump({"data_file": DATA_FILE, "train_words": n_words, "examples": len(ds)}, f, indent=2)
print(f"Done. Saved to {OUTPUT_DIR} | words {n_words:,} | "
      f"milestone checkpoints {cb.next_idx}/{len(MILESTONES)} (cum ~{cb.cum_words/1e6:.2f}M)")
