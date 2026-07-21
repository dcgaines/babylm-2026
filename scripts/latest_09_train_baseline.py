"""
latest_09_train_baseline.py  —  FINAL-run baseline (single-sentence, <s></s>, no concatenation)

Differences vs 09_train_baseline_babyllama.py:
  - Tokenizer gets a post-processor template "<s> $A </s>", so EVERY sentence
    (in training AND in the eval, which loads this saved tokenizer) is wrapped
    with <s>...</s>. Fixes the sentence start/end signal + train/eval consistency.
  - ONE SENTENCE PER EXAMPLE: no concatenation / no 512-block packing. The data
    collator pads each batch dynamically (long lines truncated to 128 tokens).
Everything else identical: BabyLlama-58M, 16k vocab, effective batch 256, 10 epochs, seed 42.

Output: models/latest_baseline_babyllama_58m/
Run:    CUDA_VISIBLE_DEVICES=0 python -u scripts/latest_09_train_baseline.py
"""
import os
import json
import torch
from datasets import load_dataset
from tokenizers.processors import TemplateProcessing
from transformers import (
    LlamaConfig, LlamaForCausalLM, AutoTokenizer,
    DataCollatorForLanguageModeling, Trainer, TrainingArguments,
)

PROJECT = "/home/sislam22/babylm2026_final"
os.chdir(PROJECT)
TOKENIZER_DIR = "tokenizers/preprocess_clean_16k_hf"
DATA_FILE     = "data/preprocess_babylm10m_clean.txt"
OUTPUT_DIR    = "models/preprocess_baseline_babyllama_58m"
MAX_LEN       = 128   # truncate long lines (most child-directed lines are short)

print("Loading tokenizer and adding <s> $A </s> post-processor ...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
bos, eos = tokenizer.bos_token, tokenizer.eos_token
tokenizer._tokenizer.post_processor = TemplateProcessing(
    single=f"{bos} $A {eos}",
    special_tokens=[(bos, tokenizer.bos_token_id), (eos, tokenizer.eos_token_id)],
)
# sanity: confirm <s>..</s> now added by default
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
    return tokenizer(b["text"], truncation=True, max_length=MAX_LEN)  # <s>..</s> auto
ds = raw.map(tok_fn, batched=True, remove_columns=["text"], num_proc=4)["train"]
print(f"  training examples (sentences): {len(ds):,}")

# effective batch ALWAYS 256, using all visible GPUs (DataParallel).
# per_device x n_gpu x grad_accum == 256 on 1 or 2 GPUs.
TARGET_EFFECTIVE_BATCH = 256
PER_DEVICE_BSZ = 64
_n_gpu     = max(1, torch.cuda.device_count())
GRAD_ACCUM = max(1, TARGET_EFFECTIVE_BATCH // (_n_gpu * PER_DEVICE_BSZ))
print(f"Effective batch: {PER_DEVICE_BSZ*_n_gpu*GRAD_ACCUM} "
      f"(per_device={PER_DEVICE_BSZ} x n_gpu={_n_gpu} x grad_accum={GRAD_ACCUM})")

args = TrainingArguments(
    output_dir=OUTPUT_DIR, num_train_epochs=10,
    per_device_train_batch_size=PER_DEVICE_BSZ, gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=3e-4, warmup_ratio=0.05, weight_decay=0.1,
    lr_scheduler_type="cosine", logging_steps=100, save_strategy="no",
    bf16=True, dataloader_num_workers=4, report_to="none", seed=42,
)
trainer = Trainer(
    model=model, args=args, train_dataset=ds, processing_class=tokenizer,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)
print("Training latest baseline ...")
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)   # saves the <s>..</s> post-processor too
n_words = sum(len(l.split()) for l in open(DATA_FILE, encoding="utf-8") if l.strip())
with open(f"{OUTPUT_DIR}/train_word_count.json", "w") as f:
    json.dump({"data_file": DATA_FILE, "train_words": n_words, "examples": len(ds)}, f, indent=2)
print(f"Done. Saved to {OUTPUT_DIR} | total training words: {n_words:,}")
