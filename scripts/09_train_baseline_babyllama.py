"""
Train baseline BabyLlama-58M on RAW BabyLM 10M data.

This is the BASELINE. No curriculum. The student reads all 10M words
mixed together in random order, for 10 epochs (= 100M total exposures,
exactly the BabyLM 2026 strict-small training cap).

Later, we will train the same architecture on the THREE-PHASE curriculum
data instead, and compare which one scores higher on BabyLM evaluations.
That comparison is the scientific question of the paper.
"""

import os
from datasets import load_dataset
from transformers import (
    LlamaConfig, LlamaForCausalLM, AutoTokenizer,
    DataCollatorForLanguageModeling, Trainer, TrainingArguments,
)

# ─── Paths and core hyperparameters ─────────────────────────────────
TOKENIZER_DIR = "tokenizers/baseline_16k_hf"  # tokenizer trained on raw 10M
DATA_FILE     = "data/babylm10m_raw.txt"
OUTPUT_DIR    = "models/baseline_babyllama_58m"
BLOCK_SIZE    = 512                            # tokens per training chunk

# ─── Load tokenizer ─────────────────────────────────────────────────
print("Loading tokenizer ...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
print(f"  Vocab size: {tokenizer.vocab_size}")

# ─── Build BabyLlama-58M architecture (RANDOM weights) ──────────────
# Standard BabyLlama-58M config: 16 transformer layers, hidden 512,
# intermediate (MLP) 1024, 8 attention heads. With untied input/output
# embeddings the total comes out to ~58M parameters.
print("Building BabyLlama-58M architecture from scratch ...")
config = LlamaConfig(
    vocab_size            = tokenizer.vocab_size,
    hidden_size           = 512,
    intermediate_size     = 1024,
    num_hidden_layers     = 16,
    num_attention_heads   = 8,
    num_key_value_heads   = 8,
    max_position_embeddings = BLOCK_SIZE,
    rms_norm_eps          = 1e-5,
    rope_theta            = 10000.0,
    bos_token_id          = tokenizer.bos_token_id,
    eos_token_id          = tokenizer.eos_token_id,
    pad_token_id          = tokenizer.pad_token_id,
    tie_word_embeddings   = False,
    use_cache             = False,
)
model = LlamaForCausalLM(config)              # random init, NOT from_pretrained
n_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"  Model parameters: {n_params:.2f}M  (target ~58M)")

# ─── Load and tokenize data ─────────────────────────────────────────
print("Loading raw BabyLM 10M data ...")
raw = load_dataset("text", data_files={"train": DATA_FILE})
print(f"  Lines: {len(raw['train']):,}")

def tokenize_function(batch):
    return tokenizer(
        batch["text"],
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )

print("Tokenizing ...")
tokenized = raw.map(tokenize_function, batched=True,
                    remove_columns=["text"], num_proc=4)

# Pack tokens into fixed-size blocks for efficient training
def group_texts(examples):
    concat = sum(examples["input_ids"], [])
    total_length = (len(concat) // BLOCK_SIZE) * BLOCK_SIZE
    chunks = [concat[i:i+BLOCK_SIZE] for i in range(0, total_length, BLOCK_SIZE)]
    return {"input_ids": chunks, "labels": [c.copy() for c in chunks]}

print("Grouping into 512-token chunks ...")
lm_dataset = tokenized.map(group_texts, batched=True, num_proc=4)
n_chunks = len(lm_dataset["train"])
print(f"  Training chunks: {n_chunks:,}")
print(f"  Tokens per epoch: ~{n_chunks * BLOCK_SIZE:,}")
print(f"  Total tokens across 10 epochs: ~{n_chunks * BLOCK_SIZE * 10:,}")

# ─── Batch size: ALWAYS effective 256, regardless of #GPUs ──────────
# per_device is fixed at 32 (the only size proven to fit — at vocab 16k /
# seq 512 the loss upcasts a [bsz x 512 x 16000] logits tensor, so 128 OOMs).
# Effective 256 is reached via gradient accumulation, adjusted for GPU count
# so (per_device x n_gpu x grad_accum) == 256 on 1 or 2 GPUs. This permanently
# prevents the silent DataParallel batch drift.
import torch
TARGET_EFFECTIVE_BATCH = 256
PER_DEVICE_BSZ         = 32
_n_gpu     = max(1, torch.cuda.device_count())
GRAD_ACCUM = max(1, TARGET_EFFECTIVE_BATCH // (_n_gpu * PER_DEVICE_BSZ))
print(f"Effective batch size: {PER_DEVICE_BSZ * _n_gpu * GRAD_ACCUM} "
      f"(per_device={PER_DEVICE_BSZ} x n_gpu={_n_gpu} x grad_accum={GRAD_ACCUM})")

# ─── Training configuration ─────────────────────────────────────────
training_args = TrainingArguments(
    output_dir              = OUTPUT_DIR,
    num_train_epochs        = 10,             # BabyLM 2026 max
    per_device_train_batch_size = PER_DEVICE_BSZ,
    gradient_accumulation_steps = GRAD_ACCUM,
    learning_rate           = 3e-4,
    warmup_ratio            = 0.05,           # ratio, not steps — adapts to batch 256
    weight_decay            = 0.1,
    lr_scheduler_type       = "cosine",
    logging_steps           = 50,
    save_steps              = 2000,
    save_total_limit        = 3,
    bf16                    = True,
    dataloader_num_workers  = 4,
    report_to               = "none",
    seed                    = 42,
)

# ─── Train ──────────────────────────────────────────────────────────
data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
trainer = Trainer(
    model           = model,
    args            = training_args,
    train_dataset   = lm_dataset["train"],
    processing_class = tokenizer,
    data_collator   = data_collator,
)

print("Starting training ...")
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Done. Baseline saved to {OUTPUT_DIR}")