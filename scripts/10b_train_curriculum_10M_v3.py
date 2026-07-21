"""
10b_train_curriculum_10M_v3.py

Train BabyLlama-58M on the v3 10M corpus built by script 14b_build_10M_v3.py.
Curriculum order: infant → toddler → child (10 epochs each phase).

Data files (from 14b_build_10M_v3.py — seed-based generation, no word-count bounds):
  phase_data/infant_10M_v3.txt   (2,360,361 words)
  phase_data/toddler_10M_v3.txt  (3,819,819 words)
  phase_data/child_10M_v3.txt    (3,819,820 words)

Usage:
  python scripts/10b_train_curriculum_10M_v3.py
  python scripts/10b_train_curriculum_10M_v3.py --start_phase 2   # resume from toddler
  python scripts/10b_train_curriculum_10M_v3.py --start_phase 3   # resume from child
"""

import os
import argparse
from datasets import load_dataset
from transformers import (
    LlamaConfig, LlamaForCausalLM, AutoTokenizer,
    DataCollatorForLanguageModeling, Trainer, TrainingArguments,
)

ap = argparse.ArgumentParser()
ap.add_argument("--start_phase", type=int, default=1, choices=[1, 2, 3],
                help="Phase to start from (1=infant, 2=toddler, 3=child).")
args = ap.parse_args()

TOKENIZER_DIR = "tokenizers/baseline_16k_hf"
BLOCK_SIZE    = 512
ROOT_OUT      = "models/curriculum_babyllama_58m_10M_v3"

# ─── Batch size: ALWAYS effective 256, regardless of #GPUs ──────────
# per_device fixed at 32 (the only size proven to fit — at vocab 16k / seq 512
# the loss upcasts a [bsz x 512 x 16000] logits tensor, so 128 OOMs). Effective
# 256 is reached via gradient accumulation, adjusted for GPU count so
# (per_device x n_gpu x grad_accum) == 256. Prevents the silent DataParallel
# batch drift that gave the earlier run batch 64.
import torch
TARGET_EFFECTIVE_BATCH = 256
PER_DEVICE_BSZ         = 32
_n_gpu     = max(1, torch.cuda.device_count())
GRAD_ACCUM = max(1, TARGET_EFFECTIVE_BATCH // (_n_gpu * PER_DEVICE_BSZ))
print(f"Effective batch size: {PER_DEVICE_BSZ * _n_gpu * GRAD_ACCUM} "
      f"(per_device={PER_DEVICE_BSZ} x n_gpu={_n_gpu} x grad_accum={GRAD_ACCUM})")

PHASES = [
    ("phase1_infant",  "phase_data/infant_10M_v3.txt"),
    ("phase2_toddler", "phase_data/toddler_10M_v3.txt"),
    ("phase3_child",   "phase_data/child_10M_v3.txt"),
]
os.makedirs(ROOT_OUT, exist_ok=True)

print("Loading tokenizer ...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
print(f"  Vocab size: {tokenizer.vocab_size}")


def build_fresh_model():
    print("Building BabyLlama-58M from scratch ...")
    config = LlamaConfig(
        vocab_size               = tokenizer.vocab_size,
        hidden_size              = 512,
        intermediate_size        = 1024,
        num_hidden_layers        = 16,
        num_attention_heads      = 8,
        num_key_value_heads      = 8,
        max_position_embeddings  = BLOCK_SIZE,
        rms_norm_eps             = 1e-5,
        rope_theta               = 10000.0,
        bos_token_id             = tokenizer.bos_token_id,
        eos_token_id             = tokenizer.eos_token_id,
        pad_token_id             = tokenizer.pad_token_id,
        tie_word_embeddings      = False,
        use_cache                = False,
    )
    return LlamaForCausalLM(config)

if args.start_phase == 1:
    model = build_fresh_model()
else:
    prev_name = PHASES[args.start_phase - 2][0]
    prev_dir  = f"{ROOT_OUT}/{prev_name}"
    print(f"Resuming: loading checkpoint from {prev_dir}")
    model = LlamaForCausalLM.from_pretrained(prev_dir)

n_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"Model parameters: {n_params:.2f}M (target ~58M)")

data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

for phase_idx, (phase_name, data_file) in enumerate(PHASES, start=1):
    if phase_idx < args.start_phase:
        print(f"Skipping {phase_name} (start_phase={args.start_phase})")
        continue

    print(f"\n{'='*60}")
    print(f"PHASE {phase_idx}: {phase_name}")
    print(f"Data file: {data_file}")
    print(f"{'='*60}")

    out_dir = f"{ROOT_OUT}/{phase_name}"
    train_ds = prepare_dataset(data_file)
    n_chunks = len(train_ds)
    with open(data_file) as f:
        n_words = sum(len(l.split()) for l in f)
    print(f"  Words in phase: {n_words:,}")
    print(f"  Training chunks: {n_chunks:,}")
    print(f"  Tokens per epoch: ~{n_chunks * BLOCK_SIZE:,}")
    print(f"  Total tokens this phase (10 epochs): ~{n_chunks * BLOCK_SIZE * 10:,}")

    training_args = TrainingArguments(
        output_dir                  = out_dir,
        num_train_epochs            = 10,
        per_device_train_batch_size = PER_DEVICE_BSZ,
        gradient_accumulation_steps = GRAD_ACCUM,
        learning_rate               = 3e-4,
        warmup_ratio                = 0.05,      # ratio, not steps — adapts to batch 256
        weight_decay                = 0.1,
        lr_scheduler_type           = "cosine",
        logging_steps               = 50,
        save_steps                  = 2000,
        save_total_limit            = 3,
        bf16                        = True,
        dataloader_num_workers      = 4,
        report_to                   = "none",
        seed                        = 42,
    )

    trainer = Trainer(
        model            = model,
        args             = training_args,
        train_dataset    = train_ds,
        processing_class = tokenizer,
        data_collator    = data_collator,
    )

    print(f"Starting phase {phase_idx} training ...")
    trainer.train()
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Phase {phase_idx} ({phase_name}) DONE. Saved to {out_dir}")

    model = trainer.model

print(f"\n{'='*60}")
print(f"CURRICULUM TRAINING COMPLETE")
print(f"Final model: {ROOT_OUT}/phase3_child  (v3 — generate-framed seed-based data)")
print(f"{'='*60}")
