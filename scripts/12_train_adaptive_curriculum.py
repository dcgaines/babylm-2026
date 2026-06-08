"""
12_train_adaptive_curriculum.py  (v4 — sequential phases, dual GPU parallel teachers)

Training structure (sequential per phase):
  Phase 1 (infant):  infant_A  → infant_B1  → infant_B2  → ... → infant_B10
  Phase 2 (toddler): toddler_A → toddler_B1 → toddler_B2 → ... → toddler_B10
  Phase 3 (child):   child_A   → child_B1   → child_B2   → ... → child_B10

Teachers run in parallel: Llama-3.2-1B-Instruct on GPU0, Qwen2.5-1.5B-Instruct on GPU1.
Student trains on GPU0. During teacher generation student is moved to CPU (58M, negligible).

Data: phase_data/{phase}_A_10M.txt  (created by 11b_prepare_adaptive_A_10M.py)

Usage:
  # Pilot smoke test (1 B-iter per phase, 10K words each):
  python scripts/12_train_adaptive_curriculum.py --pilot

  # Full run:
  nohup python -u scripts/12_train_adaptive_curriculum.py \\
    > logs/adaptive_v2.log 2>&1 &

  # Resume (e.g. infant done, restart toddler from A):
  python -u scripts/12_train_adaptive_curriculum.py \\
    --start_phase 2 --resume_from models/adaptive_babyllama_58m_v2/infant_B_iter10

  # Resume mid-phase (e.g. infant B_iter3 done):
  python -u scripts/12_train_adaptive_curriculum.py \\
    --start_phase 1 --start_iter 4 \\
    --resume_from models/adaptive_babyllama_58m_v2/infant_B_iter3
"""

import os
import json
import random
import re
import argparse
from pathlib import Path

import torch
import torch.multiprocessing as mp
from transformers import AutoTokenizer, AutoModelForCausalLM

# ── constants (module-level — reimported safely by spawned subprocesses) ────────
WORD_RANGE = {
    "infant":  (3, 7),
    "toddler": (8, 15),
    "child":   (15, 30),
}

LEAD_BULLET  = re.compile(r"^\s*(?:[\*\-•–—]+|\d+[\.\)])\s*")
MARKDOWN_BOLD = re.compile(r"\*{1,2}|_{1,2}")

BAD_STARTS = [
    "here are", "below are", "examples", "learner",
    "correction", "output", "note", "sentence", "rewrite",
]

CORRECTIVE_INSTRUCTIONS = {
    "infant": (
        "Below are text fragments from a young language learner. They contain mistakes.\n"
        "Generate 30 NEW grammatically correct sentences in infant-level English.\n"
        "Rules: subject-verb-object, present tense, basic everyday words, 3 to 7 words each.\n"
        "Do NOT imitate the learner's mistakes. No numbering, bullets, names, dates, or labels.\n"
        "Output one clean sentence per line.\n\n"
        "Target style:\n"
        "The dog sees the ball.\n"
        "Mama gives me bread.\n"
        "The cat eats food.\n"
        "The baby wants milk.\n"
        "The bird flies away.\n"
        "I like my toy.\n"
        "We go to the park.\n"
    ),
    "toddler": (
        "Below are text fragments from a child language learner. They may contain mistakes.\n"
        "Generate 25 NEW grammatically correct sentences at toddler level (8 to 15 words each).\n"
        "Rules: simple conjunctions (and, but, because, when), prepositional phrases, adjectives.\n"
        "Do NOT imitate the learner's mistakes. No numbering, bullets, names, dates, or labels.\n"
        "Output one clean sentence per line.\n\n"
        "Target style:\n"
        "When it rained, the children ran inside because they were getting wet.\n"
        "My little brother is sad because his red balloon flew into the tree.\n"
        "The big yellow bus stopped at the corner and the kids got out.\n"
        "She wants to play outside but she has to finish her work first.\n"
        "The puppy and the kitten ran around the yard all afternoon.\n"
    ),
    "child": (
        "Below are text fragments from a child language learner. They may contain mistakes.\n"
        "Generate 20 NEW grammatically correct sentences at child level (15 to 30 words each).\n"
        "Rules: subordinate clauses, relative clauses, discourse connectives (although, however, despite).\n"
        "Do NOT imitate the learner's mistakes. No numbering, bullets, names, dates, or labels.\n"
        "Output one clean sentence per line.\n\n"
        "Target style:\n"
        "The team worked together carefully, and everyone agreed that the final result was better than expected.\n"
        "When the weather changed suddenly, they had to adjust their plans and find something else to do.\n"
        "Although she was nervous at first, she kept practicing and eventually found a way to solve the problem.\n"
        "He learned from his mistakes and tried a completely different approach the next time he faced that challenge.\n"
        "They discovered that working together and sharing ideas often led to much better results than working alone.\n"
    ),
}


# ── minimal filter ─────────────────────────────────────────────────────────────
def clean_candidate_line(line, phase):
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

    tokens = line.split()
    min_w, max_w = WORD_RANGE[phase]
    if not (min_w <= len(tokens) <= max_w):
        return None

    if not line.endswith((".", "!", "?")):
        line += "."

    return line


# ── teacher worker (module-level so spawn can pickle it) ──────────────────────
def _teacher_worker(phase, s_out_file, out_file, stats_file,
                    model_path, gpu_id, target_words):
    """Spawned subprocess: load teacher on gpu_id, generate corrective text, write output."""
    # Must set CUDA_VISIBLE_DEVICES before any CUDA initialisation.
    # Each worker sees only its own physical GPU as cuda:0.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = "cuda:0"

    with open(s_out_file, encoding="utf-8") as f:
        s_outs = [l.strip() for l in f if l.strip()]

    t_tok = AutoTokenizer.from_pretrained(model_path)
    if t_tok.pad_token is None:
        t_tok.pad_token = t_tok.eos_token
    t_tok.padding_side = "left"

    t_model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16
    ).to(device).eval()

    instruction = CORRECTIVE_INSTRUCTIONS[phase]
    lines, written, calls = [], 0, 0
    seen = set()

    min_w = WORD_RANGE[phase][0]
    while (target_words - written) >= min_w and calls < 20_000:
        batch = random.sample(s_outs, min(4, len(s_outs)))
        user_msg = (instruction + "\nLearner outputs:\n" +
                    "\n".join("- " + o for o in batch))

        chat = t_tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = t_tok(chat, return_tensors="pt", return_token_type_ids=False,
                       truncation=True, max_length=2048).to(device)

        with torch.no_grad():
            out = t_model.generate(
                **inputs, max_new_tokens=400,
                do_sample=True, temperature=0.75, top_p=0.9,
                pad_token_id=t_tok.eos_token_id,
            )

        gen = t_tok.decode(out[0, inputs["input_ids"].shape[1]:],
                           skip_special_tokens=True)

        for raw_line in gen.splitlines():
            line = clean_candidate_line(raw_line, phase)
            if line is None:
                continue
            key = line.lower()
            if key in seen:
                continue
            wc = len(line.split())
            if written + wc > target_words:
                continue
            seen.add(key)
            lines.append(line)
            written += wc
            if (target_words - written) < 3:
                break

        calls += 1
        if calls % 20 == 0:
            print(f"    [teacher gpu{gpu_id}] calls={calls} "
                  f"words={written:,}/{target_words:,}", flush=True)

    with open(out_file, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    with open(stats_file, "w") as f:
        json.dump({"gpu": gpu_id, "words": written, "calls": calls}, f)

    print(f"  [teacher gpu{gpu_id}] DONE: {written:,} words / {calls} calls", flush=True)


# ── everything below only runs in the parent process ──────────────────────────
if __name__ == "__main__":
    # Restrict Trainer (student) to GPU0 only — prevents DataParallel NCCL errors.
    # Teacher workers override this themselves before CUDA init.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    from datasets import load_dataset
    from transformers import (
        LlamaConfig, LlamaForCausalLM,
        DataCollatorForLanguageModeling, Trainer, TrainingArguments,
    )

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    os.chdir(PROJECT_ROOT)

    TOKENIZER_DIR        = "tokenizers/baseline_16k_hf"
    BLOCK_SIZE           = 512
    ROOT_OUT             = "models/adaptive_babyllama_58m_v2"
    PHASES               = ["infant", "toddler", "child"]
    ITERATIONS_PER_PHASE = 10
    STUDENT_GPU          = 0

    B_BUDGETS_PER_PHASE = {
        "infant":  1_451_754,
        "toddler": 1_774_123,
        "child":   1_774_120,
    }

    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true",
                    help="1 B-iter per phase, 10K words each — quick smoke test")
    ap.add_argument("--resume_from", default=None,
                    help="Checkpoint path to load student from")
    ap.add_argument("--start_phase", type=int, default=1, choices=[1, 2, 3],
                    help="Phase to start from (skips earlier phases entirely)")
    ap.add_argument("--start_iter", type=int, default=1,
                    help="B-iteration to start from within start_phase "
                         "(1 = run A-subphase first; 2+ = skip A-subphase)")
    args = ap.parse_args()

    if args.pilot:
        print("*** PILOT MODE: 1 B-iter/phase, 10K words each ***", flush=True)
        ITERATIONS_PER_PHASE = 1
        B_BUDGETS_PER_PHASE  = {"infant": 10_000, "toddler": 10_000, "child": 10_000}

    os.makedirs(ROOT_OUT, exist_ok=True)
    os.makedirs("phase_data", exist_ok=True)

    # ── student tokenizer ──────────────────────────────────────────────────────
    print("Loading student tokenizer ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)

    # ── seed prefixes for student sampling ────────────────────────────────────
    print("Loading seed sentences ...", flush=True)
    SEED_PREFIXES = []
    with open("data/babylm10m_raw.txt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if 5 <= len(line.split()) <= 30:
                SEED_PREFIXES.append(line)
    print(f"  {len(SEED_PREFIXES):,} seeds loaded", flush=True)

    # ── helpers ────────────────────────────────────────────────────────────────
    def build_fresh_student():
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

    def prepare_dataset(data_file):
        raw = load_dataset("text", data_files={"train": data_file})
        def tok_fn(b):
            return tokenizer(b["text"], add_special_tokens=False,
                             return_attention_mask=False,
                             return_token_type_ids=False)
        tokenized = raw.map(tok_fn, batched=True, remove_columns=["text"], num_proc=2)
        def group(ex):
            concat = sum(ex["input_ids"], [])
            L = (len(concat) // BLOCK_SIZE) * BLOCK_SIZE
            chunks = [concat[i:i+BLOCK_SIZE] for i in range(0, L, BLOCK_SIZE)]
            return {"input_ids": chunks, "labels": [c.copy() for c in chunks]}
        return tokenized.map(group, batched=True, num_proc=2)["train"]

    def train_student(model, dataset, out_dir, epochs, warmup, lr):
        targs = TrainingArguments(
            output_dir                  = out_dir,
            num_train_epochs            = epochs,
            per_device_train_batch_size = 32,
            learning_rate               = lr,
            warmup_steps                = warmup,
            weight_decay                = 0.1,
            lr_scheduler_type           = "cosine",
            logging_steps               = 50,
            save_strategy               = "no",
            bf16                        = True,
            dataloader_num_workers      = 2,
            report_to                   = "none",
            seed                        = 42,
        )
        trainer = Trainer(
            model         = model,
            args          = targs,
            train_dataset = dataset,
            tokenizer     = tokenizer,
            data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False),
        )
        trainer.train()
        trainer.save_model(out_dir)
        tokenizer.save_pretrained(out_dir)
        return trainer.model

    def sample_student_outputs(student_model, n=200):
        student_model.eval()
        student_model = student_model.to(f"cuda:{STUDENT_GPU}")
        random.shuffle(SEED_PREFIXES)
        outputs = []
        for seed in SEED_PREFIXES[:n]:
            prefix = " ".join(seed.split()[:3])
            inputs = tokenizer(prefix, return_tensors="pt",
                               return_token_type_ids=False).to(f"cuda:{STUDENT_GPU}")
            with torch.no_grad():
                out = student_model.generate(
                    **inputs, max_new_tokens=15, do_sample=True,
                    temperature=0.9, top_p=0.95,
                    pad_token_id=tokenizer.eos_token_id,
                )
            outputs.append(tokenizer.decode(out[0], skip_special_tokens=True).strip())
        student_model.train()
        return outputs

    # ── budget log ────────────────────────────────────────────────────────────
    budget_log_path = f"{ROOT_OUT}/budget_log.json"
    if os.path.exists(budget_log_path):
        with open(budget_log_path) as f:
            budget_log = json.load(f)
    else:
        budget_log = {
            "phases": {p: {"A_words": 0, "B_words": 0, "iterations": []} for p in PHASES}
        }

    # ── B-iteration with parallel teachers ────────────────────────────────────
    def run_b_iteration(phase, iter_n, student):
        per_iter = B_BUDGETS_PER_PHASE[phase] // ITERATIONS_PER_PHASE
        half     = per_iter // 2

        print(f"\n  [{phase.upper()}] B iter {iter_n}/{ITERATIONS_PER_PHASE}  "
              f"target {per_iter:,} words  ({half:,}/teacher)", flush=True)

        # 1 — sample student outputs
        s_outs = sample_student_outputs(student, n=200)
        print(f"  Sampled {len(s_outs)} student outputs", flush=True)

        s_out_file = f"phase_data/{phase}_student_samples.txt"
        with open(s_out_file, "w", encoding="utf-8") as f:
            for o in s_outs:
                f.write(o + "\n")

        # 2 — free GPU0 for Llama teacher
        student.cpu()
        torch.cuda.empty_cache()

        # 3 — spawn parallel teacher processes
        llama_out   = f"phase_data/{phase}_B_iter{iter_n}_llama.txt"
        qwen_out    = f"phase_data/{phase}_B_iter{iter_n}_qwen.txt"
        llama_stats = f"phase_data/{phase}_B_iter{iter_n}_llama_stats.json"
        qwen_stats  = f"phase_data/{phase}_B_iter{iter_n}_qwen_stats.json"

        ctx = mp.get_context("spawn")
        p_llama = ctx.Process(target=_teacher_worker, args=(
            phase, s_out_file, llama_out, llama_stats,
            "meta-llama/Llama-3.2-1B-Instruct", 0, half,
        ))
        p_qwen = ctx.Process(target=_teacher_worker, args=(
            phase, s_out_file, qwen_out, qwen_stats,
            "Qwen/Qwen2.5-1.5B-Instruct", 1, half,
        ))
        p_llama.start()
        p_qwen.start()
        p_llama.join()
        p_qwen.join()

        if p_llama.exitcode != 0:
            print(f"  WARNING: Llama worker exited {p_llama.exitcode}", flush=True)
        if p_qwen.exitcode != 0:
            print(f"  WARNING: Qwen worker exited {p_qwen.exitcode}", flush=True)

        # 4 — reload student to GPU
        student.to(f"cuda:{STUDENT_GPU}")

        # 5 — merge with dedup
        seen, merged = set(), []
        for out_file in [llama_out, qwen_out]:
            if not os.path.exists(out_file):
                continue
            for line in open(out_file, encoding="utf-8"):
                line = line.strip()
                key  = line.lower()
                if line and key not in seen:
                    seen.add(key)
                    merged.append(line)

        total_words = sum(len(l.split()) for l in merged)
        print(f"  [merge] {total_words:,} words, {len(merged)} unique sentences", flush=True)

        b_file = f"phase_data/{phase}_B_iter{iter_n}.txt"
        with open(b_file, "w", encoding="utf-8") as f:
            for line in merged:
                f.write(line + "\n")

        budget_log["phases"][phase]["B_words"] += total_words
        budget_log["phases"][phase]["iterations"].append(
            {"iter": iter_n, "words": total_words, "file": b_file}
        )
        with open(budget_log_path, "w") as f:
            json.dump(budget_log, f, indent=2)

        if total_words < 500:
            print(f"  WARNING: only {total_words} words — skipping training", flush=True)
            return student

        b_ds    = prepare_dataset(b_file)
        student = train_student(student, b_ds, f"{ROOT_OUT}/{phase}_B_iter{iter_n}",
                                epochs=10, warmup=20, lr=1e-4)
        print(f"  [{phase.upper()}] B iter {iter_n} done.", flush=True)
        return student

    # ── build / resume student ─────────────────────────────────────────────────
    if args.resume_from:
        print(f"Loading student from {args.resume_from} ...", flush=True)
        student = LlamaForCausalLM.from_pretrained(args.resume_from)
    else:
        print("Building fresh BabyLlama-58M student ...", flush=True)
        student = build_fresh_student()

    n_params = sum(p.numel() for p in student.parameters()) / 1e6
    print(f"Student: {n_params:.2f}M params", flush=True)

    # ── main sequential training loop ─────────────────────────────────────────
    for phase_idx, phase in enumerate(PHASES, start=1):

        if phase_idx < args.start_phase:
            print(f"Skipping {phase} (start_phase={args.start_phase})", flush=True)
            continue

        print(f"\n{'='*60}", flush=True)
        print(f"PHASE {phase_idx}: {phase.upper()}", flush=True)
        print(f"{'='*60}", flush=True)

        # For the resume phase: start_iter may skip A-subphase
        start_iter = args.start_iter if phase_idx == args.start_phase else 1

        if start_iter == 1:
            a_file = f"phase_data/{phase}_A_10M.txt"
            if not os.path.exists(a_file):
                raise FileNotFoundError(
                    f"Missing {a_file} — run scripts/11b_prepare_adaptive_A_10M.py first"
                )
            a_words = sum(len(l.split()) for l in open(a_file, encoding="utf-8"))
            warmup  = 200 if phase == "infant" else 50

            print(f"\n  [{phase.upper()}] A-subphase: {a_words:,} words", flush=True)
            a_ds    = prepare_dataset(a_file)
            student = train_student(student, a_ds, f"{ROOT_OUT}/{phase}_A",
                                    epochs=10, warmup=warmup, lr=3e-4)
            budget_log["phases"][phase]["A_words"] = a_words
            with open(budget_log_path, "w") as f:
                json.dump(budget_log, f, indent=2)
            print(f"  [{phase.upper()}] A-subphase done.", flush=True)

        for iter_n in range(start_iter, ITERATIONS_PER_PHASE + 1):
            student = run_b_iteration(phase, iter_n, student)

    # ── save final model ───────────────────────────────────────────────────────
    final_dir = f"{ROOT_OUT}/final"
    os.makedirs(final_dir, exist_ok=True)
    student.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    total_a = sum(v["A_words"] for v in budget_log["phases"].values())
    total_b = sum(v["B_words"] for v in budget_log["phases"].values())
    budget_log["totals"] = {"A": total_a, "B": total_b, "all": total_a + total_b}
    with open(budget_log_path, "w") as f:
        json.dump(budget_log, f, indent=2)

    print(f"\n{'='*60}", flush=True)
    print(f"ADAPTIVE TRAINING COMPLETE", flush=True)
    print(f"Final model: {final_dir}", flush=True)
    print(f"Total A: {total_a:,}  B: {total_b:,}  Grand total: {total_a + total_b:,}", flush=True)
    print(f"{'='*60}", flush=True)
