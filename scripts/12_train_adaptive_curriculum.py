"""
12_train_adaptive_curriculum.py  (v6 — no word-length bounds: levels are defined by
grammatical complexity only, matching the v3 pool generation. Outputs tagged v4.)

Training structure (sequential per phase):
  Phase 1 (infant):  infant_A  → infant_B1  → infant_B2  → ... → infant_B10
  Phase 2 (toddler): toddler_A → toddler_B1 → toddler_B2 → ... → toddler_B10
  Phase 3 (child):   child_A   → child_B1   → child_B2   → ... → child_B10

Adaptive feedback loop per B-iteration:
  student generates outputs → teachers read them as assessment evidence →
  teachers generate new practice data targeting the student's weaknesses →
  student trains on it → repeat.

Teachers run in parallel: Llama-3.2-1B-Instruct on GPU0, Qwen2.5-1.5B-Instruct on GPU1.


Data: phase_data/{phase}_A_10M_v3.txt  (created by 11b_prepare_adaptive_A_10M.py)
A+B word budget totals exactly 10M (strict-small compliant).

Usage:
  # Pilot smoke test (1 B-iter per phase, 10K words each):
  python scripts/12_train_adaptive_curriculum.py --pilot

  # Full adaptive run:
  nohup python -u scripts/12_train_adaptive_curriculum.py \\
    > logs/adaptive_v4.log 2>&1 &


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

# Per-phase generation length: must fit the full requested sentence list,
# otherwise the last sentences get truncated and rejected by the filter
# (pilot: Llama needed 229 calls for child at 400 tokens vs Qwen's 67).
MAX_NEW_TOKENS = {
    "infant":  400,
    "toddler": 550,
    "child":   800,
}

LEAD_BULLET  = re.compile(r"^\s*(?:[\*\-•–—]+|\d+[\.\)])\s*")
MARKDOWN_BOLD = re.compile(r"\*{1,2}|_{1,2}")

BAD_STARTS = [
    "here are", "below are", "examples", "learner",
    "correction", "output", "note", "sentence", "rewrite",
    "now", "step", "first,", "next,", "these", "based on",
    "let me", "i will", "i'll", "sure", "okay", "great",
]

# Teacher meta-vocabulary that never belongs in child-directed training text.
# Catches assessment narration leaking anywhere in a line, not just at the start
# (pilot leak: "Now, generating new sentences focusing on these areas:.").
META_WORDS = re.compile(
    r"\b(sentences?|generat(?:e|ed|ing)|grammar|grammatical|learner|"
    r"assess(?:ment|ing)?|patterns?|outputs?|examples?|focusing)\b",
    re.IGNORECASE,
)

# Same structure and wording as the script-03 prompt templates used for the v3
# pools — only the conditioning differs: instead of a corpus "source passage",
# the teacher reads the student's own outputs as assessment evidence.
CORRECTIVE_INSTRUCTIONS = {
    "infant": (
        "Generate language for very young children (under about 4 years old), in the style of simple child-directed speech.\n"
        "\n"
        "Below are recent outputs from a young language learner (a small language model in training). "
        "First assess them: identify which simple grammar patterns the learner already controls and which it gets wrong, avoids, or never uses. "
        "Then generate several grammatically simple sentences that give the learner practice on its weakest patterns, going slightly beyond what it currently produces.\n"
        "\n"
        "Style of this level:\n"
        "- Single-clause sentences, usually subject-verb-object.\n"
        "- Present tense and basic everyday verbs (eat, run, see, play, sleep, want, have, look, go, like).\n"
        "- Concrete, familiar nouns. No abstract ideas, no subordinate or relative clauses, no passive voice.\n"
        "- Sentences may be short or slightly longer (simple \"and\" coordination is fine). What defines this level is grammatical simplicity, NOT the number of words.\n"
        "\n"
        "Examples of the target style (note the varied lengths):\n"
        "- I see you.\n"
        "- The cat sees the bird.\n"
        "- Mama gives me milk.\n"
        "- The dog runs fast.\n"
        "- I want my ball and my cup.\n"
        "\n"
        "Use the learner outputs below only as evidence of the learner's current level. Do not copy or imitate the learner's mistakes.\n"
        "Output only the new sentences, one per line, no numbering and no bullets.\n"
    ),
    "toddler": (
        "Generate language for children aged about 4 to 7 years old.\n"
        "\n"
        "Below are recent outputs from a child language learner (a small language model in training). "
        "First assess them: identify which grammatical structures the learner already controls and which it gets wrong, avoids, or never attempts. "
        "Then generate several sentences at this developmental level that give the learner practice on its weakest structures, going slightly beyond what it currently produces.\n"
        "\n"
        "Style of this level:\n"
        "- Mostly one or two clauses, joined with simple connectives (and, but, because, when, so).\n"
        "- Descriptive adjectives, prepositional phrases, and a moderate everyday vocabulary.\n"
        "- Concrete situations a young child understands. Avoid technical or abstract vocabulary.\n"
        "- Sentences may be short or longer. A short sentence can still show this level (e.g. a simple \"because\" clause), and a longer one can stay simple. Grammatical style, not length, defines the level.\n"
        "\n"
        "Examples of the target style (note the varied lengths):\n"
        "- She cried because she fell.\n"
        "- The big yellow bus stopped at the corner.\n"
        "- My little brother is sad because his balloon flew into the tree.\n"
        "- When it rained, the children ran inside to stay dry.\n"
        "- He wanted to play outside, but he had to finish his lunch first.\n"
        "\n"
        "Use the learner outputs below only as evidence of the learner's current level. Do not copy or imitate the learner's mistakes.\n"
        "Output only the new sentences, one per line, no numbering and no bullets.\n"
    ),
    "child": (
        "Generate richer language for children aged about 8 to 12 years old.\n"
        "\n"
        "Below are recent outputs from a child language learner (a small language model in training). "
        "First assess them: identify which complex structures the learner already controls and which it gets wrong, avoids, or never attempts. "
        "Then generate several sentences at this developmental level that give the learner practice on its weakest structures, going slightly beyond what it currently produces.\n"
        "\n"
        "Style of this level:\n"
        "- Subordinate clauses, relative clauses, and varied tenses.\n"
        "- Discourse connectives (however, therefore, although, despite, while, whereas).\n"
        "- Abstract ideas and reasoning are allowed.\n"
        "- Sentences may be short or long. A short sentence can still be syntactically complex (e.g. \"He left before she could answer\"), and complexity, not length, is what defines this level.\n"
        "\n"
        "Examples of the target style (note the varied lengths):\n"
        "- He left before she could answer.\n"
        "- Despite the long flight, the team arrived in good spirits.\n"
        "- The library, which had been closed for renovations, reopened with new study spaces.\n"
        "- Although the experiment had failed twice, the students believed small changes would finally produce clearer results.\n"
        "- She wondered whether the rumor about the old house was actually true.\n"
        "\n"
        "Use the learner outputs below only as evidence of the learner's current level. Do not copy or imitate the learner's mistakes.\n"
        "Output only the new sentences, one per line, no numbering and no bullets.\n"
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

    if ":" in line or ";" in line or META_WORDS.search(line):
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
        model_path, dtype=torch.bfloat16
    ).to(device).eval()

    instruction = CORRECTIVE_INSTRUCTIONS[phase]
    lines, written, calls = [], 0, 0
    seen = set()

    while written < target_words and calls < 20_000:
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
                **inputs, max_new_tokens=MAX_NEW_TOKENS[phase],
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
            if written >= target_words:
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
    ROOT_OUT             = "models/adaptive_babyllama_58m_10M_v4"
    PHASES               = ["infant", "toddler", "child"]
    ITERATIONS_PER_PHASE = 10
    STUDENT_GPU          = 0

    # B budget = v3 phase total minus the A half (see 11b) — A+B = 10M exactly.
    B_BUDGETS_PER_PHASE = {
        "infant":  1_180_181,
        "toddler": 1_909_910,
        "child":   1_909_910,
    }

    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true",
                    help="1 B-iter per phase, 10K words each — quick smoke test")
    ap.add_argument("--random_seed_control", action="store_true",
                    help="Ablation: condition teachers on random corpus seed lines "
                         "instead of student outputs (isolates the feedback loop's "
                         "contribution). Outputs go to a separate *_control dir.")
    ap.add_argument("--resume_from", default=None,
                    help="Checkpoint path to load student from")
    ap.add_argument("--start_phase", type=int, default=1, choices=[1, 2, 3],
                    help="Phase to start from (skips earlier phases entirely)")
    ap.add_argument("--start_iter", type=int, default=1,
                    help="B-iteration to start from within start_phase "
                         "(1 = run A-subphase first; 2+ = skip A-subphase)")
    args = ap.parse_args()

    # Keep adaptive and control runs fully separate (models + phase_data files).
    # v4 = no word-length bounds (v3 artifacts are preserved untouched).
    RUN_TAG = "v4_control" if args.random_seed_control else "v4"
    if args.random_seed_control:
        ROOT_OUT += "_control"
        print("*** RANDOM-SEED CONTROL: teachers see random corpus lines, "
              "not student outputs ***", flush=True)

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

    def train_student(model, dataset, out_dir, epochs, lr, effective_batch):
        # per_device fixed at 32 (proven to fit at vocab 16k / seq 512); reach the
        # requested effective batch via gradient accumulation. The student always
        # trains on a single GPU here (CUDA_VISIBLE_DEVICES="0"), so n_gpu == 1.
        # All training (A-phases and B-iterations) uses effective batch 256,
        # identical to baseline and fixed — total update counts line up across
        # all three models (~1k each). B-iters get few updates each (small data)
        # but there are 30 of them.
        per_device = min(32, effective_batch)
        grad_accum = max(1, effective_batch // per_device)
        print(f"    [train] effective batch {per_device * grad_accum} "
              f"(per_device={per_device} x grad_accum={grad_accum})", flush=True)
        targs = TrainingArguments(
            output_dir                  = out_dir,
            num_train_epochs            = epochs,
            per_device_train_batch_size = per_device,
            gradient_accumulation_steps = grad_accum,
            learning_rate               = lr,
            warmup_ratio                = 0.05,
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
            processing_class = tokenizer,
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

        # 1 — sample student outputs (adaptive) or random corpus seeds (control)
        if args.random_seed_control:
            s_outs = random.sample(SEED_PREFIXES, 200)
            print(f"  [control] Sampled {len(s_outs)} random corpus seed lines", flush=True)
        else:
            s_outs = sample_student_outputs(student, n=200)
            print(f"  Sampled {len(s_outs)} student outputs", flush=True)

        s_out_file = f"phase_data/{phase}_student_samples_{RUN_TAG}.txt"
        with open(s_out_file, "w", encoding="utf-8") as f:
            for o in s_outs:
                f.write(o + "\n")

        # 2 — free GPU0 for Llama teacher
        student.cpu()
        torch.cuda.empty_cache()

        # 3 — spawn parallel teacher processes
        llama_out   = f"phase_data/{phase}_B_iter{iter_n}_{RUN_TAG}_llama.txt"
        qwen_out    = f"phase_data/{phase}_B_iter{iter_n}_{RUN_TAG}_qwen.txt"
        llama_stats = f"phase_data/{phase}_B_iter{iter_n}_{RUN_TAG}_llama_stats.json"
        qwen_stats  = f"phase_data/{phase}_B_iter{iter_n}_{RUN_TAG}_qwen_stats.json"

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

        b_file = f"phase_data/{phase}_B_iter{iter_n}_{RUN_TAG}.txt"
        with open(b_file, "w", encoding="utf-8") as f:
            for line in merged:
                f.write(line + "\n")

        budget_log["phases"][phase]["B_words"] += total_words
        budget_log["phases"][phase]["iterations"].append(
            {"iter": iter_n, "words": total_words, "file": b_file}
        )
        with open(budget_log_path, "w") as f:
            json.dump(budget_log, f, indent=2)

        # ── paper sample capture: first and last iteration of each phase ──────
        # Records the assessment evidence (student outputs) alongside the
        # examples the teachers produced in response — the core of the feedback
        # loop, for qualitative figures in the paper.
        if iter_n in (1, ITERATIONS_PER_PHASE):
            tag = "FIRST" if iter_n == 1 else "LAST"
            paper_file = f"{ROOT_OUT}/paper_samples.txt"
            block = []
            block.append("=" * 72)
            block.append(f"PHASE {phase.upper()}  —  B ITERATION {iter_n} ({tag})")
            block.append("=" * 72)
            block.append("\n--- STUDENT OUTPUTS (what the student produced = assessment evidence) ---")
            for o in s_outs[:10]:
                block.append("  S> " + o)
            block.append("\n--- TEACHER EXAMPLES (new practice generated from those outputs) ---")
            for m_line in merged[:10]:
                block.append("  T> " + m_line)
            block.append("")
            text = "\n".join(block)
            print(text, flush=True)
            with open(paper_file, "a", encoding="utf-8") as pf:
                pf.write(text + "\n")
            print(f"  [paper] {tag} sample for {phase} appended to {paper_file}", flush=True)

        if total_words < 500:
            print(f"  WARNING: only {total_words} words — skipping training", flush=True)
            return student

        b_ds    = prepare_dataset(b_file)
        student = train_student(student, b_ds, f"{ROOT_OUT}/{phase}_B_iter{iter_n}",
                                epochs=10, lr=1e-4, effective_batch=256)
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
            a_file = f"phase_data/{phase}_A_10M_v3.txt"
            if not os.path.exists(a_file):
                raise FileNotFoundError(
                    f"Missing {a_file} — run scripts/11b_prepare_adaptive_A_10M.py first"
                )
            a_words = sum(len(l.split()) for l in open(a_file, encoding="utf-8"))

            print(f"\n  [{phase.upper()}] A-subphase: {a_words:,} words", flush=True)
            a_ds    = prepare_dataset(a_file)
            student = train_student(student, a_ds, f"{ROOT_OUT}/{phase}_A",
                                    epochs=10, lr=3e-4, effective_batch=256)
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
