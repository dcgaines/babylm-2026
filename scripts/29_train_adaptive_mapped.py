"""
29_train_adaptive_mapped.py — adaptive curriculum, equal A/B learning rates + full mapping.

Copy of latest_v2_12_train_adaptive.py with two changes: B-phase LR is 3e-4
(was 1e-4), and every student sentence keeps an id so each teacher correction
is recorded against its source. Dedup behaviour is unchanged; dropped
duplicates are now logged instead of discarded silently.

Run (both GPUs visible — do NOT set CUDA_VISIBLE_DEVICES):
  nohup python -u scripts/29_train_adaptive_mapped.py --a_variant synth --epochs 5 \
      > logs/adaptive_mapped_lr3e-4_A5B5.log 2>&1 &
"""

import os
import json
import random
import re
import argparse
from pathlib import Path

import torch
import torch.multiprocessing as mp
from transformers import (AutoTokenizer, AutoModelForCausalLM, TrainerCallback,
                          PreTrainedTokenizerFast)

MAX_LEN = 128

# Leaderboard checkpoints at these words-SEEN milestones (log-spaced 1M..100M).
MILESTONES = [m * 1_000_000 for m in
              [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]]


def milestone_name(words):
    return f"chck_{words // 1_000_000}M"


class WordMilestoneCallback(TrainerCallback):
    """Snapshot the student when cumulative WORDS-SEEN crosses each milestone.

    One instance is shared across every A-subphase and B-iteration training,
    so the count is global. Call set_phase(words_per_example) before each train.
    """

    def __init__(self, milestones, root_out, tokenizer, eff_batch):
        self.milestones = sorted(milestones)
        self.root_out   = root_out
        self.tokenizer  = tokenizer
        self.eff_batch  = eff_batch
        self.cum_words  = 0.0
        self.wpe        = 0.0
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


# Per-phase generation length for the correction teacher (4-5 short sentences fit easily).
CORRECTION_MAX_NEW_TOKENS = {
    "infant":  128,
    "toddler": 160,
    "child":   256,
}

SENT_SPLIT = re.compile(r"(?<=[.!?])(?<!Mr\.)(?<!Mrs\.)(?<!Ms\.)(?<!Dr\.)(?=\s|[A-Z])")   # one sentence per line (skip title abbrevs)

def split_sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(text.strip()) if s.strip()]

LEAD_BULLET   = re.compile(r"^\s*(?:[\*\-•–—]+|\d+[\.\)])\s*")
MARKDOWN_BOLD = re.compile(r"\*{1,2}|_{1,2}")

BAD_STARTS = [
    "here are", "below are", "examples", "learner",
    "correction", "output", "note", "sentence", "rewrite",
    "now", "step", "first,", "next,", "these", "based on",
    "let me", "i will", "i'll", "sure", "okay", "great",
    # v2: assessment-narration openers that leaked into training data
    "using", "getting", "use ", "uses ", "the learner", "incorrect", "correct ",
]

# Teacher meta-vocabulary that never belongs in child-directed training text.
# v2: added the grammar-assessment terms that were leaking ("present tense",
# "subordinate clauses", "connectives", "instead of", etc.).
META_WORDS = re.compile(
    r"\b(sentences?|generat(?:e|ed|ing)|grammar|grammatical|learner|"
    r"assess(?:ment|ing)?|patterns?|outputs?|examples?|focusing|"
    r"tenses?|clauses?|connectives?|subordinate|subject-verb|"
    r"pronouns?|instead of|should (?:be|use))\b",
    re.IGNORECASE,
)

# AI-assistant refusal / meta-text (same filter as scripts/19). Drops any teacher
# output line that leaks assistant chatter instead of a clean sentence.
REFUSAL = re.compile(
    r"\bas an ai\b|\ba language model\b|"
    r"\bi can'?t (generate|create|produce|assist|fulfill|comply)\b|"
    r"\bi cannot (generate|create|produce|assist|help|fulfill|provide)\b|"
    r"\bi (can'?t|cannot|am not able to) fulfill\b|"
    r"\bi'?m sorry,? but i (can'?t|cannot|am unable)\b|"
    r"\bsource passage\b|\bprovided (source )?(passage|text)\b|"
    r"\bthe (given|provided) (source )?(text|passage)\b|"
    r"\bsuitable for (very )?young children\b|\bsuitable for children aged\b|\bsuitable for toddlers\b|"
    r"\bage.?appropriate\b|\bdevelopmental (level|stage)\b|"
    r"\bhere are (some|the|a few|these|several) (simple |well.?formed |new )?(example|sentence)|"
    r"\bhere'?s (a |an |some |the )?(example sentence|sentence example|list of)|"
    r"\bthis sentence uses\b|\buses present tense\b|"
    r"\bis there anything else i can (help|do)\b|\bi will not generate\b|"
    r"\bthe requested content\b|\bthe rules provided\b|\bthe specified (style|guidelines)\b|"
    r"\bplease provide (the|more|a|us) (source|passage|context|detail|full|required)|"
    r"\bi'?ll (try to )?(generate|create) (new |simple )?sentences\b|"
    r"\bi'?d be happy to (help|assist) (you )?(with |generate|create)|"
    r"\bappropriate (sentences|examples)\b",
    re.IGNORECASE,
)

CORRECTION_INSTRUCTIONS = {
    "infant": (
        "A small language model in training produced the sentence below while learning to talk. "
        "It may contain grammar mistakes.\n"
        "Generate 4 to 5 correct sentences that express the same idea properly, in the style of speech "
        "to a child under about 4 years old: one clause, present tense, concrete everyday words, "
        "no subordinate or relative clauses.\n"
        "If the sentence is already correct, generate 4 to 5 simple sentences on the same idea at this level.\n"
        "If it cannot be understood, generate 4 to 5 simple well-formed sentences at this level on a similar everyday topic.\n"
        "Write each sentence on its own line.\n"
    ),
    "toddler": (
        "A small language model in training produced the sentence below while learning to talk. "
        "It may contain grammar mistakes.\n"
        "Generate 4 to 5 correct sentences that express the same idea properly, at the level of a child "
        "aged about 4 to 7: one or two clauses joined by simple connectives (and, but, because, when, so), "
        "everyday vocabulary, concrete situations.\n"
        "If the sentence is already correct, generate 4 to 5 sentences on the same idea at this level.\n"
        "If it cannot be understood, generate 4 to 5 well-formed sentences at this level on a similar everyday topic.\n"
        "Write each sentence on its own line.\n"
    ),
    "child": (
        "A small language model in training produced the sentence below while learning to write. "
        "It may contain grammar mistakes.\n"
        "Generate 4 to 5 correct sentences that express the same idea properly, at the level of a child "
        "aged about 8 to 12: they may use subordinate or relative clauses, varied tenses, and discourse "
        "connectives (however, although, because, while), and may express abstract ideas.\n"
        "If the sentence is already correct, generate 4 to 5 sentences on the same idea at this level.\n"
        "If it cannot be understood, generate 4 to 5 well-formed sentences at this level on a similar topic.\n"
        "Write each sentence on its own line.\n"
    ),
}


# ── minimal filter (v2: drops "= = =" artifacts + meta-commentary leakage) ──────
META_PARENS = ("(e.g", "(should", "(instead", "(correct", "(no ", "(uses", "(using")

def clean_candidate_line(line, phase):
    line = line.strip()
    line = LEAD_BULLET.sub("", line)
    line = re.sub(r"^[=\s\*\-–—•]+", "", line)   # v2: strip leading "= = =" / separators
    line = MARKDOWN_BOLD.sub("", line)
    line = re.sub(r"([.!?])(?=[A-Z])", r"\1 ", line)
    line = line.strip().strip('"').strip("'").strip()

    if not line:
        return None
    if REFUSAL.search(line):        # drop teacher refusals / assistant meta-text
        return None
    if len(line.split()) < 2:        # v2: drop degenerate fragments (e.g. lone ".")
        return None

    low = line.lower()
    if any(low.startswith(x) for x in BAD_STARTS):
        return None

    # v2: any remaining "=" / correction arrow = transcript or meta artifact
    if "=" in line or "->" in line or "=>" in line or "→" in line:
        return None
    # v2: parenthetical grammar annotations ("(e.g. ...)", "(should be ...)")
    if any(p in low for p in META_PARENS):
        return None

    if ":" in line or ";" in line or META_WORDS.search(line):
        return None

    if not line.endswith((".", "!", "?")):
        line += "."

    return line


# ── teacher worker (module-level so spawn can pickle it) ──────────────────────
def _teacher_worker(phase, s_out_file, out_file, stats_file,
                    model_path, gpu_id, target_words, seen_file=None,
                    pairs_file=None, teacher_name=None):
    """Spawned subprocess: teacher on gpu_id. s_out_file is JSONL with ids; every
    correction (kept or dropped) is written to pairs_file with its source id."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = "cuda:0"

    with open(s_out_file, encoding="utf-8") as f:
        records = [json.loads(l) for l in f if l.strip()]

    t_tok = AutoTokenizer.from_pretrained(model_path)
    if t_tok.pad_token is None:
        t_tok.pad_token = t_tok.eos_token
    t_tok.padding_side = "left"

    t_model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16
    ).to(device).eval()

    instruction = CORRECTION_INSTRUCTIONS[phase]
    random.shuffle(records)          # ids travel with the text — mapping survives
    lines, written, calls = [], 0, 0
    pair_records, n_dropped = [], 0
    seen = set()
    if seen_file and os.path.exists(seen_file):          # skip sentences from earlier iterations
        with open(seen_file, encoding="utf-8") as sf:
            seen = {l.strip() for l in sf}

    while written < target_words and calls < 50_000:
        rec  = records[calls % len(records)]            # one student sentence at a time
        sent = rec["student"]
        user_msg = instruction + "\nLearner sentence:\n" + sent

        chat = t_tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = t_tok(chat, return_tensors="pt", return_token_type_ids=False,
                       truncation=True, max_length=1024).to(device)

        with torch.no_grad():
            out = t_model.generate(
                **inputs, max_new_tokens=CORRECTION_MAX_NEW_TOKENS[phase],
                do_sample=True, temperature=0.75, top_p=0.9,
                pad_token_id=t_tok.eos_token_id,
            )

        gen = t_tok.decode(out[0, inputs["input_ids"].shape[1]:],
                           skip_special_tokens=True)

        call_corrections = []                            # this call's output, kept AND dropped
        for raw_line in gen.splitlines():
            if written >= target_words:
                break
            for piece in split_sentences(raw_line):     # one sentence per line
                line = clean_candidate_line(piece, phase)
                if line is None:
                    continue
                key = line.lower()
                if key in seen:
                    call_corrections.append({"correction": line, "kept": False,
                                             "reason": "duplicate"})
                    n_dropped += 1
                    continue
                seen.add(key)
                lines.append(line)
                call_corrections.append({"correction": line, "kept": True})
                written += len(line.split())
                if written >= target_words:
                    break

        pair_records.append({"student_id": rec["id"], "student": sent,
                             "teacher": teacher_name or os.path.basename(model_path),
                             "corrections": call_corrections})

        calls += 1
        if calls % 50 == 0:
            print(f"    [teacher gpu{gpu_id}] calls={calls} "
                  f"words={written:,}/{target_words:,}", flush=True)

    with open(out_file, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    if pairs_file:
        with open(pairs_file, "w", encoding="utf-8") as f:
            for r in pair_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(stats_file, "w") as f:
        json.dump({"gpu": gpu_id, "words": written, "calls": calls,
                   "corrections_kept": len(lines), "corrections_dropped_dup": n_dropped}, f)

    print(f"  [teacher gpu{gpu_id}] DONE: {written:,} words / {calls} calls "
          f"({len(lines)} kept, {n_dropped} dropped as duplicate)", flush=True)


# ── everything below only runs in the parent process ──────────────────────────
if __name__ == "__main__":
    # Restrict Trainer (student) to GPU0 only — prevents DataParallel NCCL errors.
    # Teacher workers override this themselves before CUDA init.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    from datasets import load_dataset
    from tokenizers.processors import TemplateProcessing
    from transformers import (
        LlamaConfig, LlamaForCausalLM,
        DataCollatorForLanguageModeling, Trainer, TrainingArguments,
    )

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    os.chdir(PROJECT_ROOT)

    TOKENIZER_DIR        = "tokenizers/preprocess_clean_16k_hf"
    PHASES               = ["infant", "toddler", "child"]
    ITERATIONS_PER_PHASE = 10
    STUDENT_GPU          = 0

    # B budget mirrors blended-A words (computed after file_word_count); pilot/mid override below.
    B_BUDGETS_PER_PHASE = {}

    ap = argparse.ArgumentParser()
    ap.add_argument("--a_variant", choices=["blend", "synth", "synth75"], default="blend",
                    help="A-phase source: blend (50% real + 50% synth), synth (100% synthetic, "
                         "50/50 A:B), or synth75 (100% synthetic, 75/25 A:B). A trailing number "
                         "is A's %% of the A+B budget; B is sized to fill the rest.")
    ap.add_argument("--pilot", action="store_true",
                    help="1 B-iter per phase, 10K words each — quick smoke test")
    ap.add_argument("--mid", action="store_true",
                    help="medium pilot: full A, 3 B-iters/phase, 30K B-words/phase (~2-3h)")
    ap.add_argument("--random_seed_control", action="store_true",
                    help="Ablation: condition teachers on random corpus seed lines "
                         "instead of student outputs.")
    ap.add_argument("--resume_from", default=None,
                    help="Checkpoint path to load student from")
    ap.add_argument("--start_phase", type=int, default=1, choices=[1, 2, 3],
                    help="Phase to start from (skips earlier phases entirely)")
    ap.add_argument("--start_iter", type=int, default=1,
                    help="B-iteration to start from within start_phase "
                         "(1 = run A-subphase first; 2+ = skip A-subphase)")
    ap.add_argument("--a_lr", type=str, default="3e-4",
                    help="A-subphase peak LR. Original 3e-4.")
    ap.add_argument("--b_lr", type=str, default="3e-4",
                    help="B-iteration (generated data) peak LR. Original 1e-4.")
    ap.add_argument("--epochs", type=int, default=10,
                    help="Default epochs for both A and B (overridden by --a_epochs/--b_epochs).")
    ap.add_argument("--a_epochs", type=int, default=None,
                    help="Epochs per A-subphase. Defaults to --epochs. Original 10.")
    ap.add_argument("--b_epochs", type=int, default=None,
                    help="Epochs per B-iteration. Defaults to --epochs. Original 10.")
    args = ap.parse_args()
    A_LR = float(args.a_lr)
    B_LR = float(args.b_lr)
    A_EPOCHS = args.a_epochs if args.a_epochs is not None else args.epochs
    B_EPOCHS = args.b_epochs if args.b_epochs is not None else args.epochs

    A_FILES  = {p: f"phase_data/{args.a_variant}_{p}_A.txt" for p in PHASES}
    ROOT_OUT = f"models/preprocess_adaptive_{args.a_variant}"

    RUN_TAG = "preprocess_control" if args.random_seed_control else f"preprocess_{args.a_variant}"
    if args.random_seed_control:
        ROOT_OUT += "_control"
        print("*** RANDOM-SEED CONTROL: teachers see random corpus lines, "
              "not student outputs ***", flush=True)

    # Pilot subsamples the A-subphase too (PILOT_A_LINES) so the whole smoke test
    # finishes in ~30 min; the REAL run (no --pilot) keeps full A and 10 epochs.
    PILOT_A_LINES = 3000
    if args.pilot:
        RUN_TAG += "pilot"
        ROOT_OUT += "_pilot"
        print("*** PILOT MODE: 2 B-iters/phase, 20K words each, A subsampled ***", flush=True)
        ITERATIONS_PER_PHASE = 2
        B_BUDGETS_PER_PHASE  = {"infant": 20_000, "toddler": 20_000, "child": 20_000}

    if args.mid:
        RUN_TAG += "mid"
        ROOT_OUT += "_mid"
        print("*** MID PILOT: full A, 6 B-iters/phase, 60K B-words/phase ***", flush=True)
        ITERATIONS_PER_PHASE = 6
        B_BUDGETS_PER_PHASE  = {"infant": 60_000, "toddler": 60_000, "child": 60_000}

    if (args.a_lr, args.b_lr) != ("3e-4", "1e-4"):
        _lr_tag   = f"_lrA{args.a_lr}B{args.b_lr}"
        RUN_TAG  += _lr_tag
        ROOT_OUT += _lr_tag
        print(f"*** LR OVERRIDE: A-subphase lr={A_LR}, B-iteration lr={B_LR} ***", flush=True)

    if (A_EPOCHS, B_EPOCHS) != (10, 10):
        _ep_tag   = f"_A{A_EPOCHS}B{B_EPOCHS}"
        RUN_TAG  += _ep_tag
        ROOT_OUT += _ep_tag
        print(f"*** EPOCHS OVERRIDE: A-subphases={A_EPOCHS}, B-iterations={B_EPOCHS} ***", flush=True)

    os.makedirs(ROOT_OUT, exist_ok=True)
    os.makedirs("phase_data", exist_ok=True)

    # ── student tokenizer + <s> $A </s> post-processor ─────────────────────────
    print("Loading student tokenizer + <s> $A </s> post-processor ...", flush=True)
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
    assert _chk[0] == tokenizer.bos_token_id and _chk[-1] == tokenizer.eos_token_id
    BOS_ID = tokenizer.bos_token_id

    # ── seed prefixes for student sampling ────────────────────────────────────
    print("Loading seed sentences ...", flush=True)
    SEED_PREFIXES = []
    with open("data/preprocess_babylm10m_clean.txt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if 5 <= len(line.split()) <= 30:
                SEED_PREFIXES.append(line)
    print(f"  {len(SEED_PREFIXES):,} seeds loaded", flush=True)

    # ── global word-milestone checkpoint callback ─────────────────────────────
    cb = WordMilestoneCallback(MILESTONES, ROOT_OUT, tokenizer, eff_batch=256)

    # ── helpers ────────────────────────────────────────────────────────────────
    def build_fresh_student():
        config = LlamaConfig(
            vocab_size=tokenizer.vocab_size, hidden_size=512, intermediate_size=1024,
            num_hidden_layers=16, num_attention_heads=8, num_key_value_heads=8,
            max_position_embeddings=512, rms_norm_eps=1e-5, rope_theta=10000.0,
            bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id, tie_word_embeddings=False, use_cache=False,
        )
        return LlamaForCausalLM(config)

    def prepare_dataset(data_file):
        # ONE SENTENCE PER EXAMPLE: tokenize each line, <s>..</s> added by the
        # post-processor, long lines truncated to MAX_LEN. No concatenation.
        raw = load_dataset("text", data_files={"train": data_file})
        raw = raw.filter(lambda b: [len(t.strip()) > 0 for t in b["text"]], batched=True)
        def tok_fn(b):
            return tokenizer(b["text"], truncation=True, max_length=MAX_LEN)
        return raw.map(tok_fn, batched=True, remove_columns=["text"], num_proc=2)["train"]

    def file_word_count(data_file):
        n_words = n_lines = 0
        with open(data_file, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    n_words += len(ln.split())
                    n_lines += 1
        return n_words, n_lines

    if not B_BUDGETS_PER_PHASE:                       # full run: B fills the non-A share of the budget
        _m    = re.search(r"(\d+)$", args.a_variant)
        a_pct = int(_m.group(1)) if _m else 50        # A's % of A+B (50 -> B mirrors A; 75 -> B = A/3)
        b_fac = (100 - a_pct) / a_pct
        B_BUDGETS_PER_PHASE = {p: round(file_word_count(A_FILES[p])[0] * b_fac) for p in PHASES}
        print(f"  A={a_pct}% / B={100-a_pct}% -> B budgets: {B_BUDGETS_PER_PHASE}", flush=True)

    def train_student(model, dataset, out_dir, epochs, lr, effective_batch, wpe):
        # per_device fixed (proven to fit); reach effective_batch via grad accumulation.
        # Student trains on a single GPU (CUDA_VISIBLE_DEVICES="0"), so n_gpu == 1.
        per_device = min(32, effective_batch)
        grad_accum = max(1, effective_batch // per_device)
        cb.eff_batch = per_device * grad_accum
        cb.set_phase(wpe)
        print(f"    [train] effective batch {per_device * grad_accum} "
              f"(per_device={per_device} x grad_accum={grad_accum}), wpe={wpe:.2f}, "
              f"cum words ~{cb.cum_words/1e6:.2f}M", flush=True)
        targs = TrainingArguments(
            output_dir=out_dir, num_train_epochs=epochs,
            per_device_train_batch_size=per_device, gradient_accumulation_steps=grad_accum,
            learning_rate=lr, warmup_ratio=0.05, weight_decay=0.1,
            lr_scheduler_type="cosine", logging_steps=50, save_strategy="no",
            bf16=True, dataloader_num_workers=2, report_to="none", seed=42,
        )
        trainer = Trainer(
            model=model, args=targs, train_dataset=dataset,
            processing_class=tokenizer,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
            callbacks=[cb],
        )
        trainer.train()
        trainer.save_model(out_dir)
        tokenizer.save_pretrained(out_dir)
        return trainer.model

    def sample_student_outputs(student_model, n=3000, batch_size=256):
        # Prime from a bare <s> (BOS) + a few seed words; batched so a large n stays fast.
        student_model.eval()
        student_model = student_model.to(f"cuda:{STUDENT_GPU}")
        random.shuffle(SEED_PREFIXES)
        prompts = [[BOS_ID] + tokenizer.encode(" ".join(s.split()[:3]), add_special_tokens=False)
                   for s in SEED_PREFIXES[:n]]
        outputs = []
        for i in range(0, len(prompts), batch_size):
            chunk  = prompts[i:i + batch_size]
            maxlen = max(len(p) for p in chunk)
            ids, attn = [], []
            for p in chunk:                              # left-pad for batched generation
                pad = maxlen - len(p)
                ids.append([tokenizer.pad_token_id] * pad + p)
                attn.append([0] * pad + [1] * len(p))
            ids  = torch.tensor(ids,  device=f"cuda:{STUDENT_GPU}")
            attn = torch.tensor(attn, device=f"cuda:{STUDENT_GPU}")
            with torch.no_grad():
                out = student_model.generate(
                    input_ids=ids, attention_mask=attn, max_new_tokens=20,
                    do_sample=True, temperature=0.9, top_p=0.95,
                    pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
                )
            for row in out:
                outputs.append(tokenizer.decode(row, skip_special_tokens=True).strip())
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

    # On resume, seed the global word counter with words already trained on.
    if args.resume_from or args.start_phase > 1 or args.start_iter > 1:
        seen_words = sum(v["A_words"] + v["B_words"] for v in budget_log["phases"].values())
        cb.cum_words = seen_words * 10  # 10 epochs each
        while (cb.next_idx < len(cb.milestones)
               and cb.cum_words >= cb.milestones[cb.next_idx]):
            cb.next_idx += 1
        print(f"Resume: seeded cum words ~{cb.cum_words/1e6:.2f}M, "
              f"skipping {cb.next_idx} milestones", flush=True)

    ALL_SAMPLES_FILE = f"{ROOT_OUT}/all_iterations_samples.txt"

    B_SEEN_FILE = f"phase_data/B_seen_{RUN_TAG}.txt"          # cumulative dedup keys (unique-B guarantee)
    if not (args.resume_from or args.start_phase > 1 or args.start_iter > 1):
        if os.path.exists(B_SEEN_FILE):
            os.remove(B_SEEN_FILE)

    # ── B-iteration with parallel teachers ────────────────────────────────────
    def run_b_iteration(phase, iter_n, student):
        per_iter = B_BUDGETS_PER_PHASE[phase] // ITERATIONS_PER_PHASE
        half     = per_iter // 2

        print(f"\n  [{phase.upper()}] B iter {iter_n}/{ITERATIONS_PER_PHASE}  "
              f"target {per_iter:,} words  ({half:,}/teacher)", flush=True)

        # 1 — sample student outputs (adaptive) or random corpus seeds (control)
        if args.random_seed_control:
            s_outs = random.sample(SEED_PREFIXES, 3000)
            print(f"  [control] Sampled {len(s_outs)} random corpus seed lines", flush=True)
        else:
            s_outs = sample_student_outputs(student, n=3000)
            print(f"  Sampled {len(s_outs)} student outputs", flush=True)

        # per-iteration JSONL with ids (original overwrote one file each iteration)
        s_out_file = f"phase_data/{phase}_B_iter{iter_n}_{RUN_TAG}_students.jsonl"
        with open(s_out_file, "w", encoding="utf-8") as f:
            for k, o in enumerate(s_outs, 1):
                f.write(json.dumps({"id": f"{phase}_i{iter_n:02d}_{k:04d}",
                                    "phase": phase, "iteration": iter_n,
                                    "student": o}, ensure_ascii=False) + "\n")

        # 2 — free GPU0 for Llama teacher
        student.cpu()
        torch.cuda.empty_cache()

        # 3 — spawn parallel teacher processes
        llama_out   = f"phase_data/{phase}_B_iter{iter_n}_{RUN_TAG}_llama.txt"
        qwen_out    = f"phase_data/{phase}_B_iter{iter_n}_{RUN_TAG}_qwen.txt"
        llama_stats = f"phase_data/{phase}_B_iter{iter_n}_{RUN_TAG}_llama_stats.json"
        qwen_stats  = f"phase_data/{phase}_B_iter{iter_n}_{RUN_TAG}_qwen_stats.json"
        llama_pairs = f"phase_data/{phase}_B_iter{iter_n}_{RUN_TAG}_llama_pairs.jsonl"
        qwen_pairs  = f"phase_data/{phase}_B_iter{iter_n}_{RUN_TAG}_qwen_pairs.jsonl"

        ctx = mp.get_context("spawn")
        p_llama = ctx.Process(target=_teacher_worker, args=(
            phase, s_out_file, llama_out, llama_stats,
            "meta-llama/Llama-3.2-1B-Instruct", 0, half, B_SEEN_FILE,
            llama_pairs, "llama",
        ))
        p_qwen = ctx.Process(target=_teacher_worker, args=(
            phase, s_out_file, qwen_out, qwen_stats,
            "Qwen/Qwen2.5-1.5B-Instruct", 1, half, B_SEEN_FILE,   # GPU1 (both GPUs free 2026-07-13)
            qwen_pairs, "qwen",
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

        # 5 — merge with cumulative cross-iteration dedup (unique-B guarantee)
        seen, merged = set(), []
        if os.path.exists(B_SEEN_FILE):
            with open(B_SEEN_FILE, encoding="utf-8") as sf:
                seen = {l.strip() for l in sf}
        for out_file in [llama_out, qwen_out]:
            if not os.path.exists(out_file):
                continue
            for line in open(out_file, encoding="utf-8"):
                line = line.strip()
                key  = line.lower()
                if line and key not in seen:
                    seen.add(key)
                    merged.append(line)
        with open(B_SEEN_FILE, "a", encoding="utf-8") as sf:      # grow the cumulative set
            for line in merged:
                sf.write(line.lower() + "\n")

        total_words = sum(len(l.split()) for l in merged)
        print(f"  [merge] {total_words:,} new words, {len(merged)} unique sentences "
              f"(cum seen {len(seen):,})", flush=True)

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

        # ── per-iteration sample capture: TRUE pairs read back from pairs files ──
        sample_pairs = []
        for pf_path in (llama_pairs, qwen_pairs):
            if not os.path.exists(pf_path):
                continue
            with open(pf_path, encoding="utf-8") as pf:
                for ln in pf:
                    r = json.loads(ln)
                    kept = [c["correction"] for c in r["corrections"] if c["kept"]]
                    if kept:
                        sample_pairs.append((r["student_id"], r["teacher"],
                                             r["student"], kept))
                    if len(sample_pairs) >= 6:
                        break
            if len(sample_pairs) >= 6:
                break

        block = []
        block.append("=" * 72)
        block.append(f"PHASE {phase.upper()}  —  B ITERATION {iter_n}/{ITERATIONS_PER_PHASE}")
        block.append("=" * 72)
        block.append("\n--- TRUE STUDENT->TEACHER PAIRS (each T> was generated from the S> above it) ---")
        for sid, tname, s_sent, kept in sample_pairs:
            block.append(f"\n  [{sid} | {tname}]")
            block.append(f"  S> {s_sent}")
            for c in kept[:5]:
                block.append(f"     T> {c}")
        block.append("")
        text = "\n".join(block)
        print(text, flush=True)
        with open(ALL_SAMPLES_FILE, "a", encoding="utf-8") as af:
            af.write(text + "\n")
        # curated FIRST/LAST blocks also go to paper_samples.txt
        if iter_n in (1, ITERATIONS_PER_PHASE):
            tag = "FIRST" if iter_n == 1 else "LAST"
            with open(f"{ROOT_OUT}/paper_samples.txt", "a", encoding="utf-8") as pf:
                pf.write(f"[{tag}]\n" + text + "\n")
            print(f"  [paper] {tag} sample for {phase} appended", flush=True)

        if total_words < 500:
            print(f"  WARNING: only {total_words} words — skipping training", flush=True)
            return student

        b_ds    = prepare_dataset(b_file)
        student = train_student(student, b_ds, f"{ROOT_OUT}/{phase}_B_iter{iter_n}",
                                epochs=B_EPOCHS, lr=B_LR, effective_batch=256,
                                wpe=total_words / max(1, len(merged)))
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

        start_iter = args.start_iter if phase_idx == args.start_phase else 1

        if start_iter == 1:
            a_file = A_FILES[phase]
            if not os.path.exists(a_file):
                raise FileNotFoundError(
                    f"Missing {a_file} — run scripts/20_preprocess_build_adaptive_blend.py first"
                )
            a_words, a_lines = file_word_count(a_file)

            print(f"\n  [{phase.upper()}] A-subphase: {a_words:,} words", flush=True)
            a_ds    = prepare_dataset(a_file)
            if args.pilot:                       # pilot: subsample A so it trains in seconds
                a_ds = a_ds.select(range(min(PILOT_A_LINES, len(a_ds))))
                print(f"    [pilot] A subsampled to {len(a_ds)} examples", flush=True)
            student = train_student(student, a_ds, f"{ROOT_OUT}/{phase}_A",
                                    epochs=A_EPOCHS, lr=A_LR, effective_batch=256,
                                    wpe=a_words / max(1, a_lines))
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
    print("ADAPTIVE TRAINING COMPLETE", flush=True)
    print(f"Final model: {final_dir}", flush=True)
    print(f"Total A: {total_a:,}  B: {total_b:,}  Grand total: {total_a + total_b:,}", flush=True)
    print(f"Milestone checkpoints saved: {cb.next_idx}/{len(MILESTONES)} "
          f"(cum words ~{cb.cum_words/1e6:.2f}M)", flush=True)
    print(f"{'='*60}", flush=True)
