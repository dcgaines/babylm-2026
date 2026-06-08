# BabyLM 2026 — Strict-Small Track (v3 Pipeline)

This project trains 58M-parameter GPT-2/Llama-style language models on a 10M-word
"strict-small" corpus of child-directed speech, and compares three training regimes:

- **Baseline** — standard training on the original 10M-word corpus
- **Fixed curriculum (v3)** — phased training on synthetically generated data,
  ordered by developmental complexity: **infant → toddler → child**
- **Adaptive curriculum** — same phased structure, but each phase's generation teacher
  (Llama-3.2-1B-Instruct + Qwen2.5-1.5B-Instruct, dual-teacher generation) is fed the
  *current student model's own outputs* as "assessment evidence" and asked to generate
  new material that goes beyond what the student already produces — a feedback loop that
  adapts the data to the model's current level. An ablation (`--random_seed_control`)
  swaps student-conditioning for random corpus seeds, to isolate its contribution.

The three developmental phases (infant / toddler / child) are defined by **grammatical
complexity**, not raw word count.

## Repository layout

```
scripts/      pipeline scripts — run in the numeric order below
prompts/      teacher-LLM generation prompt templates, one per developmental phase
tokenizers/   trained 16k-vocab BPE tokenizer (baseline_16k / baseline_16k_hf)
phase_data/   generated + downsampled v3 training corpora (included — see below)
logs/         training / generation run logs
models/       trained checkpoints — NOT in this repo, see "Trained models" below
data/         raw corpus — NOT in this repo, regenerate with the command below
```

## Pipeline (run in order)

| # | Script | What it does |
|---|--------|--------------|
| 01 | `01_download.py` | Download the raw 10M-word BabyLM strict-small corpus |
| 02 | `02_train_tokenizer_baseline.py` | Train the 16k-vocab BPE tokenizer |
| 03 | `03_write_prompts.py` | Write the phase-specific generation prompt templates |
| 09 | `09_train_baseline_babyllama.py` | Train the baseline 58M model (no curriculum) |
| 15 | `15_generate_full_v3.py` | Dual-teacher (Llama-3.2-1B + Qwen2.5-1.5B) generation of the v3 14M-word phase pools (`phase_data/{phase}_14M_v3.txt`) |
| 14b | `14b_build_10M_v3.py` | Adaptively downsample the 14M pools to a 10M training corpus (`phase_data/{phase}_10M_v3.txt`) |
| 10b | `10b_train_curriculum_10M_v3.py` | Train the fixed-curriculum model: infant → toddler → child, 10 epochs/phase |
| 11b | `11b_prepare_adaptive_A_10M.py` | Prepare phase-A seed data for the adaptive curriculum |
| 12 | `12_train_adaptive_curriculum.py` | Train the adaptive curriculum model (student-conditioned teacher feedback loop; pass `--random_seed_control` for the ablation) |

## Raw corpus

`data/babylm10m_raw.txt` is not included in this repo (it's a direct download). Regenerate it with:

```bash
python scripts/01_download.py
```

## Generated corpora (`phase_data/`)

The v3 generation output **is** included directly, since regenerating it takes ~2-3 days:

- `{phase}_llama_v3.txt`, `{phase}_qwen_v3.txt` — raw per-teacher generations
- `{phase}_14M_v3.txt` — merged + deduplicated 14M-word pool (permanent archive, untouched)
- `{phase}_10M_v3.txt` — downsampled 10M training corpus actually used for training
- `corpus_stats_v3.json` — word/line counts for the downsampling step:

  | phase | source pool (14M) | downsampled (10M) |
  |-------|------------------:|-------------------:|
  | infant  | 2,360,361 words | 2,360,361 words (full pool, it was getting exhausted due to infant style duplication) |
  | toddler | 4,974,500 words | 3,819,819 words |
  | child   | 4,999,122 words | 3,819,820 words |
  | **total** | | **10,000,000 words** |

## Trained models

Model checkpoints are too large for GitHub (some files exceed its 100MB limit — e.g.
optimizer states up to ~446MB, `model.safetensors` up to ~376MB) and are hosted on
Google Drive instead:

**Drive folder: [https://drive.google.com/drive/folders/1GY2rvbwbDg_1pUG-YI4tzTHk4EuOoSVB](https://drive.google.com/drive/folders/1GY2rvbwbDg_1pUG-YI4tzTHk4EuOoSVB?usp=drive_link)**

Currently available there:
- `final_models.tar` — the baseline models (GPT-2 strict-small, GPT-2 strict-small-interaction,
  BabyLlama-58M)
- `curriculum_v3_model.tar` — the **fixed-curriculum v3** model
  (`models/curriculum_babyllama_58m_10M_v3/`), with a checkpoint saved after each
  curriculum phase: `phase1_infant/`, `phase2_toddler/`, `phase3_child/` (the fully-trained model)
- `baseline_babyllama_optimizer_checkpoints.tar` *(optional, large)* — intermediate training
  checkpoints with optimizer state, only needed to resume training rather than for inference/eval

The **adaptive-curriculum** model will be added once that run completes.

Each model folder contains the standard HuggingFace artifacts (`config.json`,
`model.safetensors`, tokenizer files) needed to load it directly with
`AutoModelForCausalLM.from_pretrained(...)`.
