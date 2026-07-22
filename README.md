# BabyLM 2026 — Strict-Small Track

In this project we trained  58M-parameter Llama-style langguage models on the 10M BabylM corpus and compared these three training :
-**Baseline** — standard training on the cleaned real corpus, all data shuffled together.
- **Fixed curriculum** — phased training on synthetic data ordered by developmental
  complexity named as : **infant → toddler → child**, phases trained sequentially with weights
  carried forward.
- **Adaptive curriculum** — same phase structure, but each phase pairs a fixed "Fundamental Stage"
  sub-phase with iterative "Adaptive Feedback Phase" sub-phases in which the dual teachers
  (Llama-3.2-1B-Instruct + Qwen2.5-1.5B-Instruct) are shown the *current student's own
  outputs* and asked to generate new material beyond what the student already produced.


## Reported models (the paper's final results)

The results in the paper are the **5-epoch** runs of all three regimes. T

| Setting | Value |
|---|---|
| Architecture | `LlamaForCausalLM`, random init — hidden 512, intermediate 1024, 16 layers, 8 attention heads (8 KV heads, no GQA), RoPE, untied embeddings → **58.34M params** |
| Context length | 512 (`max_position_embeddings`) |
| Tokenizer | 16k-vocab BPE trained on the **cleaned** corpus → `tokenizers/preprocess_clean_16k_hf` |
| Sequence handling | **one sentence per example**, truncated to 128 tokens, no packing; `<s> … </s>` post-processor |
| Epochs | **5** (per phase for the curricula) |
| Effective batch | 256 · LR 3e-4 cosine · warmup 0.05 · weight decay 0.1 · bf16 · seed 42 |

Training commands:

```bash
# Baseline (clean real corpus, ~9.02M words after cleaning)
python scripts/23_train_baseline_clean_ckpt.py --epochs 5

# Fixed curriculum (clean synthetic, ~10.0M words, infant -> toddler -> child)
python scripts/24_train_fixed_epochs.py --epochs 5

# Adaptive curriculum (synthetic A + student-conditioned teacher feedback B)
python scripts/latest_v2_12_train_adaptive.py --a_variant synth --a_epochs 5 --b_epochs 5
```

The trained models are on the Hugging Face Hub:

1) `ksu-help/babylm2026-strict-small-baseline-ep5`
2) `ksu-help/babylm2026-strict-small-fixed-ep5`
3) `ksu-help/babylm2026-strict-small-adaptive-synth-ep5`

## Data-cleaning pipeline

A key step is cleaning the corpus **before** the tokenizer is trained, so the tokenizer never learns CHILDES markup. This is what `tokenizers/preprocess_clean_16k_hf` is mainly trained on.

| # | Script | What it does |
|---|--------|--------------|
| 16 | `16_preprocess_clean_corpus.py` | Strips CHILDES speaker tags (`*MOT:`), drop `@`/`%` header/tier lines, remove `xxx`/`yyy`/`www` unintelligibility markers and wiki `=` headers → `data/preprocess_babylm10m_clean.txt` |
| 17 | `17_preprocess_train_tokenizer.py` | Trains the 16k BPE on the **cleaned** corpus → `tokenizers/preprocess_clean_16k[_hf]` |
| 18 | `18_preprocess_clean_phase_data.py` | Applies the same Regex cleaning to the phase corpora (plus subtitle-dash and bracket-annotation removal) |
| 19 | `19_preprocess_clean_refusals.py` | `.filter()` that drops leaked teacher refusals; word-boundaried, dry-run unless `--apply` |
| 20 | `20_preprocess_build_adaptive_blend.py` | Build the adaptive A-subphase files `synth_{phase}_A.txt` (`--real_frac` sets synthetic/real mix, `--ratio` sets A's share; `random.seed(42)`) |
| 21 | `21_build_fixed_full10m_cleanfirst.py` | **Clean first, then downsample**

> **Two filters used mainly** `19_preprocess_clean_refusals.py` (drops teacher refusals) **is used** in the reported pipeline. `scripts/profanity_filter.py` and the resulting `*_filtered.txt` pools are a separately-contributed utility that was **not applied finally** to the corpora used for the reported final models.

## Full pipeline (run in order)

```
01  01_download.py                    Downloads the raw 10M-word strict-small corpus
02  02_train_tokenizer_baseline.py    raw-corpus tokenizer 
03  03_write_prompts.py               Writes the phase-specific generation prompts
15  15_generate_full_v3.py            Dual-teacher generation of the 14M-word phase pools
16  16_preprocess_clean_corpus.py     Clean the real corpus
17  17_preprocess_train_tokenizer.py  Trains the clean 16k tokenizer (used by all models)
18  18_preprocess_clean_phase_data.py Cleans the phase corpora
19  19_preprocess_clean_refusals.py   Drops the leaked teacher refusals
20  20_preprocess_build_adaptive_blend.py  Build adaptive Fundamental Subphase files
21  21_build_fixed_full10m_cleanfirst.py   Clean-first downsample to the 10M fixed corpus
23  23_train_baseline_clean_ckpt.py   Train Baseline  (--epochs 5)
24  24_train_fixed_epochs.py          Train Fixed curriculum (--epochs 5)
    latest_v2_12_train_adaptive.py    Train Feedback Curriculum (--FundamentalPhase_epochs 5 --FeedbackPhase_epochs 5)
```

## Tokenizers

- `tokenizers/preprocess_clean_16k_hf/` —used by every reported model is the 16k BPE trained
  on the cleaned corpus (script 17).
- `tokenizers/baseline_16k/` — trained on the raw (uncleaned) corpus by script

## Data

- `data/babylm10m_raw.txt` — raw corpus, regenerate with `python scripts/01_download.py`.
- The derived corpora (`data/preprocess_babylm10m_clean.txt`,
  `phase_data/preprocess_*_10M_v3_full.txt`, `phase_data/synth_*_A.txt`) are notcommitted
  to keep the repo small. They regenerate deterministically by running scripts 16 → 21 on
  the `phase_data/*_v3.txt` pools that are committed (script 20 uses `random.seed(42)`).

## Generated corpora (`phase_data/`)

The v3 generation output is committed directly, since regenerating take times

- `{phase}_llama_v3.txt`, `{phase}_qwen_v3.txt` — raw per-teacher generations
- `{phase}_14M_v3.txt` — merged + deduplicated pool (permanent archive)
- `{phase}_10M_v3.txt` — downsampled corpus
- `corpus_stats_v3.json` — word/line counts


Earlier iterations trained the baseline and fixed curriculum at 10 epochs using the
raw-corpus tokenizer, before the cleaning stage above was introduced
(`09_train_baseline_babyllama.py`, `10b_train_curriculum_10M_v3.py`,
`12_train_adaptive_curriculum.py`, `14b_build_10M_v3.py`). The reported results use the cleaned 5-epoch pipeline described above.
