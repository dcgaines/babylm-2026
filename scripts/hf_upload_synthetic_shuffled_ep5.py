"""HF upload for the shuffled-synthetic baseline (5 epochs, Review 1 control).

Adapted from scripts/hf_upload_model.py: this model saves its final checkpoint
directly at BASE (no BASE/final subfolder), same layout as
preprocess_baseline_babyllama_58m_ckpt_ep5. Pushes BASE -> main, and each
chck_* subfolder -> its own branch, with the tokenizer_config.json fix
(TokenizersBackend -> PreTrainedTokenizerFast) applied on every branch.
"""
import os, json, tempfile

from huggingface_hub import HfApi

BASE = "/home/sislam22/babylm2026_final/models/preprocess_synthetic_shuffled_baseline_ep5"
REPO = "ksu-help/babylm2026-strict-small-synthetic-baseline-ep5"

FIXED = {
    "tokenizer_class": "PreTrainedTokenizerFast",
    "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>",
    "pad_token": "<pad>", "mask_token": "<mask>",
    "model_max_length": 1024, "clean_up_tokenization_spaces": False,
}

api = HfApi()
api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
tmp = tempfile.mkdtemp()
cfgpath = os.path.join(tmp, "tokenizer_config.json")
json.dump(FIXED, open(cfgpath, "w"), indent=2)


def push(folder, branch):
    if branch != "main":
        api.create_branch(REPO, branch=branch, exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=REPO, revision=branch,
                      commit_message=f"upload {branch}",
                      ignore_patterns=["tokenizer_config.json", "merged_shuffled_corpus.txt"])
    api.upload_file(path_or_fileobj=cfgpath, path_in_repo="tokenizer_config.json",
                    repo_id=REPO, revision=branch, commit_message=f"fix tokenizer_config {branch}")
    print(f"[done] {branch}", flush=True)


push(BASE, "main")
for c in sorted((d for d in os.listdir(BASE) if d.startswith("chck_")),
                key=lambda x: int(x.split("_")[1].rstrip("M"))):
    push(f"{BASE}/{c}", c)

branches = sorted(r.name for r in api.list_repo_refs(REPO).branches)
print("ALL DONE. branch count:", len(branches), flush=True)
