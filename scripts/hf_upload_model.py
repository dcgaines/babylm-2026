import os, json, tempfile, sys
from huggingface_hub import HfApi

BASE = sys.argv[1]   # e.g. models/preprocess_adaptive_blend
REPO = sys.argv[2]   # e.g. ksu-help/babylm2026-strict-small-adaptive-blend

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
                      ignore_patterns=["tokenizer_config.json"])
    api.upload_file(path_or_fileobj=cfgpath, path_in_repo="tokenizer_config.json",
                    repo_id=REPO, revision=branch, commit_message=f"fix tokenizer_config {branch}")
    print(f"[done] {branch}", flush=True)

push(f"{BASE}/final", "main")
for c in sorted(d for d in os.listdir(BASE) if d.startswith("chck_")):
    push(f"{BASE}/{c}", c)
branches = sorted(r.name for r in api.list_repo_refs(REPO).branches)
print("ALL DONE. branch count:", len(branches), flush=True)
