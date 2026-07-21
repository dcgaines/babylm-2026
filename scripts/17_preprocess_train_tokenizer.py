"""Train the 16K BPE tokenizer on the cleaned corpus (preprocess run)."""

import os
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from transformers import PreTrainedTokenizerFast

VOCAB_SIZE = 16000
SPECIALS = ["<s>", "</s>", "<pad>", "<unk>", "<mask>"]
CLEAN_FILE = "data/preprocess_babylm10m_clean.txt"

tok = Tokenizer(BPE(unk_token="<unk>"))
tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
tok.decoder = ByteLevelDecoder()

trainer = BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIALS, initial_alphabet=ByteLevel.alphabet())
tok.train(files=[CLEAN_FILE], trainer=trainer)

os.makedirs("tokenizers/preprocess_clean_16k", exist_ok=True)
tok.save("tokenizers/preprocess_clean_16k/tokenizer.json")

hf_tok = PreTrainedTokenizerFast(
    tokenizer_file="tokenizers/preprocess_clean_16k/tokenizer.json",
    bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>", mask_token="<mask>",
)
hf_tok.save_pretrained("tokenizers/preprocess_clean_16k_hf")
print(f"Tokenizer saved. Vocab size: {hf_tok.vocab_size}")
print("Test:", hf_tok("The cat sat on the mat."))
