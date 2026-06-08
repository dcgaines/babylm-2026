"""Train a 16K BPE tokenizer on raw BabyLM strict-small data.
This tokenizer is used for the baseline student model."""

import os
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from transformers import PreTrainedTokenizerFast

VOCAB_SIZE = 16000
SPECIALS = ["<s>", "</s>", "<pad>", "<unk>", "<mask>"]

tok = Tokenizer(BPE(unk_token="<unk>"))
tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
tok.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=SPECIALS,
    initial_alphabet=ByteLevel.alphabet(),
)
tok.train(files=["data/babylm10m_raw.txt"], trainer=trainer)

os.makedirs("tokenizers/baseline_16k", exist_ok=True)
tok.save("tokenizers/baseline_16k/tokenizer.json")

hf_tok = PreTrainedTokenizerFast(
    tokenizer_file="tokenizers/baseline_16k/tokenizer.json",
    bos_token="<s>", eos_token="</s>",
    pad_token="<pad>", unk_token="<unk>", mask_token="<mask>",
)
hf_tok.save_pretrained("tokenizers/baseline_16k_hf")
print(f"Tokenizer-1 saved. Vocab size: {hf_tok.vocab_size}")
print("Test:", hf_tok("The cat sat on the mat."))