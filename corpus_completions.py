"""
Pick a short sentence that appears exactly in fineweb_corpus.txt (preferably
with a common opening such as "The", "It", "This" ...), use its first few words
as the sentence beginning, check that every token of that beginning exists in
the trained model's saved vocabulary (otherwise try the next sentence), then
generate 100 completions with the trained model.

Saves the chosen sentence, the beginning and all outputs to
results/corpus_completions.txt.

Run (inside the repo folder, with the .venv activated):
    python corpus_completions.py
"""

import os
import re
import sys

import tiktoken
import torch
import torch.nn.functional as F

from train_tiny_gpt import TinyGPT  # same model definition as in training

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS_FILE = os.path.join(HERE, "fineweb_corpus.txt")
CHECKPOINT = os.path.join(HERE, "results", "model_checkpoint.pt")
OUT_FILE = os.path.join(HERE, "results", "corpus_completions.txt")

BEGINNING_WORDS = 3          # how many words of the sentence form the beginning
MIN_WORDS, MAX_WORDS = 5, 15  # what counts as a "short sentence"
COMMON_OPENINGS = {"The", "It", "This", "I", "We", "If", "In", "A", "He",
                   "She", "They", "You", "There", "Some", "Many"}
N_COMPLETIONS = 100
NEW_TOKENS = 20
TEMPERATURE = 1.0
BASE_SEED = 0  # completion i uses seed BASE_SEED + i


def candidate_sentences(corpus):
    """Short, ordinary sentences in corpus order; common openings first."""
    parts = re.split(r"(?<=[.!?])\s+", corpus)
    good = []
    for s in parts:
        s = s.strip()
        words = s.split()
        if not (MIN_WORDS <= len(words) <= MAX_WORDS):
            continue
        if not s[0].isupper() or not s.endswith((".", "!", "?")):
            continue
        if re.search(r"[|\d*()\[\]]", s):  # skip table rows, numbers, markup
            continue
        if s not in corpus:  # must appear exactly in the corpus
            continue
        good.append(s)
    preferred = [s for s in good if s.split()[0] in COMMON_OPENINGS]
    others = [s for s in good if s.split()[0] not in COMMON_OPENINGS]
    return preferred + others


def main():
    with open(CORPUS_FILE, encoding="utf-8-sig") as f:
        corpus = f.read().rstrip("\r\n")

    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    cfg = ckpt["config"]
    model = TinyGPT(cfg["vocab_size"], cfg["block_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    id2tok = ckpt["id2tok"]                              # internal ID -> o200k_base ID
    tok2int = {t: i for i, t in enumerate(id2tok)}       # o200k_base ID -> internal ID
    enc = tiktoken.get_encoding(ckpt["tokenizer"])

    # --- choose sentence and beginning ---
    chosen = None
    rejected = []
    for sentence in candidate_sentences(corpus):
        beginning = " ".join(sentence.split()[:BEGINNING_WORDS])
        ids = enc.encode_ordinary(beginning)
        missing = [enc.decode([t]) for t in ids if t not in tok2int]
        if missing:
            rejected.append((beginning, missing))
            continue
        chosen = (sentence, beginning, ids)
        break

    if chosen is None:
        sys.exit("No suitable sentence found whose beginning is fully in the model's vocabulary.")

    sentence, beginning, prompt_ids = chosen
    lines = [
        f'Chosen sentence (appears exactly in fineweb_corpus.txt): "{sentence}"',
        f'Sentence beginning used as prompt: "{beginning}"',
        "Beginning tokens (o200k_base ID -> text): "
        + ", ".join(f"{t} -> {enc.decode([t])!r}" for t in prompt_ids),
        "All beginning tokens are in the model's vocabulary: yes",
    ]
    if rejected:
        lines.append("Beginnings tried before and rejected (tokens missing from vocabulary):")
        lines += [f'  "{b}" -> missing {m}' for b, m in rejected]
    lines.append(f"{N_COMPLETIONS} completions, {NEW_TOKENS} new tokens each, "
                 f"temperature {TEMPERATURE}, seeds {BASE_SEED}-{BASE_SEED + N_COMPLETIONS - 1}")
    lines.append("")
    for line in lines:
        print(line)

    # --- generate ---
    reproduced = 0
    with torch.no_grad():
        for i in range(N_COMPLETIONS):
            gen = torch.Generator().manual_seed(BASE_SEED + i)
            idx = torch.tensor([[tok2int[t] for t in prompt_ids]], dtype=torch.long)
            out_ids = list(prompt_ids)
            for _ in range(NEW_TOKENS):
                logits, _ = model(idx[:, -cfg["block_size"]:])
                probs = F.softmax(logits[:, -1, :] / TEMPERATURE, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen)
                idx = torch.cat([idx, nxt], dim=1)
                out_ids.append(id2tok[nxt.item()])
            text = enc.decode(out_ids)
            if text.startswith(sentence) or sentence.startswith(text):
                reproduced += 1
            line = f"{i + 1:3d}: {text}"
            print(line)
            lines.append(line)

    summary = (f"\nCompletions that reproduce the original sentence word for word "
               f"(as far as generated): {reproduced}/{N_COMPLETIONS}")
    print(summary)
    lines.append(summary)

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
