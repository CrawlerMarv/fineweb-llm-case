"""
Load the trained tiny model (results/model_checkpoint.pt) and complete
"The sky is" 100 times. Results are saved to results/sky_completions.txt.

If the prompt contains tokens that never occur in fineweb_corpus.txt, the model
has no embedding for them. In that case the script stops, lists the missing
tokens and writes that result to sky_completions.txt instead.

Run (inside the repo folder, with the .venv activated):
    python sky_completions.py
"""

import os
import sys

import tiktoken
import torch
import torch.nn.functional as F

from train_tiny_gpt import TinyGPT  # same model definition as in training

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT = os.path.join(HERE, "results", "model_checkpoint.pt")
OUT_FILE = os.path.join(HERE, "results", "sky_completions.txt")

PROMPT = "The sky is"
N_COMPLETIONS = 100
NEW_TOKENS = 20
TEMPERATURE = 1.0
BASE_SEED = 0  # completion i uses seed BASE_SEED + i


def save_and_print(lines):
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved to {OUT_FILE}")


def main():
    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    cfg = ckpt["config"]
    model = TinyGPT(cfg["vocab_size"], cfg["block_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    id2tok = ckpt["id2tok"]                              # internal ID -> o200k_base ID
    tok2int = {t: i for i, t in enumerate(id2tok)}       # o200k_base ID -> internal ID
    enc = tiktoken.get_encoding(ckpt["tokenizer"])

    prompt_ids = enc.encode_ordinary(PROMPT)
    pieces = [(t, enc.decode([t])) for t in prompt_ids]
    missing = [(t, s) for t, s in pieces if t not in tok2int]

    lines = [
        f'Prompt: "{PROMPT}"',
        "Prompt tokens (o200k_base ID -> text): " + ", ".join(f"{t} -> {s!r}" for t, s in pieces),
        f"Model vocabulary: {len(id2tok)} tokens (only tokens that occur in fineweb_corpus.txt)",
        "",
    ]
    for line in lines:
        print(line)

    if missing:
        fail = ["FAILED: these prompt tokens do not occur in fineweb_corpus.txt, "
                "so they are not in the model's vocabulary:"]
        fail += [f"  {t} -> {s!r}" for t, s in missing]
        fail.append("The model has no embedding for these tokens and cannot process this prompt.")
        for line in fail:
            print(line)
        save_and_print(lines + fail)
        sys.exit(1)

    lines.append(f"{N_COMPLETIONS} completions, {NEW_TOKENS} new tokens each, "
                 f"temperature {TEMPERATURE}, seeds {BASE_SEED}-{BASE_SEED + N_COMPLETIONS - 1}")
    lines.append("")
    print(lines[-2] + "\n")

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
            line = f"{i + 1:3d}: {enc.decode(out_ids)}"
            print(line)
            lines.append(line)

    save_and_print(lines)


if __name__ == "__main__":
    main()
