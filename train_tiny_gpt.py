"""
Train a tiny, randomly initialised causal transformer (GPT-style) on
fineweb_corpus.txt for about 60 seconds on CPU.

Steps:
  1. Read fineweb_corpus.txt and fineweb_tokens.txt.
  2. Validate the token IDs against GPT-4o's o200k_base tokenizer
     (regenerate them from the corpus if they do not match).
  3. Remap the observed o200k_base token IDs to a compact internal vocabulary.
  4. Train the model to predict the next token, printing live:
         step | loss | elapsed time | tokens/second
  5. Generate text from the same prompt and random seed before training,
     every 20 updates, and at the end (tokens are streamed as they appear).
  6. Save the training log, loss plot, generated samples and model checkpoint
     to the folder "results".

Run:  python train_tiny_gpt.py            (default: 60 seconds of training)
      python train_tiny_gpt.py --seconds 30
"""

import argparse
import csv
import math
import os
import re
import sys
import time

import matplotlib

matplotlib.use("Agg")  # save plots to file, no window needed
import matplotlib.pyplot as plt
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS_FILE = os.path.join(HERE, "fineweb_corpus.txt")
TOKENS_FILE = os.path.join(HERE, "fineweb_tokens.txt")
OUT_DIR = os.path.join(HERE, "results")

# ----------------------------------------------------------------------------
# Settings (small on purpose: this is a teaching model, not a useful one)
# ----------------------------------------------------------------------------
BLOCK_SIZE = 64        # context length in tokens
BATCH_SIZE = 32        # sequences per update
N_EMBD = 64            # embedding size
N_HEAD = 4             # attention heads
N_LAYER = 2            # transformer blocks
LEARNING_RATE = 3e-3
PRINT_EVERY = 10       # print a step line every N updates
SAMPLE_EVERY = 20      # generate a sample every N updates
SAMPLE_TOKENS = 30     # new tokens per sample
TEMPERATURE = 1.0
TRAIN_SEED = 1337      # seed for weight initialisation and batch order
SAMPLE_SEED = 42       # the SAME seed is used for every sample

# Short sentence beginnings. The first one whose tokens all occur in the
# corpus (and therefore in the compact vocabulary) is used as the prompt.
PROMPT_CANDIDATES = [
    "If you have set yourself on",
    " If you have set yourself on",
    "The new",
    " The new",
]


# ----------------------------------------------------------------------------
# Logging: print to the terminal and write to results/training_log.txt
# ----------------------------------------------------------------------------
class Logger:
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")

    def write(self, text="", end="\n"):
        sys.stdout.write(text + end)
        sys.stdout.flush()
        self.file.write(text + end)
        self.file.flush()

    def close(self):
        self.file.close()


# ----------------------------------------------------------------------------
# Data: read, validate, remap
# ----------------------------------------------------------------------------
def load_and_validate(enc, log):
    with open(CORPUS_FILE, encoding="utf-8-sig") as f:
        corpus = f.read()
    # A text editor may add a final line break when saving; remove it.
    corpus = corpus.rstrip("\r\n")

    with open(TOKENS_FILE, encoding="utf-8-sig") as f:
        file_ids = [int(x) for x in re.findall(r"\d+", f.read())]

    expected = enc.encode_ordinary(corpus)

    log.write(f"Corpus:                               {len(corpus):,} characters")
    log.write(f"Token IDs in fineweb_tokens.txt:      {len(file_ids):,}")
    log.write(f"Token IDs from o200k_base(corpus):    {len(expected):,}")

    if file_ids == expected:
        log.write("Validation OK: fineweb_tokens.txt matches the corpus exactly.")
        return corpus, file_ids

    first_diff = next(
        (i for i, (a, b) in enumerate(zip(file_ids, expected)) if a != b),
        min(len(file_ids), len(expected)),
    )
    regen_path = os.path.join(OUT_DIR, "fineweb_tokens_regenerated.txt")
    with open(regen_path, "w", encoding="utf-8") as f:
        f.write(", ".join(str(t) for t in expected))
    log.write(
        f"Validation FAILED: first difference at position {first_diff}. "
        f"Using token IDs regenerated from the corpus instead "
        f"(saved to results/fineweb_tokens_regenerated.txt)."
    )
    return corpus, expected


def get_batch(data, generator):
    ix = torch.randint(len(data) - BLOCK_SIZE - 1, (BATCH_SIZE,), generator=generator)
    x = torch.stack([data[i : i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + BLOCK_SIZE] for i in ix])
    return x, y


# ----------------------------------------------------------------------------
# Model: a tiny GPT-style causal transformer
# ----------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # is_causal=True: each position may only look at earlier positions
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.apply(self._init_weights)  # random initialisation

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


# ----------------------------------------------------------------------------
# Prompt and generation
# ----------------------------------------------------------------------------
def choose_prompt(enc, tok2int, token_ids):
    for text in PROMPT_CANDIDATES:
        ids = enc.encode_ordinary(text)
        if all(t in tok2int for t in ids):
            return text, ids
    ids = token_ids[:6]  # fallback: the first tokens of the corpus
    return enc.decode(ids), ids


@torch.no_grad()
def generate(model, enc, prompt_ids, tok2int, int2tok, label, log, samples_file):
    gen = torch.Generator().manual_seed(SAMPLE_SEED)  # same seed every time
    idx = torch.tensor([[tok2int[t] for t in prompt_ids]], dtype=torch.long)
    out_ids = list(prompt_ids)
    shown = enc.decode(out_ids)

    was_training = model.training
    model.eval()
    log.write(f"  [{label}] {shown}", end="")
    for _ in range(SAMPLE_TOKENS):
        logits, _ = model(idx[:, -model.block_size :])
        probs = F.softmax(logits[:, -1, :] / TEMPERATURE, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1, generator=gen)
        idx = torch.cat([idx, nxt], dim=1)
        out_ids.append(int2tok[nxt.item()])  # map back to o200k_base ID
        text = enc.decode(out_ids)
        log.write(text[len(shown) :], end="")  # stream the new token
        shown = text
    log.write("")
    if was_training:
        model.train()

    samples_file.write(f"[{label}] {shown}\n")
    samples_file.flush()
    return shown


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def save_loss_plot(losses, vocab_size, path):
    steps = list(range(1, len(losses) + 1))
    window = 20
    smooth = []
    running = 0.0
    for i, l in enumerate(losses):
        running += l
        if i >= window:
            running -= losses[i - window]
        smooth.append(running / min(i + 1, window))

    plt.figure(figsize=(8, 4.5))
    plt.plot(steps, losses, linewidth=0.6, alpha=0.4, label="loss per update")
    plt.plot(steps, smooth, linewidth=1.8, label=f"moving average ({window} updates)")
    plt.axhline(math.log(vocab_size), linestyle="--", linewidth=1,
                label=f"ln(vocab size) = {math.log(vocab_size):.2f} (random guessing)")
    plt.xlabel("update step")
    plt.ylabel("cross-entropy loss")
    plt.title("Tiny transformer trained on fineweb_corpus.txt")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=60.0,
                        help="training time budget in seconds (default 60)")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    log = Logger(os.path.join(OUT_DIR, "training_log.txt"))
    torch.manual_seed(TRAIN_SEED)

    log.write(f"PyTorch {torch.__version__} | device: CPU | threads: {torch.get_num_threads()}")
    enc = tiktoken.get_encoding("o200k_base")  # GPT-4o tokenizer

    # --- data ---
    corpus, token_ids = load_and_validate(enc, log)
    vocab_ids = sorted(set(token_ids))                     # observed o200k_base IDs
    tok2int = {t: i for i, t in enumerate(vocab_ids)}      # o200k_base -> internal
    int2tok = vocab_ids                                    # internal -> o200k_base
    data = torch.tensor([tok2int[t] for t in token_ids], dtype=torch.long)
    vocab_size = len(vocab_ids)
    if len(data) <= BLOCK_SIZE + 1:
        sys.exit("Corpus is too short for the chosen BLOCK_SIZE.")

    log.write(f"Compact vocabulary: {vocab_size:,} distinct tokens "
              f"(out of {enc.n_vocab:,} in o200k_base)")

    # --- model ---
    model = TinyGPT(vocab_size, BLOCK_SIZE, N_EMBD, N_HEAD, N_LAYER)
    n_params = sum(p.numel() for p in model.parameters())
    log.write(f"Model: {N_LAYER} layers, {N_HEAD} heads, embedding {N_EMBD}, "
              f"context {BLOCK_SIZE} tokens, {n_params:,} parameters")
    log.write(f"Loss of a model that guesses uniformly: ln({vocab_size}) = {math.log(vocab_size):.3f}")

    prompt_text, prompt_ids = choose_prompt(enc, tok2int, token_ids)
    log.write(f'Prompt: "{prompt_text}" | sample seed: {SAMPLE_SEED} | temperature: {TEMPERATURE}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    batch_gen = torch.Generator().manual_seed(TRAIN_SEED)

    samples_file = open(os.path.join(OUT_DIR, "generated_samples.txt"), "w", encoding="utf-8")
    samples_file.write(f'Prompt: "{prompt_text}" | seed {SAMPLE_SEED} | temperature {TEMPERATURE}\n\n')
    csv_file = open(os.path.join(OUT_DIR, "training_log.csv"), "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["step", "loss", "elapsed_seconds", "tokens_per_second"])

    # --- sample before training ---
    log.write("\n=== Sample BEFORE training (random weights) ===")
    generate(model, enc, prompt_ids, tok2int, int2tok, "step 0, before training", log, samples_file)

    # --- training ---
    log.write(f"\n=== Training for about {args.seconds:.0f} seconds on CPU ===")
    log.write("(elapsed time = pure training time; time spent generating samples is excluded)")
    log.write("step | loss | elapsed time | tokens/second")

    model.train()
    step, train_time, tokens_seen = 0, 0.0, 0
    losses = []
    last_printed = 0
    while train_time < args.seconds:
        t0 = time.perf_counter()
        x, y = get_batch(data, batch_gen)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        train_time += time.perf_counter() - t0

        step += 1
        tokens_seen += x.numel()
        loss_value = loss.item()
        tokens_per_sec = tokens_seen / train_time
        losses.append(loss_value)
        csv_writer.writerow([step, f"{loss_value:.6f}", f"{train_time:.3f}", f"{tokens_per_sec:.1f}"])

        if step == 1 or step % PRINT_EVERY == 0:
            log.write(f"{step:5d} | {loss_value:.4f} | {train_time:6.1f} s | {tokens_per_sec:,.0f} tokens/s")
            last_printed = step
        if step % SAMPLE_EVERY == 0:
            generate(model, enc, prompt_ids, tok2int, int2tok, f"step {step}", log, samples_file)

    if last_printed != step:
        log.write(f"{step:5d} | {loss_value:.4f} | {train_time:6.1f} s | {tokens_per_sec:,.0f} tokens/s")
    csv_file.close()

    # --- sample after training ---
    log.write("\n=== Sample AFTER training ===")
    generate(model, enc, prompt_ids, tok2int, int2tok, f"step {step}, final", log, samples_file)
    samples_file.close()

    # --- save checkpoint and plot ---
    ckpt_path = os.path.join(OUT_DIR, "model_checkpoint.pt")
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": {
                "vocab_size": vocab_size,
                "block_size": BLOCK_SIZE,
                "n_embd": N_EMBD,
                "n_head": N_HEAD,
                "n_layer": N_LAYER,
            },
            "id2tok": vocab_ids,  # internal ID -> o200k_base token ID
            "tokenizer": "o200k_base",
            "prompt": prompt_text,
            "sample_seed": SAMPLE_SEED,
            "temperature": TEMPERATURE,
            "steps": step,
            "final_loss": loss_value,
        },
        ckpt_path,
    )
    plot_path = os.path.join(OUT_DIR, "loss_plot.png")
    save_loss_plot(losses, vocab_size, plot_path)

    log.write("\n=== Done ===")
    log.write(f"Updates: {step:,} | final loss: {loss_value:.4f} | training time: {train_time:.1f} s")
    log.write("Saved in the folder 'results':")
    log.write("  training_log.txt       (everything printed above)")
    log.write("  training_log.csv       (step, loss, elapsed time, tokens/second for every update)")
    log.write("  loss_plot.png          (loss curve)")
    log.write("  generated_samples.txt  (all samples)")
    log.write("  model_checkpoint.pt    (trained weights + vocabulary mapping)")
    log.close()


if __name__ == "__main__":
    main()
