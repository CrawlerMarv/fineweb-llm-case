# From internet text to an AI assistant

**Student:** Marvin Eichberger
**Course:** AI in Business and Accounting, University of Southern Denmark (SDU)
**Repository:** https://github.com/CrawlerMarv/fineweb-llm-case

This repository contains all files created for the case *"From internet text to an AI assistant"*. The table below shows which files belong to which step, followed by the key results.

## Overview of files

| Step | Files |
|---|---|
| 1. Training data | `fineweb_sample.json` (10 FineWeb documents), `fineweb_corpus.txt` (their text fields joined into one block) |
| 2. Text representation | `fineweb_bits.txt` (first sentence as bits), `fineweb_bytes.txt` (first sentence as decimal bytes), `fineweb_tokens.txt` (GPT-4o token IDs of the whole corpus) |
| 3. Train a small model | `train_tiny_gpt.py`, `requirements.txt`, folder `results/` (`training_log.txt`, `training_log.csv`, `loss_plot.png`, `generated_samples.txt`, `model_checkpoint.pt`) |
| 3. Test the trained model | `sky_completions.py` → `results/sky_completions.txt`, `corpus_completions.py` → `results/corpus_completions.txt` |
| 4. Base model and assistant | `Base modell and assistant.docx` (screenshots of all runs, prompting a base model, knowledge cutoff, fact checks) |
| 5. Supervised fine-tuning | `conversations.json` (three question–answer pairs from OpenAssistant/oasst1) |
| 6. Hallucinations, thinking and tools | `step6_hallucinations_thinking_tools.md` (all answers, checks and conclusions), folder `step6_screenshots/` |
| 7. Run a model locally | `local_model.png` (LM Studio, SmolLM2-1.7B-Instruct, pelican joke) |

## Key results

**1. Training data:** 10 documents from FineWeb (sample-10BT) were joined into one corpus of 22,044 characters. The texts include forum posts, news, blog posts and a restaurant inspection report, illustrating how mixed and noisy web training data is.

**2. Text representation:** The first sentence was converted to bits and bytes (one 8-digit group = one byte). Tokenizing the whole corpus with GPT-4o's `o200k_base` tokenizer gave 4,731 tokens.

**3. Training a small model:** A randomly initialized causal transformer (2 layers, 4 heads, 336,384 parameters) was trained for 60 seconds on CPU (2,959 updates). The token IDs from Tiktokenizer matched the corpus exactly. The corpus uses only 1,814 of the 200,019 tokens in `o200k_base`; these were remapped to a compact vocabulary.
- The loss fell from the random-guessing level (ln 1,814 ≈ 7.50) to 0.054.
- Before training, the generated text was random token salad; after training, the model reproduced the corpus word for word. With 4,731 tokens and about 1,280 passes over the same text, the model **memorized** the data instead of learning general language.
- *"The sky is …"* failed: the token " sky" never occurs in the corpus, so the model has no embedding for it.
- The beginning "I wont use" from the corpus was completed to the original sentence "I wont use it again." in 100 out of 100 runs with different random seeds; in 94 runs all 20 generated tokens matched the corpus word for word.

**4. Base model and assistant (SmolLM2-135M vs. SmolLM2-135M-Instruct):** The base model continues text (e.g. it turns "What is 2+2?" into a quiz list), while the instruct model answers like an assistant. Putting a Human/Assistant conversation in front of "Why is the sky blue?" made the base model answer in assistant style, but the content was a hallucination. The knowledge-cutoff test showed confidently invented Nobel Prize winners for both 2020 and 2026.

**5. Supervised fine-tuning:** Three question–answer pairs (rank-0 answers) were taken from OpenAssistant/oasst1 and saved in a chat format. Even these human-written, top-ranked answers contain errors (e.g. a citation that does not support the claim), showing that SFT data must be curated.

**6. Hallucinations, thinking and tools (Gemini 4 Hydrogen, Google AI Studio):**
- Obscure article: without the article, 2/5 correct, 3 declined, none invented; with the article attached, 5/5 correct.
- "Who created you?": Gemini answered correctly; SmolLM2-135M-Instruct gave a vague answer without naming Hugging Face.
- Retailer calculation (correct result €930.46): correct in all four runs (thinking level High and Low, with and without the calculation shown).
- 9.11 vs. 9.9, r's in "strawberry", every third character of "Ubiquitous": correct without code and with executed code (9.9, 3, Uqts); with code, the result comes from actually executing the operations.

**7. Running a model locally:** SmolLM2-1.7B-Instruct (GGUF, LM Studio) ran fully offline on a MacBook. It produced a joke in the right form, but not about pelicans and without a working punchline, illustrating the trade-off between local, private models and the capability of large cloud models.

## How to rerun step 3

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_tiny_gpt.py
python sky_completions.py
python corpus_completions.py
```
