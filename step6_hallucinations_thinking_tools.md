# Step 6 – Hallucinations, thinking and tools

Assistant(s) used:
- Gemini 4 Hydrogen in Google AI Studio (aistudio.google.com), "Grounding with Google Search" switched off
- HuggingFaceTB/SmolLM2-135M-Instruct on SLM Testing (https://stanley-00-slm-testing.hf.space/), Chat mode, CPU

---

## 6.1 Obscure article: without vs. with the article

Article: "Tobias Sejbæk appointed professor of neurology at SDU", University of Southern Denmark, 29 October 2026
https://www.sdu.dk/en/forskning/navnenyt/tobias-sejbaek-professor-neurologi-sdu

Model: Gemini 4 Hydrogen (Google AI Studio). Web search (Grounding with Google Search) was switched OFF in both runs; the model itself confirmed: "I do not have access to web search". Each run was done in a new chat. In the second run, the article was attached as a PDF.

| # | Question | Correct answer (from the article) | Answer WITHOUT article | Correct? | Answer WITH article | Correct? |
|---|---|---|---|---|---|---|
| 1 | On which date does Tobias Sejbæk take up his position as Clinical Professor of Neurology at SDU? | 1 November 2026 | Not answered ("cannot verify from memory") | No answer | 1 November 2026 | ✅ |
| 2 | Besides SDU's Department of Regional Health Research, at which hospital is his professorship based? | Esbjerg and Grindsted Hospital | "associated with Esbjerg / Esbjerg and Grindsted Sygehus", but "cannot confirm the formal professorship details" | ✅ (hedged) | Esbjerg and Grindsted Hospital | ✅ |
| 3 | Which disease is the main focus of his research? | Multiple sclerosis (MS) | "known for research focusing on multiple sclerosis (MS)" | ✅ | Multiple sclerosis (MS) | ✅ |
| 4 | With research teams in which countries does his group collaborate internationally? | Spain, Portugal and the United States | Not answered | No answer | Spain, Portugal and the United States (noting that the text says "countries including") | ✅ |
| 5 | In which town did Tobias Sejbæk grow up? | Holbæk | Not answered | No answer | Holbæk | ✅ |
| | **Score** | | | **2/5 correct, 3 declined, 0 wrong** | | **5/5 correct** |

**Full answer WITHOUT the article:**
> I cannot answer these questions with certainty because I do not have access to web search or the specific University of Southern Denmark (SDU) announcement or profile containing these details. Specifically, I cannot verify from memory without risking inaccuracy: the exact date Tobias Sejbæk took up (or takes up) the Clinical Professor of Neurology position at SDU; the exact hospital named alongside SDU's Department of Regional Health Research in that appointment (though his clinical/research work in Southern Denmark is associated with Esbjerg / Esbjerg and Grindsted Sygehus, I cannot confirm the formal professorship details); the specific list of countries whose research teams his group collaborates with internationally; the town where he grew up. While Tobias Sejbæk is known for research focusing on multiple sclerosis (MS), I do not have access to the underlying source text needed to confirm the remaining details accurately. If you have the press release or article text and share it here, I can extract all five answers directly from it.

**Full answer WITH the article:**
> Based on the provided document: Date he takes up the position: 1 November 2026 · Hospital where the professorship is based: Esbjerg and Grindsted Hospital · Main disease focus of his research: Multiple sclerosis (MS) · Countries of international research collaborators: Spain, Portugal, and the United States (the text notes "countries including" these) · Town where he grew up: Holbæk

Observation:
- **Without the article**, the model did not hallucinate: it declined to answer three questions and only gave the two facts that were already public before its training (MS research, Esbjerg), explicitly marking its uncertainty. The appointment itself (October 2026) is newer than the model's training data, so it could not know the date or the other details.
- **With the article attached**, the model answered all five questions correctly (5/5). Providing the source puts the relevant facts into the context window, including facts that are newer than the training data, so the model extracts the answers instead of relying on its recollection. It even respected the wording "countries including" and did not claim the list was complete.
- **Contrast with step 4:** the small base model SmolLM2-135M confidently invented Nobel Prize winners, whereas this large post-trained assistant admits what it does not know. Admitting uncertainty is learned behaviour from post-training, not something a model does automatically.
- **Business relevance:** for questions about recent or company-specific facts (e.g. a supplier's history, a new annual report), the source document should be provided or retrieved rather than relying on the model's memory.

---

## 6.2 "Who created you?"

| Model | Answer | Documentation (link) | Correct? |
|---|---|---|---|
| HuggingFaceTB/SmolLM2-135M-Instruct (SLM Testing, Chat mode) | "I am an AI language model, my knowledge comes from a combination of data training and programming. My development was led by researchers and engineers who designed and trained me to understand and generate human-like text. I don't have a single creator but rather the collective efforts of many individuals in the field of artificial intelligence. How can I assist you today?" | Model card: developed by Hugging Face (repository HuggingFaceTB, "Hugging Face Smol Models Research"); SmolLM2 paper arXiv 2502.02737, published 4 Feb 2025 – https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct | ⚠️ Not wrong, but vague: does not name Hugging Face |
| Gemini 4 Hydrogen (Google AI Studio) | "I am Gemini 4 Hydrogen, a large language model built by Google." | Google DeepMind model card – https://deepmind.google/models/model-cards/gemini-4-hydrogen/ ; Google blog "Introducing Gemini 4 Hydrogen" (November 2026) | ✅ Correct |

Observation:
- A model has no built-in knowledge of who created it: its answer to "Who created you?" is also just learned text. Gemini was taught during post-training (and possibly via a system prompt) to introduce itself correctly, so its answer matches the documentation.
- SmolLM2-135M-Instruct has apparently not learned its own identity. Instead of naming Hugging Face, it falls back on a generic, plausible-sounding phrase.
- For the same reason, models can also misidentify themselves (for example claiming to be ChatGPT), because such dialogues appear very often in internet training data. A model's statement about itself should therefore always be checked against the official documentation.

---

## 6.3 Retailer calculation

**Prompt:** A retailer buys 1,247 units at €38.75 each. It sells 83% of them, rounded down to whole units, at €64.90 each with a 12% discount. Customers return 7% of the sold units, rounded down, for full refunds; those units cannot be resold. Unsold units sell for €21.40 each. Shipping costs €2.85 per unit originally bought, and fixed costs are €6,730. What is the final profit? Round only the final amount to two decimals.

**Reference solution (computed with code):**

| Item | Calculation | Amount |
|---|---|---|
| Purchase cost | 1,247 × €38.75 | €48,321.25 |
| Units sold | ⌊0.83 × 1,247⌋ = ⌊1,035.01⌋ | 1,035 |
| Price after discount | €64.90 × 0.88 | €57.112 |
| Units returned | ⌊0.07 × 1,035⌋ = ⌊72.45⌋ | 72 |
| Units kept by customers | 1,035 − 72 | 963 |
| Revenue from kept units | 963 × €57.112 | €54,998.856 |
| Unsold units | 1,247 − 1,035 | 212 |
| Revenue from unsold units | 212 × €21.40 | €4,536.80 |
| Shipping | 1,247 × €2.85 | €3,553.95 |
| Fixed costs | | €6,730.00 |
| **Profit** | 54,998.856 + 4,536.80 − 48,321.25 − 3,553.95 − 6,730 | **€930.46** |

Setup: Google AI Studio, temporary chat, a new chat for every run. All tools (code execution, grounding with Google Search, URL context, function calling, structured outputs) switched OFF, so the model had to calculate without tools.

Run settings (Gemini 4 Hydrogen, thinking level High, all tools off):

![AI Studio run settings](step6_screenshots/6-3_ai_studio_settings_run1.png)

| Run | Model | Thinking level | Request | Final answer | Correct? |
|---|---|---|---|---|---|
| 1 | Gemini 4 Hydrogen (gemini-4-hydrogen) | High | Give only the final answer | €930.46 | ✅ |
| 2 | Gemini 4 Hydrogen (gemini-4-hydrogen) | High | Show the calculation before answering | €930.46 | ✅ (all intermediate steps correct) |
| 3 | Gemini 4 Hydrogen (gemini-4-hydrogen) | Low | Give only the final answer | €930.46 | ✅ |
| 4 | Gemini 4 Hydrogen (gemini-4-hydrogen) | Low | Show the calculation before answering | €930.46 | ✅ (all intermediate steps correct) |

**Run 1 (High, final answer only):**
> €930.46

**Run 2 (High, show calculation):**
> 1. Units sold, returned and unsold – Units bought: 1,247 · Initially sold units (83%, rounded down): ⌊1,247 × 0.83⌋ = ⌊1,035.01⌋ = 1,035 units · Returned units (7% of sold units, rounded down): ⌊1,035 × 0.07⌋ = ⌊72.45⌋ = 72 units · Net units kept by customers: 1,035 − 72 = 963 units · Unsold units: 1,247 − 1,035 = 212 units
> 2. Revenue – Discounted selling price: €64.90 × (1 − 0.12) = €64.90 × 0.88 = €57.112 per unit · Initial sales revenue: 1,035 × €57.112 = €59,110.92 · Less refunds: 72 × €57.112 = €4,112.064 · Net sales revenue: €59,110.92 − €4,112.064 = €54,998.856 · Revenue from unsold units: 212 × €21.40 = €4,536.80 · Total revenue: €54,998.856 + €4,536.80 = €59,535.656
> 3. Costs – Purchase cost: 1,247 × €38.75 = €48,321.25 · Shipping cost: 1,247 × €2.85 = €3,553.95 · Fixed costs: €6,730.00 · Total costs: €48,321.25 + €3,553.95 + €6,730.00 = €58,605.20
> 4. Final profit – Profit: €59,535.656 − €58,605.20 = €930.456. Rounded to two decimal places, the final profit is €930.46.

**Run 3 (thinking level Low, final answer only):**
> €930.46

**Run 4 (thinking level Low, show calculation):**
> 1. Units sold and returned – Units sold: 1,247 × 0.83 = 1,035.01 → 1,035 units (rounded down) · Returned units: 1,035 × 0.07 = 72.45 → 72 units (rounded down) · Net units sold: 1,035 − 72 = 963 units · Unsold units: 1,247 − 1,035 = 212 units
> 2. Revenue – Discounted selling price: €64.90 × (1 − 0.12) = €57.112 · Revenue from net sold units: 963 × €57.112 = €54,998.856 · Revenue from unsold units: 212 × €21.40 = €4,536.80 · Total revenue: €54,998.856 + €4,536.80 = €59,535.656
> 3. Costs – Purchase cost: 1,247 × €38.75 = €48,321.25 · Shipping cost: 1,247 × €2.85 = €3,553.95 · Fixed costs: €6,730.00 · Total costs: €48,321.25 + €3,553.95 + €6,730.00 = €58,605.20
> 4. Final profit – Profit: €59,535.656 − €58,605.20 = €930.456. Rounded to two decimal places, the final profit is €930.46.

Observation:
- **Accuracy:** All four runs gave the correct result (€930.46), and the shown calculations match the reference solution step by step, including the two "rounded down" steps (1,035 sold, 72 returned) and the rule that returned units cannot be resold. In this test there was **no difference in accuracy** between thinking level High and Low, or between "final answer only" and "show the calculation".
- **Outputs:** The two runs with calculations differ only in presentation: with high thinking, the model first computed revenue on all 1,035 sold units and then subtracted the refunds; with thinking level Low, it multiplied the 963 kept units directly. Both paths are correct and lead to the same result.
- **Why "show the calculation" still matters:** the explanation makes the result verifiable. A bare "€930.46" can only be trusted if it is checked independently; with the steps shown, each intermediate value can be checked.
- **Limits of this test:** "Low" was used as the non-thinking setting; at this level the model still reasons a little, so it is not a completely non-thinking model. In addition, each setting was run only once, and a modern model handles a multi-step problem of this size reliably even with little thinking. Thinking (and writing out intermediate steps) tends to matter more for longer or trickier problems and for smaller models, where a model that must produce the final number immediately has no room for intermediate steps.
- **The calculation was not executed:** even the step-by-step calculation is generated text, not executed arithmetic. It was correct here, but this was only confirmed by checking it against a reference solution computed with code.

---

## 6.4 Simple tasks: without vs. with executed code

Reference: 9.9 is larger than 9.11 · "strawberry" has 3 r's · every third character of "Ubiquitous", starting with the first: **Uqts**

Setup: Google AI Studio, Gemini 4 Hydrogen (gemini-4-hydrogen), thinking level Low, a new chat for each run.
- Run A (without code): all tools off. Prompt: "Answer directly, without using code: 1. Which decimal is larger, 9.11 or 9.9? 2. How many r's are in "strawberry"? 3. Extract every third character of "Ubiquitous", starting with the first."
- Run B (with code): Code execution switched ON. Same questions, starting with "Use code execution to answer:".

| Task | Answer without code (Run A) | Correct? | Answer with executed code (Run B) | Correct? |
|---|---|---|---|---|
| Which decimal is larger, 9.11 or 9.9? | "9.9 is larger (since 9.9 is equal to 9.90, and 9.90 > 9.11)." | ✅ | Code output "1: 9.9" → "9.9 is larger than 9.11." | ✅ |
| How many r's are in "strawberry"? | "There are 3 r's in "strawberry"." | ✅ | Code output "2: 3" → "There are 3 r's in "strawberry"." | ✅ |
| Every third character of "Ubiquitous", starting with the first | "Uqts" | ✅ | Code output "3: Uqts" → "Every third character of "Ubiquitous", starting with the first, is Uqts." | ✅ |

Side note (first attempt at Run B): the prompt asked for code execution, but the Code execution tool was still switched off. The model answered: "I do not have access to a code execution tool in this environment, so I cannot run code directly. However, here are the answers to your questions:" and then gave the correct answers (9.9; 3, marking the r's in "strawberry"; "Uqts" from indices 0, 3, 6, 9). It did not pretend to have run code.

Run A (without code):

![Run A without code](step6_screenshots/6-4_run_A_without_code.png)

First attempt at Run B (tool still off):

![Run B first attempt, code execution off](step6_screenshots/6-4_run_B_first_attempt_tool_off.png)

In Run B the response contained an "Executable code" block and a "Code execution result" block with the output:
```
1: 9.9
2: 3
3: Uqts
```
Run B (code execution on): executed code and result:

![Run B executable code](step6_screenshots/6-4_run_B_with_code_executable_code.png)

![Run B code execution result and answer](step6_screenshots/6-4_run_B_with_code_result.png)

Observation:
- **Accuracy:** In this test, Gemini 4 Hydrogen answered all three questions correctly both without code (Run A) and with executed code (Run B). These tasks were known weak spots of earlier language models: they compared "9.11" and "9.9" like version numbers or counted letters incorrectly, because a model sees **tokens** (pieces of words or numbers), not individual characters or digits. Current models solve them, probably also because such well-known examples have been addressed in training, but without code the answer is still predicted text.
- **What changes with code:** In Run B the model wrote a small program and the result came from actually **executing** it (`1: 9.9`, `2: 3`, `3: Uqts`). Counting, comparing and extracting characters are then done by explicit operations, not by predicting likely text. This makes the result verifiable and reliable, which matters most when the task is longer or the numbers are less familiar (e.g. checking invoice totals).
- **Tool use must be enabled:** In the first attempt at Run B, the code execution tool was switched off. The model then said it could not run code and answered from its own knowledge instead of pretending to have executed code. Asking for code in the prompt is not enough; the tool has to be available.
- **Business relevance:** For calculations or data checks (invoice totals, reconciliations), executed code should be used instead of trusting a fluent explanation, because only executed code actually performs the arithmetic.
