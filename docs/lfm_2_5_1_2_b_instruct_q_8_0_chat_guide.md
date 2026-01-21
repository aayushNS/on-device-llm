# LFM2.5‑1.2B‑Instruct‑Q8_0 (GGUF) — Chat & Deployment Guide

This document consolidates answers to the following:
1. Exact chat template (including BOS/EOS) and recommended stop sequences for multi‑turn chat.
2. Safe `max_new_tokens` range for 2048‑token context on CPU.
3. A concise, deterministic summarization strategy for 2K context.

---

## 1. Chat Template (Including BOS/EOS)

LFM2.5‑1.2B‑Instruct uses a **ChatML‑like template** (llama‑style) with explicit role delimiters.

### Canonical Template

```
<|startoftext|>
<|im_start|>system
{system instructions}
<|im_end|>
<|im_start|>user
{user message}
<|im_end|>
<|im_start|>assistant
{assistant reply (generated)}
<|im_end|>
```

### Multi‑Turn Extension
Append additional turns using the same pattern:

```
<|im_start|>user
{next user message}
<|im_end|>
<|im_start|>assistant
{assistant reply}
<|im_end|>
```

### Notes
- `<|startoftext|>` acts as the **BOS (begin‑of‑sequence)** token.
- `<|im_end|>` functions as both a **role terminator** and effective **EOS** marker during generation.

---

## 2. Recommended Stop Sequences

When decoding (llama.cpp, Ollama, or compatible runtimes), use:

```
<|im_end|>
<|im_start|>
```

**Why:**
- Prevents the model from emitting additional role headers.
- Ensures generation stops cleanly at the end of the assistant turn.

These should be supplied as runtime `stop` parameters.

---

## 3. Tokenizer IDs (How to Obtain Exact Values)

Exact token IDs depend on the tokenizer implementation bundled with the GGUF.

To retrieve **authoritative IDs**, run:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("LiquidAI/LFM2.5-1.2B-Instruct")
print(tok.convert_tokens_to_ids([
    "<|startoftext|>",
    "<|im_start|>",
    "<|im_end|>"
]))
```

### Typical (Approximate) Behavior
| Token | Role |
|------|-----|
| `<|startoftext|>` | BOS (start of conversation) |
| `<|im_start|>` | Role start marker |
| `<|im_end|>` | Role end / EOS |

> Always prefer programmatic lookup for production systems.

---

## 4. Safe `max_new_tokens` for 2048‑Token Context (CPU)

Although LFM2.5 supports much larger contexts, **for a 2K context budget on CPU**:

### Recommended Range

- **Safe `max_new_tokens`:** `1024 – 1536`

### Rationale
- Leaves room for system prompts and prior chat turns.
- Avoids frequent truncation when multi‑turn history accumulates.
- Provides stable latency on CPU.

### Practical Rule

```
max_new_tokens ≈ context_limit − (current_context_tokens + safety_margin)
```

A safety margin of **200–300 tokens** is recommended.

---

## 5. Deterministic Summarization Strategy (2K Context)

Use summarization to compress older turns once context exceeds ~70–75% of the limit.

### Goals
- Preserve **entities, tasks, constraints, and instructions**.
- Remove conversational filler.
- Produce a summary ≤ **N tokens**.

### Concise Summarization Prompt

```
Summarize the previous conversation history.

Rules:
- Preserve all entities, names, tasks, decisions, and constraints.
- Preserve system and user instructions verbatim when possible.
- Remove chit‑chat, repetition, and stylistic text.
- Output concise bullet points only.
- Keep the total length under N tokens.
- If information is missing or unclear, write "Not specified".
```

### Example Output

```
- User is building a CPU‑only chat system using LFM2.5‑1.2B‑Instruct.
- Required ChatML‑style prompt with <|im_start|>/<|im_end|> tokens.
- Context limit: 2048 tokens.
- Preference for deterministic, low‑temperature responses.
```

This summary can replace older turns while keeping recent exchanges verbatim.

---

## 6. Recommended Runtime Parameters (Quick Reference)

| Parameter | Value | Notes |
|---------|------|------|
| temperature | 0.1 – 0.2 | Deterministic behavior |
| top_p | 0.1 | Reduces entropy |
| top_k | 50 | Stable decoding |
| repeat_penalty | ~1.05 | Prevents loops |
| stop | `<|im_end|>`, `<|im_start|>` | Clean turn termination |

---

## 7. Minimal End‑to‑End Example

```
<|startoftext|>
<|im_start|>system
You are a concise, technical assistant.
<|im_end|>
<|im_start|>user
Explain how token budgeting works.
<|im_end|>
<|im_start|>assistant
```

Decode with stop tokens enabled and append future turns using the same structure.

---

**End of document.**

