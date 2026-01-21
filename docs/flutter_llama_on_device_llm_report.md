
# Production-Grade On-Device LLM in Flutter (llama.cpp)

## Overview

This document describes how to build a **stable, long-running, ChatGPT-like on-device LLM experience** in Flutter using `llama.cpp` via `llama_cpp_dart`, targeting **8GB RAM office tablets** with **GGUF Q4 models (~1GB)**.

It addresses:
1. Immediate crash fix (`Prompt tokens > batch tokens`)
2. Long-term context management (sliding window)
3. Hardware-aware context sizing
4. Production stability strategies

---

## 1. Immediate Fix: `Prompt tokens > batch tokens`

### Root Cause

This error occurs when the **total prompt token count exceeds `n_batch`**, even if it is still within `n_ctx`.

In `llama.cpp`, **prompt ingestion is processed in batches**, and if:

```
prompt_tokens > n_batch
```

the runtime throws:

```
LlamaException: Prompt tokens > batch tokens
```

### Required Fix

Set:

- `n_batch >= n_ctx`
- Preferably `n_batch == n_ctx`

### Recommended Configuration (Flutter)

```dart
final contextParams = ContextParams()
  ..nCtx = 2048
  ..nBatch = 2048
  ..nUbatch = 64
  ..nPredict = 256;
```

### Notes

- `n_batch` **does not affect output quality**
- Larger `n_batch` increases RAM usage during prompt ingestion
- This fix alone resolves your crash immediately

---

## 2. Long-Term Context Management (Sliding Window)

You **must not feed infinite history** to the model. Instead, use a **FIFO sliding window** over token count.

### Strategy

- Keep the **system prompt pinned**
- Append user/assistant turns
- Trim oldest turns once token limit is approached
- Reserve tokens for the model’s reply

### Dart Pseudocode

```dart
class SlidingWindowMemory {
  final int maxCtxTokens;
  final int responseReserve;
  final List<ChatMessage> buffer = [];

  SlidingWindowMemory({
    required this.maxCtxTokens,
    this.responseReserve = 256,
  });

  void add(ChatMessage message) {
    buffer.add(message);
    _trim();
  }

  void _trim() {
    while (_tokenCount() + responseReserve > maxCtxTokens) {
      // Preserve system prompt if present
      if (buffer.first.role == ChatRole.system) {
        buffer.removeAt(1);
      } else {
        buffer.removeAt(0);
      }
    }
  }

  int _tokenCount() {
    return buffer
        .map((m) => estimateTokens(m.text))
        .fold(0, (a, b) => a + b);
  }
}
```

### Key Rule

> **Never allow prompt_tokens + max_new_tokens > n_ctx**

---

## 3. Hardware Constraints (8GB RAM)

### Memory Breakdown

| Component | Approx RAM |
|---------|------------|
| OS + Services | 1–2 GB |
| Flutter App | ~1 GB |
| Q4 GGUF Model | ~1 GB |
| KV Cache (2048 ctx) | ~1 GB |
| **Total** | ~4–5 GB |

### Context Size Comparison

| Context | KV Cache | Safety |
|-------|---------|--------|
| 1024 | ~0.5 GB | Very Safe |
| 2048 | ~1.0 GB | **Recommended** |
| 4096 | ~2.0 GB | Risky |
| 8192 | ~4.0 GB | Unsafe |

### Recommendation

> **Use `n_ctx = 2048` for production stability on 8GB RAM**

4096 tokens will:
- Double KV memory
- Increase latency per token
- Increase OS kill risk

---

## 4. Production Stability Strategies

### 4.1 Cache the System Prompt

Keep a **single Llama context alive** and reuse it.

- Do NOT reload the model per message
- Do NOT rebuild the system prompt each turn

This enables **KV cache reuse**, which:
- Reduces latency
- Prevents memory churn

---

### 4.2 Summarize Old History

When trimming important context:

1. Ask the model to summarize old turns
2. Replace them with a compact system message

Example:

```text
System summary:
User prefers concise answers.
Conversation topic: Flutter + on-device LLMs.
Key decision: Context limited to 2048 tokens.
```

This preserves long-term memory **without exceeding context**.

---

### 4.3 KV Cache Hygiene

Best practices:

- Keep one long-lived session
- Periodically reset context after summarization
- Avoid unbounded sessions lasting days

If needed:

```cpp
llama_kv_cache_clear(ctx);
```

Use sparingly.

---

### 4.4 Streaming Safety (Your Case)

You already handle this correctly:

- Token-by-token streaming
- Role-token detection stop
- Early termination on malformed output

**Keep this logic.**

---

## Final Recommended Configuration

```dart
nCtx     = 2048
nBatch   = 2048
nPredict = 256
nUbatch  = 64
temp     = 0.6
topK     = 40
topP     = 0.9
```

---

## Summary

✅ Immediate crash fixed by aligning `n_batch` with `n_ctx`  
✅ Sliding window prevents context overflow  
✅ 2048 tokens is the safe sweet spot for 8GB RAM  
✅ KV cache reuse + summarization ensures long sessions  

This architecture **scales indefinitely in time** while remaining stable in memory.

---

**Status:** Production-safe  
**Target:** Office tablets (8GB RAM)  
**Inference:** CPU-only GGUF Q4  

