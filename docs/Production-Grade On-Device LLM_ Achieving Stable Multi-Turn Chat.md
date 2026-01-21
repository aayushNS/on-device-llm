# Production-Grade On-Device LLM: Achieving Stable Multi-Turn Chat

## 1\. Immediate Fix – Adjust n\_batch and n\_ctx Parameters

The error LlamaException: Prompt tokens \> batch tokens indicates that the prompt (conversation history \+ new query) has more tokens than the model’s batch processing limit. To fix this, **increase the n\_batch parameter to match or exceed the context size**. In practice, setting n\_batch \= n\_ctx is a simple solution[\[1\]](https://github.com/guidance-ai/guidance/issues/435#:~:text=GGML_ASSERT%3A%20%2Ftmp%2Fpip,n_batch). For example, if using a 2048-token context window, initialize the model with:

contextParams.nCtx \= 2048;              // context window   
contextParams.nBatch \= contextParams.nCtx;  // batch size matches context

This ensures the model can process the entire prompt in one go without chunking. By default, many llama.cpp bindings use a small n\_batch (e.g. 512\) which causes an assertion when the prompt grows large[\[1\]](https://github.com/guidance-ai/guidance/issues/435#:~:text=GGML_ASSERT%3A%20%2Ftmp%2Fpip,n_batch). Increasing it removes the error. Also confirm n\_ctx is set to the desired context length supported by the model (e.g. 2048 or 4096 tokens) – the model will not accept prompts longer than this. In summary, **use a larger batch size equal to the context window** so that multi-turn prompts won’t overflow the batch limit.

## 2\. Long-Term Context Management – Sliding Window (FIFO) Memory

Since the context window is finite, a **“sliding window” memory strategy** is needed to handle long conversations. This means maintaining a **FIFO buffer** of messages and discarding the oldest ones once the context limit is approached[\[2\]](https://devblogs.microsoft.com/surface-duo/android-openai-chatgpt-16/#:~:text=%E2%80%9CSliding%20window%E2%80%9D%20is%20just%20a,as%20a%20long%20conversation%20thread)[\[3\]](https://medium.com/@omark.k.aly/context-management-and-memory-systems-building-ai-that-remembers-f4c8a7abe882#:~:text=FIFO%20removes%20the%20oldest%20messages,recent%20context%20is%20most%20important). Recent messages are kept in context while older interactions are “forgotten” (from the model’s perspective) to make room for new ones.

**Implementation logic (Dart/Flutter pseudocode):**

int maxContextTokens \= 2048;  // e.g., model context length  
int reserveForResponse \= 256; // reserve tokens for the model's answer  
List\<ChatMessage\> conversation \= \[\];  // FIFO queue of messages (includes system prompt as first entry)

// Function to add a new user message and ensure context limit  
void addUserMessage(String userText) {  
  // 1\. Add the new user message to history  
  conversation.add(ChatMessage(role: ChatRole.user, text: userText));

  // 2\. Calculate total tokens used by conversation  
  int totalTokens \= countTokensInConversation(conversation);

  // 3\. If exceeding context window (with some margin for response), drop oldest turns  
  while (totalTokens \+ reserveForResponse \> maxContextTokens && conversation.length \> 1\) {  
    // Preserve system prompt if present at index 0  
    if (conversation.first.role \== ChatRole.system) {  
      conversation.removeAt(1); // remove the oldest \*user/assistant\* turn  
    } else {  
      conversation.removeAt(0);  
    }  
    totalTokens \= countTokensInConversation(conversation);  
  }  
}

In the above pseudocode, countTokensInConversation should count tokens of all messages (you can use the model’s tokenizer or an estimate). The system prompt (if any) is always kept at the start. This way, as the conversation grows, the oldest user-assistant pair is removed once the token limit is reached, making room for new exchanges. The **sliding window** ensures the model always sees the most recent dialogue (which is usually most relevant) within its context limit[\[2\]](https://devblogs.microsoft.com/surface-duo/android-openai-chatgpt-16/#:~:text=%E2%80%9CSliding%20window%E2%80%9D%20is%20just%20a,as%20a%20long%20conversation%20thread).

*Example:* If the conversation history plus new question would be 2200 tokens (exceeding a 2048 limit), the code would drop the earliest messages until the token count falls under \~1792 tokens (2048−256 reserved for reply). This FIFO truncation maintains a moving window of context. Keep the window logic simple: **append new messages, then trim from the start** until the token count is within limits.

## 3\. Hardware Constraints – Maximum Safe Context Window on 8GB RAM

On a device with **8 GB RAM and a \~1 GB quantized model**, it’s important to choose a context size that leaves room for the OS and app. Each increase in context length significantly boosts memory usage (for storing attention keys/values) and slows down inference (more tokens to attend to). As a rule, **doubling the context can *quadruple* memory usage and computational cost for attention**[\[4\]](https://www.reddit.com/r/LocalLLaMA/comments/18mvfsu/does_increasing_context_length_require_more/#:~:text=Yes%20it%20will%20use%20more,up%20a%20lot%20of%20memory).

In practice, a **2048-token context window is a safe choice for 8 GB RAM**. With a 7B model quantized to \~1 GB, a 2048 context might use around \~1 GB of memory for the model’s KV cache[\[4\]](https://www.reddit.com/r/LocalLLaMA/comments/18mvfsu/does_increasing_context_length_require_more/#:~:text=Yes%20it%20will%20use%20more,up%20a%20lot%20of%20memory). This totals roughly \~2 GB (model \+ cache), leaving plenty of headroom for the OS, Flutter runtime, and other overhead. Using a 4096-token context is possible but will roughly double the memory for the context state (e.g. \~2 GB just for KV cache). Combined with the model, that could be \~3 GB or more in use. While 8 GB can technically handle a 4096 context model, it **reduces the safety margin**. In a constrained environment (like an Android tablet), 4096 tokens might approach memory limits or cause the OS to kill the app if it runs low on free RAM. It will also be slower per token, since the model must compute attention over twice as many tokens.

**Recommendation:** Start with 2048 tokens for stable performance. This leaves ample RAM for the system and avoids potential OOM issues. Only use 4096 tokens if the model absolutely requires it and after testing memory usage. In summary, **2048 tokens is the safer maximum on 8 GB devices**, whereas 4096 should be used with caution (only if memory usage is optimized and the OS still has breathing room).

## 4\. Production Stability – Strategies for Long-Running Chat Sessions

To keep the on-device chat **stable and responsive over hours of conversation**, consider these production-grade strategies:

* **Prompt Prefix Caching / KV Cache Reuse:** Avoid re-processing the static system prompt or long unchanged history on every query. Llama.cpp can **reuse the KV cache for the portion of the prompt that hasn’t changed** between calls[\[5\]](https://github.com/ggml-org/llama.cpp/discussions/8947#:~:text=Yes%2C%20it%20will%20cache%20both,still%20reuse%20the%20system%20prompt)[\[6\]](https://www.reddit.com/r/LocalLLaMA/comments/1ltze9d/do_you_use_prompt_caching_to_save_chat_history_in/#:~:text=With%20typical%20LLM%20APIs%20,message%20or%20the%20system%20message). In a persistent session, the model retains the encoded state of the prompt so far, and only new user input tokens are processed. Ensure that the llama.cpp binding is configured to reuse the cache (e.g. cache\_prompt enabled if available). This way, the heavy system prompt and earlier conversation tokens don’t get recomputed each turn – the model “remembers” them in its internal state. This speeds up responses and reduces repeated work. (For example, if the system prompt and initial chat are cached, editing or appending a new user message only incurs computation for that new segment[\[6\]](https://www.reddit.com/r/LocalLLaMA/comments/1ltze9d/do_you_use_prompt_caching_to_save_chat_history_in/#:~:text=With%20typical%20LLM%20APIs%20,message%20or%20the%20system%20message).) Keep the same LlamaParent instance for the session so that the cache isn’t reset.

* **Sliding Window & Truncation:** As implemented in section 2, continue using a sliding window to cap the context size. This prevents the context from ever overflowing the model’s limit. It also helps keep generation speed consistent – if the conversation were allowed to grow near the max context all the time, each token generation would slow down (since the model attends over a large context). By capping context, older content is dropped which bounds the work the model must do. In UI, you can still display the full history, but feed the model only the recent window. This **FIFO truncation** is simple and ensures the session can go on indefinitely, at the cost of the model not “seeing” very old turns[\[3\]](https://medium.com/@omark.k.aly/context-management-and-memory-systems-building-ai-that-remembers-f4c8a7abe882#:~:text=FIFO%20removes%20the%20oldest%20messages,recent%20context%20is%20most%20important).

* **Summarizing Old History:** To mitigate the loss of earlier context, implement periodic **summarization of older messages**. For example, once the conversation exceeds a certain number of turns or tokens, take the oldest part of the dialogue and run it through a smaller summarization model (or the same model) to compress it. The summary can then be inserted into the context (e.g. as a system or assistant message) in place of the full detailed history, which you then remove. This gives the model a concise memory of prior topics while freeing up context space[\[7\]](https://medium.com/@omark.k.aly/context-management-and-memory-systems-building-ai-that-remembers-f4c8a7abe882#:~:text=Best%20for%3A%20Long%20conversations%2C%20document,analysis%2C%20meeting%20assistants)[\[8\]](https://www.reddit.com/r/LocalLLaMA/comments/1ltze9d/do_you_use_prompt_caching_to_save_chat_history_in/#:~:text=Current%20chat%20you%20have%20to,oneshot%20answering%20machine%20without%20memory). The summary should preserve key facts or decisions from earlier in the chat. By using summaries, the app **retains long-term continuity** (“remembering” important past points) without exceeding the context window. Be mindful to do this sparingly and ensure the summary is accurate, as it replaces the exact history (some information loss can occur[\[9\]](https://medium.com/@omark.k.aly/context-management-and-memory-systems-building-ai-that-remembers-f4c8a7abe882#:~:text=)).

* **Manage the KV Cache and Session Lifecycle:** Over very long sessions, it may be wise to occasionally **reset or trim the model’s internal state** to avoid any potential degradation or memory buildup. While the sliding window prevents the context from growing beyond the limit, the *internal* KV cache in llama.cpp will naturally drop oldest tokens as new ones are added (if you reuse it) or be reset when starting fresh with a new prompt. If using the cache-reuse approach, ensure that when the context has slid forward sufficiently (e.g. after dropping a large chunk of old tokens), you handle the KV cache accordingly. One approach is to deliberately start a *fresh session* with a summary of the conversation so far, which clears the old state and begins anew with a condensed context. This frees any latent memory from pruned tokens and can improve generation coherence over very long runs. In essence, **occasionally “compress and refresh” the session state**: incorporate summaries and reset the model’s context, so it doesn’t carry an overly lengthy history in memory forever. This avoids any subtle issues from extremely long-running contexts (like potential repetitive loops or higher latency).

* **Other Performance Tips:** Continue using **streaming token output** (which you have enabled) to update the UI in real-time. This gives a ChatGPT-like responsiveness, as partial answers appear without waiting for the full completion. Make sure the model is loaded with an appropriate number of threads for your device (CPU multithreading) so that generation is fast – the llama.cpp backend can be initialized with a thread count (n\_threads) equal to the number of CPU cores for optimum throughput. Also, keep an eye on **model quantization and size**: a smaller quantized model not only loads faster but also leaves more headroom for longer contexts. Since you’re already using a Q4 \<1 GB model, that’s good for performance. Finally, handle errors gracefully: if the model or library throws an exception (e.g. out-of-memory or any LlamaException), catch it and consider notifying the user or resetting the session. Robust error handling will ensure the app doesn’t outright crash during long interactions.

By combining these strategies – **proper parameter tuning (n\_batch/n\_ctx)**, a **sliding context window**, **memory-safe context size**, and **prompt/cache optimization techniques** – the Flutter app can support hours-long back-and-forth conversations with ChatGPT-like stability. The model will maintain recent context and important summaries of older context, all while staying within device memory limits and providing responsive answers. Each of these measures contributes to a production-grade, stable on-device LLM experience.

**Sources:** The solution is informed by llama.cpp usage guidelines and community best practices for managing LLM context and memory. Relevant references include user reports of fixing batch size errors[\[1\]](https://github.com/guidance-ai/guidance/issues/435#:~:text=GGML_ASSERT%3A%20%2Ftmp%2Fpip,n_batch), descriptions of FIFO/sliding window chat memory[\[2\]](https://devblogs.microsoft.com/surface-duo/android-openai-chatgpt-16/#:~:text=%E2%80%9CSliding%20window%E2%80%9D%20is%20just%20a,as%20a%20long%20conversation%20thread)[\[3\]](https://medium.com/@omark.k.aly/context-management-and-memory-systems-building-ai-that-remembers-f4c8a7abe882#:~:text=FIFO%20removes%20the%20oldest%20messages,recent%20context%20is%20most%20important), guidance on context length vs. memory trade-offs[\[4\]](https://www.reddit.com/r/LocalLLaMA/comments/18mvfsu/does_increasing_context_length_require_more/#:~:text=Yes%20it%20will%20use%20more,up%20a%20lot%20of%20memory), and strategies like prompt caching and conversation summarization for long-term sessions[\[5\]](https://github.com/ggml-org/llama.cpp/discussions/8947#:~:text=Yes%2C%20it%20will%20cache%20both,still%20reuse%20the%20system%20prompt)[\[6\]](https://www.reddit.com/r/LocalLLaMA/comments/1ltze9d/do_you_use_prompt_caching_to_save_chat_history_in/#:~:text=With%20typical%20LLM%20APIs%20,message%20or%20the%20system%20message)[\[7\]](https://medium.com/@omark.k.aly/context-management-and-memory-systems-building-ai-that-remembers-f4c8a7abe882#:~:text=Best%20for%3A%20Long%20conversations%2C%20document,analysis%2C%20meeting%20assistants). These techniques have been recommended to ensure on-device models remain efficient and crash-free during extended chats.

---

[\[1\]](https://github.com/guidance-ai/guidance/issues/435#:~:text=GGML_ASSERT%3A%20%2Ftmp%2Fpip,n_batch) \[BUG\] Cannot run llama.cpp with more than 512 tokens · Issue \#435 · guidance-ai/guidance · GitHub

[https://github.com/guidance-ai/guidance/issues/435](https://github.com/guidance-ai/guidance/issues/435)

[\[2\]](https://devblogs.microsoft.com/surface-duo/android-openai-chatgpt-16/#:~:text=%E2%80%9CSliding%20window%E2%80%9D%20is%20just%20a,as%20a%20long%20conversation%20thread) Infinite chat using a sliding window \- Surface Duo Blog

[https://devblogs.microsoft.com/surface-duo/android-openai-chatgpt-16/](https://devblogs.microsoft.com/surface-duo/android-openai-chatgpt-16/)

[\[3\]](https://medium.com/@omark.k.aly/context-management-and-memory-systems-building-ai-that-remembers-f4c8a7abe882#:~:text=FIFO%20removes%20the%20oldest%20messages,recent%20context%20is%20most%20important) [\[7\]](https://medium.com/@omark.k.aly/context-management-and-memory-systems-building-ai-that-remembers-f4c8a7abe882#:~:text=Best%20for%3A%20Long%20conversations%2C%20document,analysis%2C%20meeting%20assistants) [\[9\]](https://medium.com/@omark.k.aly/context-management-and-memory-systems-building-ai-that-remembers-f4c8a7abe882#:~:text=) Context Management and Memory Systems: Building AI That Remembers | by Omar Aly | Nov, 2025 | Medium

[https://medium.com/@omark.k.aly/context-management-and-memory-systems-building-ai-that-remembers-f4c8a7abe882](https://medium.com/@omark.k.aly/context-management-and-memory-systems-building-ai-that-remembers-f4c8a7abe882)

[\[4\]](https://www.reddit.com/r/LocalLLaMA/comments/18mvfsu/does_increasing_context_length_require_more/#:~:text=Yes%20it%20will%20use%20more,up%20a%20lot%20of%20memory) Does increasing context length require more memory, or does it just slow down processing? : r/LocalLLaMA

[https://www.reddit.com/r/LocalLLaMA/comments/18mvfsu/does\_increasing\_context\_length\_require\_more/](https://www.reddit.com/r/LocalLLaMA/comments/18mvfsu/does_increasing_context_length_require_more/)

[\[5\]](https://github.com/ggml-org/llama.cpp/discussions/8947#:~:text=Yes%2C%20it%20will%20cache%20both,still%20reuse%20the%20system%20prompt) How to cache system prompt? · ggml-org llama.cpp · Discussion \#8947 · GitHub

[https://github.com/ggml-org/llama.cpp/discussions/8947](https://github.com/ggml-org/llama.cpp/discussions/8947)

[\[6\]](https://www.reddit.com/r/LocalLLaMA/comments/1ltze9d/do_you_use_prompt_caching_to_save_chat_history_in/#:~:text=With%20typical%20LLM%20APIs%20,message%20or%20the%20system%20message) [\[8\]](https://www.reddit.com/r/LocalLLaMA/comments/1ltze9d/do_you_use_prompt_caching_to_save_chat_history_in/#:~:text=Current%20chat%20you%20have%20to,oneshot%20answering%20machine%20without%20memory) Do you use prompt caching to save chat history in your LLM apps? : r/LocalLLaMA

[https://www.reddit.com/r/LocalLLaMA/comments/1ltze9d/do\_you\_use\_prompt\_caching\_to\_save\_chat\_history\_in/](https://www.reddit.com/r/LocalLLaMA/comments/1ltze9d/do_you_use_prompt_caching_to_save_chat_history_in/)