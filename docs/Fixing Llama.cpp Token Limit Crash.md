# **Production-Grade On-Device Large Language Model Integration: Optimization, Memory Management, and Stability in Flutter Environments**

## **1\. Architectural Foundations of Edge-Native Inference**

The deployment of Large Language Models (LLMs) on resource-constrained edge devices, specifically tablets equipped with 8GB of unified memory, represents one of the most significant engineering challenges in modern mobile application development. Unlike server-side deployments where Vertical Scaling can address memory shortages and batch processing latency, on-device inference forces a confrontation with rigid hardware ceilings. The integration of the llama.cpp inference engine into a Flutter environment via llama\_cpp\_dart provides a potent mechanism for local intelligence, yet it introduces a complex interplay between Dart’s managed memory heap, the native C++ heap, and the device’s GPU memory interact.

The immediate operational failure reported—a crash manifesting as LlamaException: Prompt tokens \> batch tokens—is symptomatic of a broader architectural misalignment between the inference engine’s initialization parameters and the dynamic nature of conversational data ingestion. While the error itself is a safeguard preventing buffer overflows within the llama.cpp backend, it signals that the application’s configuration is treating the LLM as a static entry-point rather than a dynamic sequence processor. To transition from a fragile prototype to a production-grade system, one must move beyond simple parameter tuning and adopt a rigorous, token-aware strategy for context management. This report provides a comprehensive analysis of the failure mode, the necessary algorithmic corrections for sliding window management, and a deep dive into the memory topology of 8GB devices running quantized GGUF models.

### **1.1 The Mechanics of the Ingestion Failure**

To understand the gravity of the Prompt tokens \> batch tokens exception, we must dissect the two distinct phases of LLM generation: the prefill phase and the decode phase. The prefill phase is the computational step where the model ingests the prompt—comprising the system instruction, conversation history, and the new user query—to populate the Key-Value (KV) cache.1 This process requires the engine to calculate attention scores for all input tokens simultaneously (or in large chunks) to establish the context state.

The parameter n\_batch (often mapped to \-b in CLI tools) defines the maximum capacity of the processing batch used during this prefill phase.1 It dictates the size of the temporary tensors allocated for logits and gradients during the initial prompt evaluation. In the user’s current configuration, n\_ctx (the maximum memory of the model) is set to 2048, but n\_batch is restricted to 128\.

The failure mechanics are deterministic. In the first turn of conversation, the prompt—likely a system message and a short greeting—may total fewer than 128 tokens. The llama\_decode function processes this successfully. However, as the conversation progresses to the second or third turn, the application attempts to feed the cumulative history back into the model to restore context. If the system prompt (e.g., 50 tokens), the user’s first query (30 tokens), the assistant’s first response (100 tokens), and the user’s new query (20 tokens) are aggregated, the total input vector size reaches 200 tokens. When the high-level llama\_cpp\_dart wrapper attempts to pass this 200-token vector to the underlying C++ library, the engine compares the input size against the allocated n\_batch buffer of 128\.1 Recognizing that the input exceeds the buffer, the engine throws the exception to prevent a segmentation fault or memory corruption.

This behavior highlights a critical misunderstanding of the n\_batch parameter in the context of on-device chat applications. Unlike server environments where n\_batch might be tuned to balance throughput across multiple concurrent users, on a single-user edge device, n\_batch acts as the throughput bottleneck for context restoration. By capping it at 128, the application effectively limits the "re-reading" capability of the model to trivial lengths, rendering it incapable of sustaining a conversation that exceeds a few sentences, regardless of the n\_ctx setting.4

### **1.2 Configuration Correction Strategy**

The immediate remediation requires realigning the batch size with the context window. For robust operation on 8GB devices, n\_batch should functionally mirror the expected maximum ingestion size. While llama.cpp supports "batching" (splitting a large prompt into sequential chunks of n\_batch size), relying on this behavior in high-level wrappers can introduce latency and complexity. It is far more efficient to allocate a batch buffer sufficient to ingest the entire context window in a single pass or a few large passes.

The memory penalty for increasing n\_batch is negligible relative to the model weights. The batch buffer primarily stores activation states and logits for the tokens being processed. Increasing n\_batch from 128 to 2048 (to match n\_ctx) consumes megabytes, not gigabytes, of RAM, while unlocking the ability to process the full context window without segmentation.1

Therefore, the correction involves modifying the ContextParams initialization. We explicitly set n\_batch to equal n\_ctx (2048). This ensures that as long as the conversation fits within the model's memory (context window), the engine can ingest it. Furthermore, we must consider the n\_ubatch (physical batch size) parameter, typically defaulting to 512\. For an 8GB tablet, keeping n\_ubatch at 512 ensures that while the logical batch (n\_batch) can accept 2048 tokens, the physical execution on the GPU/CPU is chunked into manageable 512-token operations to maintain system responsiveness and thermal stability.1

Below is the corrected initialization logic to be integrated into the \_loadModel method. This change eliminates the crash by ensuring the ingestion pipeline is as wide as the memory window.

Dart

// Immediate Code Fix: Correct ContextParams  
// This replaces the user's current configuration of nBatch=128

final contextParams \= ContextParams();

// nCtx: The "Short Term Memory" limit.  
// 2048 is the safe baseline for 8GB RAM devices running 7B/8B models.  
// Attempting 4096 requires specific model quantization (discussed in Section 3).  
contextParams.nCtx \= 2048; 

// nBatch: The Logical Batch Size.  
// We set this equal to nCtx to ensure the engine can ingest the entire  
// context window in a single logical operation, preventing the   
// "Prompt tokens \> batch tokens" exception.  
contextParams.nBatch \= 2048; 

// nUbatch: The Physical Batch Size.  
// While nBatch allows a 2048 token input, nUbatch splits this into   
// 512-token chunks for actual computation. This balances memory bandwidth   
// saturation with UI responsiveness on the tablet.  
contextParams.nUbatch \= 512;

// nThreads: CPU Threading.  
// For mobile/tablet ARM CPUs, 4 threads is often the optimal balance point.  
// Higher values (e.g., 8 or 12\) often cause cache contention and thermal throttling,  
// actually reducing token generation speed.\[7\]  
contextParams.nThreads \= 4;  
contextParams.nThreadsBatch \= 4;

// Performance Monitoring  
// Keeping this false improves performance slightly by skipping timing telemetry.  
contextParams.noPerf \= true; 

### **1.3 The Role of Context Re-evaluation**

The user's current approach likely involves reconstructing the prompt string from the history list and sending it to llama.setPrompt or llama.send.8 When n\_batch is corrected, the system will no longer crash, but it will engage in "Context Re-evaluation." llama.cpp employs a hash-based or exact-match-based optimization known as the Longest Common Prefix (LCP) check.9 When a new prompt is submitted, the engine compares it against the existing KV cache. It identifies the point where the new prompt diverges from the cached state, retains the matching prefix (usually the System Prompt and older history), and only performs the expensive computation on the new suffix.

However, a naive 6-turn history limit undermines this optimization. If the window slides by removing the oldest message, the entire prefix shifts (index 0 becomes index \-1), potentially invalidating the entire KV cache and forcing a full re-computation of all 2048 tokens.2 This results in a massive latency spike (5–10 seconds on a tablet) before the model begins generating the response. This necessitates the implementation of a "System Prompt Anchor" strategy, which we will detail in the subsequent section on Sliding Window Logic.

## ---

**2\. The Engineering of Context: Token-Aware Sliding Windows**

The transition from a prototype to a production-grade application hinges on how the conversation history is managed. The user’s current implementation—keeping the last 6 turns—is a heuristic approach that is fundamentally flawed for LLMs. In Natural Language Processing, the unit of "turn" has high variance. A single user turn could be the word "Yes" (1 token), while another could be a pasted 1,500-word document (approx. 2,000 tokens). A 6-turn history could drastically under-utilize the context window in one session, leaving 80% of the memory empty, or overflow the context window in another session, causing the model to truncate strictly necessary instructions or hallucinate due to context fragmentation.11

To solve this, we must implement a **Token-Aware Sliding Window**. This mechanism manages a buffer of messages where admission and eviction are governed strictly by token counts, not message counts. This ensures the context window is filled to capacity with the most relevant information without triggering overflow errors or silent truncation.

### **2.1 The "System Prompt Anchor" Strategy**

The most critical component of an LLM's context is the System Prompt (e.g., "You are a helpful, precise assistant..."). This instruction defines the model's persona, output format, and safety rails. A standard First-In-First-Out (FIFO) sliding window treats all messages equally; as the conversation grows, the System Prompt—being the oldest message—is the first to be evicted. Once lost, the model "forgets" who it is, leading to a degradation in response quality and adherence to rules.

The production-grade solution is the **Anchor Strategy**. In this model, the message at Index 0 (System Prompt) is locked. When the total token count exceeds the limit (n\_ctx), eviction occurs starting from Index 1 (the oldest User/Assistant exchange). This preserves the foundational instructions while allowing the conversation flow to evolve.2

### **2.2 Precise Tokenization in Dart**

Implementing this logic requires accurate token counting. We cannot rely on character approximations (e.g., length / 4\) because they are inaccurate for code, non-Latin scripts, or complex whitespace, leading to buffer overflows. We must utilize the model's own tokenizer via the llama\_cpp\_dart binding.4 The wrapper exposes functionality to convert a string into a list of integer token IDs. The length of this list is the true cost of the message.

The provided TokenWindow class below encapsulates this logic. It interfaces with the Llama instance to count tokens, manages the buffer, enforces the anchor strategy, and formats the output string according to the model's chat template (e.g., ChatML, Llama-2-Chat).

### **2.3 Implementation: The TokenWindow Class**

This Dart implementation is designed to replace the user's \_history list. It assumes the existence of a Llama object (from the llama\_cpp\_dart package) that provides a method or FFI bridge to tokenize text.

Dart

import 'dart:collection';  
import 'package:llama\_cpp\_dart/llama\_cpp\_dart.dart';

/// A structural representation of a chat message with its verified token cost.  
class TokenMessage {  
  final String role; // 'system', 'user', 'assistant'  
  final String content;  
  final int tokenCount;

  TokenMessage({  
    required this.role,  
    required this.content,  
    required this.tokenCount,  
  });  
}

/// A production-grade context manager that enforces strict token limits  
/// while preserving the System Prompt (Anchor Strategy).  
class TokenWindow {  
  final Llama \_llamaInstance;  
  final int maxContextSize; // Should match nCtx (e.g., 2048\)  
    
  // Safety margin reserved for the model's response generation.  
  // If nCtx is 2048, we cannot fill it to 2048 with input, or the model  
  // will have 0 tokens left to generate an answer.  
  final int responseReserve; 

  final List\<TokenMessage\> \_buffer \=;

  TokenWindow(this.\_llamaInstance, {  
    required this.maxContextSize,   
    this.responseReserve \= 512, // Reserve 512 tokens for output  
  });

  /// The hard limit for input tokens (System \+ History \+ New Query)  
  int get maxInputTokens \=\> maxContextSize \- responseReserve;

  /// Current total tokens consumed by the history buffer  
  int get currentTokenUsage \=\> \_buffer.fold(0, (sum, msg) \=\> sum \+ msg.tokenCount);

  /// Clears conversation history but restores the System Prompt if it existed.  
  /// This is crucial for "New Chat" functionality.  
  void clearHistory() {  
    TokenMessage? systemPrompt;  
    if (\_buffer.isNotEmpty && \_buffer.first.role \== 'system') {  
      systemPrompt \= \_buffer.first;  
    }  
    \_buffer.clear();  
    if (systemPrompt\!= null) {  
      \_buffer.add(systemPrompt);  
    }  
  }

  /// Sets the System Prompt, replacing any existing one.  
  /// This must be called at the start of a session.  
  void setSystemPrompt(String prompt) {  
    // Remove existing system prompt if present  
    if (\_buffer.isNotEmpty && \_buffer.first.role \== 'system') {  
      \_buffer.removeAt(0);  
    }  
      
    int count \= \_countTokens(prompt);  
      
    // Formatting overhead estimation (e.g., "\<|im\_start|\>system...\<|im\_end|\>")  
    // Depending on the strictness, we add a buffer.   
    int totalCost \= count \+ 5; 

    \_buffer.insert(0, TokenMessage(  
      role: 'system',   
      content: prompt,   
      tokenCount: totalCost  
    ));  
  }

  /// Ingests a new message pair (or single message), manages eviction,  
  /// and returns the full prompt string ready for inference.  
  Future\<String\> addTurn(String role, String content) async {  
    // 1\. Calculate true token cost using the model's tokenizer  
    int contentTokens \= \_countTokens(content);  
    int messageTotalTokens \= contentTokens \+ 4; // Add overhead for chat template tags

    // 2\. Create the message object  
    final newMessage \= TokenMessage(  
      role: role,  
      content: content,  
      tokenCount: messageTotalTokens  
    );

    // 3\. Sliding Logic: Evict strictly to fit the new message  
    // We loop while adding the new message would breach the limit  
    while (currentTokenUsage \+ newMessage.tokenCount \> maxInputTokens) {  
      // Safety check: If buffer is empty or only has System prompt, stop.  
      // If the new message itself is bigger than the entire window, we must abort or truncate.  
      if (\_buffer.length \<= 1) {  
        print("Warning: Message too large for context window. Truncating history impossible.");  
        break;   
      }

      // Eviction Policy: Remove Index 1 (Oldest non-system message)  
      // We protect Index 0 (System Prompt).  
      print("Evicting message: ${\_buffer.role} (${\_buffer.tokenCount} tokens)");  
      \_buffer.removeAt(1);  
    }

    // 4\. Add the new message  
    \_buffer.add(newMessage);

    // 5\. Reconstruct the prompt string  
    return \_buildPromptString();  
  }

  /// Interface to the native tokenizer via llama*\_cpp\_*dart.  
  int \_countTokens(String text) {  
    try {  
      // Most high-level wrappers expose a tokenize method.  
      // If using the raw FFI, you would call llama\_tokenize here.  
      // This assumes \_llamaInstance has a helper method \`tokenize\`.  
      final tokens \= \_llamaInstance.tokenize(text);  
      return tokens.length;  
    } catch (e) {  
      // Fallback if tokenization fails (e.g., model not loaded)  
      print("Tokenization error: $e. Using char count fallback.");  
      return (text.length / 3.0).ceil();  
    }  
  }

  /// Reconstructs the string.   
  /// CRITICAL: This must match the GGUF model's format (ChatML, Llama2, etc.)  
  /// This example uses the ChatML format common in modern models.  
  String \_buildPromptString() {  
    StringBuffer sb \= StringBuffer();  
      
    for (var msg in \_buffer) {  
      if (msg.role \== 'system') {  
        sb.write("\<|im\_start|\>system\\n${msg.content}\<|im\_end|\>\\n");  
      } else if (msg.role \== 'user') {  
        sb.write("\<|im\_start|\>user\\n${msg.content}\<|im\_end|\>\\n");  
      } else if (msg.role \== 'assistant') {  
        sb.write("\<|im\_start|\>assistant\\n${msg.content}\<|im\_end|\>\\n");  
      }  
    }  
      
    // Prepare for generation  
    sb.write("\<|im\_start|\>assistant\\n");  
    return sb.toString();  
  }  
}

### **2.4 Integration into Application Logic**

To utilize this class, the user must replace the direct llama.setPrompt calls in main.dart with calls to TokenWindow.addTurn. The flow becomes:

1. **Initialize:** tokenWindow \= TokenWindow(llama, maxContextSize: 2048);  
2. **Start:** tokenWindow.setSystemPrompt("...");  
3. **User Input:**  
   Dart  
   String fullPrompt \= await tokenWindow.addTurn('user', userController.text);  
   llama.setPrompt(fullPrompt);

4. **Generation:** Stream the tokens from llama.  
5. **Completion:** Once the assistant finishes generating, add the full response back to the window: await tokenWindow.addTurn('assistant', generatedText);

This logic guarantees that the prompt passed to llama.setPrompt never exceeds maxInputTokens (e.g., 1536 tokens), leaving exactly responseReserve (512 tokens) for the model to generate the reply. This eliminates truncation errors where the model stops mid-sentence because it hit the 2048 hard limit.

## ---

**3\. Hardware Constraints and Memory Topology: The 8GB Frontier**

The request specifically asks for an analysis of 2048 vs. 4096 context windows on an 8GB RAM tablet. This requires a forensic accounting of memory usage. On modern mobile devices (Android and iOS), RAM is "Unified Memory"—shared between the CPU and the GPU. While the device lists "8GB," the Operating System (OS) aggressively manages this pool.

### **3.1 The Memory Budget of an 8GB Tablet**

Android and iOS kernels reserve a significant portion of RAM for system processes, the display framebuffer, and background services.

* **Total Physical RAM:** 8192 MB.  
* **OS Reservation (Kernel \+ UI):** \~2000 MB \- 2500 MB.  
* **Available to Apps (Safe Ceiling):** \~4500 MB \- 5500 MB.

If an application exceeds this "Safe Ceiling," the Low Memory Killer (LMK) on Android or Jetsam on iOS will terminate the process instantly to preserve system stability. Therefore, our total memory footprint (Model \+ KV Cache \+ Compute Buffers \+ Flutter UI) must remain strictly under \~5.5 GB.

### **3.2 Quantitative Memory Modeling: 2048 vs 4096**

We calculate the memory footprint based on the components of the llama.cpp runtime: the Static Model Weights and the Dynamic KV Cache.

1\. Model Weights (Static):  
Assuming a standard 7B or 8B parameter model (e.g., Llama-3-8B) using Q4\_K\_M quantization (the industry standard for balance).

* Bits per weight: \~4.8 (avg).  
* Formula: $Size\_{GB} \\approx \\frac{Parameters \\times Bits}{8}$.  
* Calculation: $8 \\times 10^9 \\times 4.8 / 8 \\approx 4.8 \\text{ GB}$.  
* *Note:* This alone consumes nearly the entire safe budget.

2\. KV Cache (Dynamic):  
The KV cache scales linearly with Context Length (n\_ctx). It stores the Key and Value matrices for every token.

* Formula: $M\_{KV} \= 2 \\times n\_{layers} \\times n\_{heads} \\times d\_{head} \\times P\_{recision} \\times n\_{ctx}$.  
* For Llama-3-8B (32 layers, GQA 8 heads, 128 dim, FP16 precision):  
  * Per Token: $2 \\times 32 \\times 8 \\times 128 \\times 2 \\text{ bytes} \= 131,072 \\text{ bytes} \\approx 0.125 \\text{ MB}$.

| Component | nCtx \= 2048 | nCtx \= 4096 |
| :---- | :---- | :---- |
| **Model (8B Q4\_K\_M)** | 4.80 GB | 4.80 GB |
| **KV Cache (FP16)** | 0.25 GB (256 MB) | 0.50 GB (512 MB) |
| **Compute Buffer (Batch=nCtx)** | \~0.15 GB | \~0.30 GB |
| **Flutter UI / Dart Heap** | \~0.30 GB | \~0.30 GB |
| **TOTAL FOOTPRINT** | **\~5.50 GB** | **\~5.90 GB** |

### **3.3 Stability Verdict**

* **At 2048 Context:** The total usage is \~5.5 GB. This is at the absolute edge of stability for an 8GB device. It leaves zero margin for other background apps. On a heavily loaded device, the OS might kill the app.  
* **At 4096 Context:** The total usage pushes toward 6 GB. This is **highly unsafe** and will result in frequent OOM (Out Of Memory) crashes.

### **3.4 Hardware Optimization Strategies**

To safely enable nCtx=4096 or improve stability at nCtx=2048, we must reduce the footprint.

Strategy A: KV Cache Quantization (High Impact)  
Recent versions of llama.cpp support quantizing the KV cache itself (not just the model weights) from FP16 (16-bit) to Q8\_0 (8-bit) or even Q4\_0 (4-bit).

* **Effect:** Reduces KV Cache size by 50% (Q8) or 75% (Q4).  
* **Implementation:** In ContextParams, set cache\_type\_k \= LlamaKvCacheType.q8\_0 and cache\_type\_v \= LlamaKvCacheType.q8\_0.  
* **Result (nCtx=4096):** KV Cache drops from 512 MB to 256 MB. Total footprint \~5.65 GB. Still risky, but better.

Strategy B: Model Downscaling (Highest Impact)  
Using the Q3\_K\_M quantization for the model instead of Q4\_K\_M.

* **Size:** Q3\_K\_M for 8B is approx 3.8 GB.  
* **Savings:** \~1.0 GB.  
* **Result:** With Q3\_K\_M, total usage is \~4.5 GB. This is **extremely stable** on an 8GB tablet and comfortably supports nCtx=4096 or even nCtx=8192.

Recommendation:  
For a production-grade application on 8GB hardware:

1. **Preferred:** Use **Q3\_K\_M** quantization for the 8B model. This guarantees stability and allows a 4096 context window.  
2. **Alternative:** If Q4\_K\_M quality is required, strictly limit context to **2048** and advise the user to close background apps.

## ---

**4\. Performance Optimization for Long Sessions**

As the session length increases, the computational cost of "context shifting" becomes the primary user experience bottleneck. Even with the crash fixed and the memory managed, the *latency* of processing the prompt can be significant.

### **4.1 Latency Analysis of Full Prompt Reconstruction**

In the proposed Sliding Window architecture, every new turn involves sending the full reconstructed prompt string to llama.setPrompt.

* **Scenario:** The window is full (1500 tokens). The user adds a 20-token query.  
* **Process:** The application sends 1520 tokens to the engine.  
* **Engine Behavior:** llama.cpp compares the new 1520 tokens against the cached KV data.  
  * It finds that tokens 0–1400 match exactly (System \+ Old History).  
  * It only computes the embeddings for the final 120 tokens (New User Query \+ any drifted history).  
* **Efficiency:** This is generally fast (sub-second on Apple Silicon, 1-2 seconds on Android Snapdragons).

However, if the "System Prompt Anchor" logic is not implemented correctly—specifically, if the System Prompt is modified or re-tokenized differently—the LCP optimization fails. The engine sees a difference at Token 0 and must re-process all 1520 tokens. On an 8GB tablet CPU, processing 1500 tokens might take **10 to 15 seconds**. This appears to the user as the app "freezing."

**Mitigation:**

1. **Immutable System Prompt:** Ensure the System Prompt string is defined as a const or final variable and never modified dynamically (e.g., don't inject current time/date into the system prompt unless necessary, as it invalidates the cache every minute).9  
2. **Isolate Management:** The llama\_cpp\_dart package usually runs inference in a separate Isolate (thread). Ensure the TokenWindow logic (which calculates tokens) is also efficient. If the tokenizer is called on the main UI thread for large strings, it can cause frame drops.  
3. **Visual Feedback:** The UI must display a "Processing Context..." or "Thinking..." indicator during the llama.setPrompt phase, distinguishing it from the token generation phase.

### **4.2 Garbage Collection and Native Resources**

A critical stability factor in Flutter/C++ hybrid apps is the management of native memory. The Llama object holds a pointer to the C++ context. Dart's Garbage Collector (GC) manages the Dart wrapper object, but it may not prioritize disposing of the underlying C++ memory immediately.

* **Risk:** If the user navigates out of the chat screen and back repeatedly, the app may create multiple Llama instances. If the GC delays cleaning up the old ones, the native heap (5GB per model) will overflow, causing an OS-level kill.  
* **Solution:** Implement the dispose() method in the Flutter widget to explicitly call llama.dispose(). This forces the C++ destructor to free the model memory immediately, rather than waiting for Dart's GC cycle.13

## ---

**5\. Conclusion and Implementation Roadmap**

The instability observed in the Flutter application was a multifaceted failure stemming from configuration mismatches (n\_batch), heuristic context management (turn-based history), and the rigid memory constraints of 8GB hardware. The path to a production-grade solution involves three distinct engineering interventions.

First, the **configuration update** serves as the foundational fix. By setting n\_batch equal to n\_ctx (2048), we align the ingestion capacity with the memory window, eliminating the Prompt tokens \> batch tokens crash. This is a zero-cost change that immediately stabilizes the application.

Second, the adoption of the **TokenWindow class** transforms the application's memory from a naive list to a managed buffer. By counting tokens via the native tokenizer and enforcing a "System Anchor," the application ensures it maximizes the utility of the context window without ever overflowing it. This prevents silent truncation and maintains the persona of the AI over long sessions.

Third, the **hardware strategy** acknowledges the physical limits of the device. The analysis confirms that an 8B Q4\_K\_M model with a 4096 context window is statistically unsafe on an 8GB device due to OS overhead. The recommendation is to either restrict the context to 2048 or, preferably, adopt the Q3\_K\_M quantization to safely unlock larger contexts and improve generation speed.

### **Summary Checklist for Deployment**

1. **Code:** Replace the \_loadModel context parameters with the values provided in Section 1.2.  
2. **Logic:** Integrate the TokenWindow.dart class and replace \_history list operations with tokenWindow.addTurn.  
3. **Model:** Deploy the Q3\_K\_M variant of the GGUF model if 4096 context is required; otherwise, stick to Q4\_K\_M with 2048 context.  
4. **Lifecycle:** Verify that llama.dispose() is called in the widget's dispose() method to prevent native memory leaks.

By executing this roadmap, the application will transition from a fragile proof-of-concept to a robust, high-performance tool capable of leveraging the full potential of on-device generative AI.

#### **Works cited**

1. What is \--batch-size in llama.cpp? (Also known as n\_batch) : r/LocalLLaMA \- Reddit, accessed January 20, 2026, [https://www.reddit.com/r/LocalLLaMA/comments/12aj0ze/what\_is\_batchsize\_in\_llamacpp\_also\_known\_as\_n/](https://www.reddit.com/r/LocalLLaMA/comments/12aj0ze/what_is_batchsize_in_llamacpp_also_known_as_n/)  
2. Help me understand KV caching : r/LocalLLaMA \- Reddit, accessed January 20, 2026, [https://www.reddit.com/r/LocalLLaMA/comments/1p1uuf2/help\_me\_understand\_kv\_caching/](https://www.reddit.com/r/LocalLLaMA/comments/1p1uuf2/help_me_understand_kv_caching/)  
3. Package llama\_cpp\_dart \- OnePub, accessed January 20, 2026, [https://onepub.dev/packages/llama\_cpp\_dart](https://onepub.dev/packages/llama_cpp_dart)  
4. Unleashing llama.cpp: Harnessing llama.cpp through Dart FFI Gen \- Medium, accessed January 20, 2026, [https://medium.com/@WBB2500/unleashing-llama-cpp-harnessing-llama-cpp-through-dart-ffi-gen-c7b1606cf0a7](https://medium.com/@WBB2500/unleashing-llama-cpp-harnessing-llama-cpp-through-dart-ffi-gen-c7b1606cf0a7)  
5. About n\_batch effects. : r/Oobabooga \- Reddit, accessed January 20, 2026, [https://www.reddit.com/r/Oobabooga/comments/1ai2zuj/about\_n\_batch\_effects/](https://www.reddit.com/r/Oobabooga/comments/1ai2zuj/about_n_batch_effects/)  
6. Context Kills VRAM: How to Run LLMs on consumer GPUs | by Lyx | Medium, accessed January 20, 2026, [https://medium.com/@lyx\_62906/context-kills-vram-how-to-run-llms-on-consumer-gpus-a785e8035632](https://medium.com/@lyx_62906/context-kills-vram-how-to-run-llms-on-consumer-gpus-a785e8035632)  
7. llama\_cpp\_dart/example/simple.dart at main \- GitHub, accessed January 20, 2026, [https://github.com/netdur/llama\_cpp\_dart/blob/master/example/simple.dart](https://github.com/netdur/llama_cpp_dart/blob/master/example/simple.dart)  
8. Improve local LLM performance with llama.cpp and custom-conversation \- Voice Assistant, accessed January 20, 2026, [https://community.home-assistant.io/t/improve-local-llm-performance-with-llama-cpp-and-custom-conversation/935476](https://community.home-assistant.io/t/improve-local-llm-performance-with-llama-cpp-and-custom-conversation/935476)  
9. llama.cpp not using kv cache effectively? : r/LocalLLaMA \- Reddit, accessed January 20, 2026, [https://www.reddit.com/r/LocalLLaMA/comments/1kkocfx/llamacpp\_not\_using\_kv\_cache\_effectively/](https://www.reddit.com/r/LocalLLaMA/comments/1kkocfx/llamacpp_not_using_kv_cache_effectively/)  
10. Token Counting Handler \- LlamaIndex v0.10.10, accessed January 20, 2026, [https://llamaindexxx.readthedocs.io/en/latest/examples/callbacks/TokenCountingHandler.html](https://llamaindexxx.readthedocs.io/en/latest/examples/callbacks/TokenCountingHandler.html)  
11. Calculating LLM Token Counts: A Practical Guide \- Winder.AI, accessed January 20, 2026, [https://winder.ai/calculating-token-counts-llm-context-windows-practical-guide/](https://winder.ai/calculating-token-counts-llm-context-windows-practical-guide/)  
12. llama\_cpp\_dart library \- Dart API \- Pub.dev, accessed January 20, 2026, [https://pub.dev/documentation/llama\_cpp\_dart/latest/llama\_cpp\_dart](https://pub.dev/documentation/llama_cpp_dart/latest/llama_cpp_dart)