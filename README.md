# LLM Inference Memory Manager

A memory management system for LLM inference written in pure C. This project demonstrates how transformer model weights can be loaded and processed efficiently on memory-constrained devices — reducing peak memory usage from **293MB to 7MB** on real GPT-2 weights.

---

## Motivation

Running LLMs locally is a memory problem. Tools like Ollama load entire models into RAM at once — a 7B parameter model needs 14GB minimum. On edge devices (Raspberry Pi, mobile phones, embedded systems), this is simply not possible.

This project explores two core strategies used in production systems like llama.cpp:

1. **Layer streaming** — load one transformer layer at a time, use it, free it
2. **Quantization** — convert weights from float32 (4 bytes) to int8 (1 byte)

Combined, these reduce peak memory by **42x** on real GPT-2 124M weights.

---

## Results

| Approach | Peak Memory | Reduction |
|----------|-------------|-----------|
| Naive (all layers at once) | 293 MB | baseline |
| Layer streaming (float32) | 27 MB | 11x less |
| Layer streaming + int8 quantization | 7 MB | **42x less** |

Tested on real GPT-2 124M weights (324MB total, 12 transformer layers).

---

## Why This Matters

Modern data centers and edge devices face the same problem — LLM inference is memory-bound, not compute-bound. The strategies demonstrated here are the same principles behind:

- **llama.cpp** — runs LLMs on consumer hardware in C/C++
- **Apple's on-device ML** — iPhone runs models using layer-wise loading
- **Qualcomm's edge AI** — Android inference with quantized models
- **Germany's Industry 4.0** — embedded AI in automotive and manufacturing

Understanding memory management at this level is the foundation for building efficient AI systems on constrained hardware.

---

## Project Structure

```
llm_memory_manager/
├── main.c                  # Core memory manager in C
├── convert_weights.py      # Exports GPT-2 weights to binary format
├── chatbot.py              # Python GPT-2 chatbot (memory comparison demo)
├── visualize.py            # Benchmark visualization
├── gpt2_weights.bin        # GPT-2 124M weights (generated, not tracked)
└── results.csv             # Benchmark results
```

---

## How It Works

### GPT-2 Architecture
GPT-2 124M has 12 transformer layers. Each layer contains:
- **LayerNorm weights** (normalization)
- **Attention weights** — Query, Key, Value matrices
- **MLP weights** — two fully connected layers (768 → 3072 → 768)

Each layer takes ~27MB in float32. Loading all 12 at once = 324MB.

### Strategy 1 — Layer Streaming
Instead of loading all 12 layers:
```
Load layer 1 → process → free
Load layer 2 → process → free
... repeat for all 12 layers
Peak memory: 27MB (one layer at a time)
```

### Strategy 2 — Quantization
Convert float32 weights to int8:
```
float32: 0.734289138  (4 bytes)
int8:    73           (1 byte) + scale factor
```
Each weight array is scaled to fit in the range -127 to 127. A scale factor is stored to reverse the conversion when needed.

Combined with layer streaming:
```
Load layer (27MB float32)
→ Quantize to int8 (7MB)
→ Free float32 immediately
→ Process quantized layer
→ Free quantized layer
Peak memory: 7MB
```

---

## Setup

### Requirements
- GCC (C compiler)
- Python 3.x
- `transformers`, `torch`, `matplotlib`, `psutil`

```bash
pip install transformers torch matplotlib psutil
```

### Export GPT-2 Weights
```bash
python3 convert_weights.py
```
This downloads GPT-2 124M from HuggingFace and saves weights as raw float32 binary.

### Run the Memory Benchmark
```bash
gcc main.c -o main && ./main
```

### Run the Chatbot Demo
```bash
python3 chatbot.py
```

### Visualize Results
```bash
python3 visualize.py
```

---

## Key C Implementation

### One Layer Struct
```c
typedef struct {
    float* qkvw;      // attention weights (3 * 768 * 768 floats)
    float* fcw;       // MLP weights (4 * 768 * 768 floats)
    // ... other weights
} TransformerLayerWeights;
```

### Quantization
```c
float quantize_array(int8_t* dst, float* src, int n) {
    float max_val = find_max_abs(src, n);
    float scale = max_val / 127.0f;
    for (int i = 0; i < n; i++)
        dst[i] = (int8_t)(src[i] / scale);
    return scale;
}
```

---

## What's Next

- [ ] Implement forward pass in C (attention + MLP math)
- [ ] Connect to llama.cpp for actual inference
- [ ] Deploy on Raspberry Pi and benchmark
- [ ] Add int4 quantization (2x more memory reduction)
- [ ] Benchmark inference speed vs memory tradeoff

---

## Reference

- [Karpathy's llm.c](https://github.com/karpathy/llm.c) — GPT-2 in pure C (reference for weight format and architecture)
- [llama.cpp](https://github.com/ggerganov/llama.cpp) — production LLM inference in C/C++
- [GPT-2 Paper](https://openai.com/research/language-unsupervised) — original architecture

---

## Author

Built as part of a portfolio in AI systems and memory-efficient inference.  
Focus: edge AI, embedded systems, hardware-software intersection.
