# OFA — One For All

English · [Русский](README.md)

A runtime for running AI models on any vendor's graphics card through Vulkan Compute.
The goal is native support for AMD cards on Windows without ROCm or CUDA, first of all for
inexpensive cards with little memory. The same code runs on AMD, NVIDIA and Intel: what a
device gets is decided by what it reports, not by its name.

**Status: early prototype.** Tested only on an NVIDIA RTX 5080 and Intel integrated graphics.
The code has not run on an AMD card yet.

## What is there

- `ofa probe` — the Vulkan devices: kernel tier, memory budget and matrix blocks of each.
- `ofa bench` — three matrix multiply kernels (plain, 8-bit dot product, matrix blocks through
  `VK_KHR_cooperative_matrix`), each checked against the processor.
- `ofa run` — text generation with qwen2-architecture models from GGUF files
  (weight formats F32, F16, Q4_0, Q5_0, Q8_0, Q4_K, Q6_K).
- `ofa inspect`, `ofa tokenize` — the contents of a model file and the tokens of a text.
- `--verify` — runs the processor reference next to the GPU and compares every step.

Not there yet: other model architectures, sampling with randomness, compressed weights on the
GPU, batched prompt processing, running on several devices at once.

## Measurements

Qwen2.5-0.5B-Instruct (Q4_K_M), 16 December 2026, first untuned version of the engine.

| Where | Generation, tokens/s | Prompt, tokens/s |
|---|---|---|
| OFA, NVIDIA RTX 5080 | 92–98 | 140 |
| OFA, Intel integrated graphics | 33–35 | 46–50 |
| llama.cpp (CUDA), NVIDIA RTX 5080 | 844 | about 15,000 |

OFA is currently 9 times slower than llama.cpp at generation. Known causes: about 340 small
steps per token, weights kept unpacked (16 bits instead of 4–6), and the prompt processed one
token at a time.

Correctness: the GPU result matches the processor reference (token scores differ by at most
0.0001), and the reference and the tokenizer are checked against llama.cpp.

## Build and run

You need [Rust](https://rustup.rs) and the [Vulkan SDK](https://vulkan.lunarg.com): the shaders
are compiled at build time by `glslangValidator` from the SDK.

```
cargo build --release
cargo run --release -- probe
cargo run --release -- bench
cargo run --release -- run model.gguf --prompt "Hello! Who are you?"
```

Useful `run` options: `--device <index>` (as printed by `probe`), `--verify`, `--max-tokens <n>`,
`--ctx <n>`, `--wide` (32-bit weights on the GPU), `--cpu` (processor reference only).

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
