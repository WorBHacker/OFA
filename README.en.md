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
- `ofa run` — text generation with qwen2-architecture models from GGUF files. The weights stay
  on the card compressed as in the file (F32, F16, Q4_0, Q5_0, Q8_0, Q4_K, Q6_K) and are
  unpacked by the shader while it multiplies. Tensors go from the file to the card one at a time.
- Tuning for the card: when a model loads, the engine times every matrix shape with different
  numbers of threads per row (1 to 64) and keeps the fastest for this card. It takes 0.3 s on
  an RTX 5080 and 0.9 s on Intel integrated graphics.
- `ofa check` — verifies the unpacking of every weight format on every device.
- `ofa inspect`, `ofa tokenize` — the contents of a model file and the tokens of a text.
- `--verify` — runs the processor reference next to the GPU and compares every step. The
  reference keeps the weights compressed too and unpacks them row by row, so a 7-billion-weight
  model can be checked without 30 GB of RAM.
- `--profile` — after generation, shows how much of a token's time each stage takes.

Not there yet: other model architectures, sampling with randomness, batched prompt processing,
running on several devices at once.

## Measurements

16 December 2026, 2048-token context.

**Qwen2.5-7B-Instruct (Q4_K_M, 4.68 GB file), 300 generated tokens:**

| | OFA, RTX 5080 | llama.cpp (CUDA), RTX 5080 | OFA, Intel integrated |
|---|---|---|---|
| Memory on the card | 4726 MB | 4687 MB | 4698 MB (engine's plan) |
| Generation, tokens/s | 94–98 | 155 | 10.4–10.6 |
| Prompt, tokens/s | 108–112 | 1148 | 11.9 |

**Qwen2.5-0.5B-Instruct (Q4_K_M):**

| Where | Generation, tokens/s | Prompt, tokens/s |
|---|---|---|
| OFA, NVIDIA RTX 5080 | 457–485 (200 tokens) | 600–685 |
| OFA, Intel integrated graphics | 79–90 (200 tokens) | 119–133 |
| llama.cpp (CUDA), NVIDIA RTX 5080 | 844 (128 tokens) | about 15,000 |

At generation OFA is now 1.6 times slower than llama.cpp on the 7B and 1.7–1.8 times on the
0.5B; the prompt is processed one token at a time and is 10–25 times behind. A 7B token takes
about 9–11 ms on the RTX 5080, about 90% of it matrix-times-vector work: the weights are read at
about 540 GB/s on average of the card's 960 GB/s. Judging by its generation speed, llama.cpp
reads them at no less than 690 GB/s.

Correctness: the GPU result matches the processor reference (token scores differ by at most
0.0002), and the reference and the tokenizer are checked against llama.cpp.

## Build and run

You need [Rust](https://rustup.rs) and the [Vulkan SDK](https://vulkan.lunarg.com): the shaders
are compiled at build time by `glslangValidator` from the SDK.

```
cargo build --release
cargo run --release -- probe
cargo run --release -- bench
cargo run --release -- check
cargo run --release -- run model.gguf --prompt "Hello! Who are you?"
```

Useful `run` options: `--device <index>` (as printed by `probe`), `--verify`, `--profile`,
`--max-tokens <n>`, `--ctx <n>`, `--cpu` (processor reference only).

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
