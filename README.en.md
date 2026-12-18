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
- The prompt is processed in batches: its tokens go through the layers together, 256 at a time
  (`--batch`), and every matrix is read and unpacked once per group of tokens instead of once
  per token. It works on any card: the kernel uses plain float arithmetic.
- Tuning for the card: when a model loads, the engine times every matrix shape with different
  numbers of threads per row (1 to 64) and keeps the fastest for this card. It takes 0.3 s on
  an RTX 5080 and 0.9 s on Intel integrated graphics. For the batch kernel the engine times
  two variants before the prompt and keeps the faster. The full search (how many tokens and
  rows one thread takes, how many parts long rows are split into) runs with `--tune` or for
  prompts of 4096 tokens and more. Timing one product alone does not always show how a kernel
  behaves inside a batch, so the result of the search is compared with the quick choice on
  the first layers of the model, run the way a prompt runs them, and the faster of the two
  stays. The search costs as much as one to several batches, and on the two cards it was
  tried on it gained 0 to 15%.
- `ofa check` — verifies the unpacking of every weight format on every device, for both
  kernels: one token at a time and batched.
- `ofa inspect`, `ofa tokenize` — the contents of a model file and the tokens of a text.
- `--verify` — runs the processor reference next to the GPU and compares every step. The
  reference keeps the weights compressed too and unpacks them row by row, so a 7-billion-weight
  model can be checked without 30 GB of RAM.
- `--profile` — after generation, shows how much time each stage takes: for one token and for
  a batch of the prompt.

Not there yet: other model architectures, sampling with randomness, running on several devices
at once.

## Measurements

2048-token context. Measured on 19 December 2026 with no other program on the RTX 5080; OFA
and llama.cpp were measured one after the other. The prompt is a text of 542 tokens
(llama.cpp: `llama-bench -p 512`); generation follows a short prompt.

**Qwen2.5-7B-Instruct (Q4_K_M, 4.68 GB file), 300 generated tokens:**

| | OFA, RTX 5080 | llama.cpp (CUDA), RTX 5080 | OFA, Intel integrated |
|---|---|---|---|
| Memory on the card | 4777 MB (engine's plan) | 4687 MB | 4777 MB (engine's plan) |
| Generation, tokens/s | 93–96 | 171 | 10.4 |
| Prompt, tokens/s | 782–795 | 9006 | 46–48 |
| Prompt one token at a time, as before | 97–100 | | 11.0 |

**Qwen2.5-0.5B-Instruct (Q4_K_M):**

| Where | Generation, tokens/s | Prompt, tokens/s | Prompt one token at a time, as before |
|---|---|---|---|
| OFA, NVIDIA RTX 5080 | 434–448 (200 tokens) | 6700–7175 | 453–462 |
| OFA, Intel integrated graphics | 84–88 (200 tokens) | 920–1010 | 107–108 |
| llama.cpp (CUDA), NVIDIA RTX 5080 | 841 (200 tokens) | about 57,000 | |

At generation OFA is 1.8 times slower than llama.cpp on the 7B and 1.9 times on the 0.5B.
A 7B token takes about 10–11 ms on the RTX 5080, about 90% of it matrix-times-vector work: the
weights are read at about 540 GB/s on average of the card's 960 GB/s. Judging by its generation
speed, llama.cpp reads them at no less than 760 GB/s.

With batches the prompt became 8 times faster on the 7B and 15 times on the 0.5B (4 and 9
times on Intel integrated graphics), but on a long prompt OFA is still 8–11 times behind
llama.cpp. On a prompt of 1588 tokens the RTX 5080 reads 820 tokens/s on the 7B and about
7200 on the 0.5B. In a batch the time no longer goes into reading the weights but into
arithmetic: on the RTX 5080 the batch kernel does about 5.2 trillion multiply-adds per second
in plain floats. The same card's matrix blocks give about 6 times more on uncompressed weights
in `ofa bench`; they are not in the engine yet, and neither is the 8-bit dot product.

Correctness: the GPU result matches the processor reference (token scores differ by at most
0.0002), and the reference and the tokenizer are checked against llama.cpp. The batched path
is checked against the same reference, which goes one token at a time.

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
`--max-tokens <n>`, `--ctx <n>`, `--batch <n>` (prompt tokens at a time; 1 for one by one),
`--tune`, `--cpu` (processor reference only).

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
