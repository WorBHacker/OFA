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
- `ofa chat` — a conversation with a model that remembers what was said. A line is a message,
  `/new` starts over, `/exit` leaves. The keys and values of the whole conversation stay on the
  card, so a message costs only its own new tokens and the history is never computed again. The
  end of the last answer (`<|im_end|>` and a line break) goes into the context together with the
  next message, so the context reads exactly like the whole conversation written as one text.
  When the room runs out, the chat says so; `--ctx` sets its size. The batch kernels are chosen
  at the start, because in the middle of a conversation the search would spoil the context.
  Ctrl+C stops the answer and not the program: what was said stays in the conversation. If the
  answer has not begun, the message is taken back as if it had not been sent; the card still
  finishes the batch it is on, which takes a few seconds on a slow card with a large model. When
  the messages come from a file or another program, Ctrl+C ends OFA as usual.
- Picking tokens. With no options `run` and `chat` always take the likeliest token. With
  randomness: `--temp` (temperature), `--top-k`, `--top-p`, `--min-p` and `--seed`. The cuts
  come first and the temperature after them, as in llama.cpp by default. The makers of Qwen2.5
  suggest `--temp 0.7 --top-k 20 --top-p 0.8` (and a repetition penalty, which OFA does not
  have). That costs about 0.2 ms per token, and up to 0.4 ms without `--top-k`: on an RTX 5080
  it makes generation 12–22% slower on the 0.5B and 2–3% on the 7B, which is within the
  spread of the measurements.
- The prompt is processed in batches: its tokens go through the layers together, 256 at a time
  (`--batch`), and every matrix is read and unpacked once per group of tokens instead of once
  per token. It works on any card: the kernel uses plain float arithmetic.
- On cards with matrix blocks (`VK_KHR_cooperative_matrix`) the batch is multiplied by them:
  1.8 times faster than the plain batch kernel on an RTX 5080. The blocks compute in 16-bit
  floats, so the weights and the inputs are rounded on the way in: token scores differ from
  the reference by up to 0.03 instead of 0.0003, and every token chosen on the prompts tried
  stayed the same. The block kernel is written for subgroups of 32 threads. AMD's cards report
  64 by default and give 32 on request (llama.cpp does the same), so the engine asks every
  card that allows it for 32. This has not been tried on an AMD card yet.
- On cards with a hardware 8-bit dot product (the DOT class in `ofa probe`) the batch is
  multiplied in integers. The inputs are rounded to 8-bit integers, 32 values to a shared
  scale. The weights of the quantized formats (Q4_0, Q5_0, Q8_0, Q4_K, Q6_K) are small
  integers already, so their scales are applied once per 32 values (per 16 for Q6_K) instead
  of to every weight. One instruction of the card multiplies four pairs of such numbers and
  adds up the products. On Intel integrated graphics the prompt became 2.7 times faster on the
  7B and 2.3 times on the 0.5B. The price of that speed is the rounding of the inputs: token
  scores differ from the reference by up to 1.2 (up to 0.03 with matrix blocks). Where two
  tokens are nearly even, the choice can change: on one of the texts tried, the 0.5B changed
  it at 3 steps of 17. llama.cpp rounds the inputs to 8 bits the same way (its `mul_mmq`
  shaders). If a card multiplies only signed by unsigned bytes in hardware (a case llama.cpp
  handles too), the kernel reads the weights as unsigned: the bytes of Q8_0 and Q6_K are
  raised by 128, and what that adds is taken off again exactly, in integers.
- Which kernel each matrix gets (exact, matrix blocks or 8-bit) the engine decides by timing
  them on the card. The 8-bit kernel replaces matrix blocks only when it is at least a
  quarter faster. `--exact` keeps to exact 32-bit multiplication.
- Generation goes one token at a time, and there the time goes into reading the weights and
  into waiting between steps: every step that needs the result of the one before waits for the
  card to finish it. So a layer is eight steps, not ten: the attention of a token (scores,
  softmax and the mixing of the values) is one shader, and the gate and up matrices together
  with the activation are one kernel. A thread of the kernel multiplies up to four rows of a
  matrix at once and reads the input vector once for all of them, and reads Q4_K weights 16
  bytes at a time. On a long context the attention shader shares the positions out among
  1024 threads per head instead of 256. The commands for the card are recorded once and
  replayed for every token.
- Tuning for the card: when a model loads, the engine times every matrix shape with different
  numbers of threads per row (1 to 64) and of rows per thread (1, 2, 4) and keeps the fastest
  for this card. It takes 0.6–1.1 s on an RTX 5080 and 1.5–3.5 s on Intel integrated
  graphics. For the batch kernel the engine times
  a few variants before the prompt (two plain ones; where there are matrix blocks, the largest
  tile and the smallest, or all the others where the card has no memory for the largest, as
  AMD's cards on Windows; where there is an 8-bit dot product, three 8-bit ones) and keeps the
  fastest: 0.1–1.8 s.
  The full search (how many tokens and rows one thread of the plain and of the 8-bit kernel
  takes, how many parts long rows are split into, what size the tiles of matrix blocks are)
  runs with `--tune` or for prompts of 4096 tokens and more. Timing one product
  alone does not always show how a kernel behaves inside a batch, so the
  result of the full search is checked on the first layers of the model, and the tiles of
  matrix blocks chosen are checked on the prompt itself: when it has at least four full
  batches (1024 tokens), they take turns with the largest tile, and the faster of the two does
  the rest. The full search costs as
  much as one to several batches, and on the two cards it was tried on it gained 1 to 9%.
- `ofa check` — verifies the unpacking of every weight format on every device, for every
  kernel: one token at a time (and the paired one, for gate and up), batched, batched on
  matrix blocks, and 8-bit. For the 8-bit kernel the rounding of the inputs, the kernel itself
  (against the processor with the same 8-bit inputs, to 32-bit float precision) and the cost
  of the rounding are checked apart. The form of the kernel for cards that multiply signed by
  unsigned bytes is checked on its own (the "8-bit mixed" line) where the card does that in
  hardware.
- `ofa report [model.gguf]` — a report for the first run on a new card. One command runs
  `probe`, `check` and `bench` and, with a model, also a check of the whole model against the
  processor (exact and with the fast kernels) and a speed test (with the quick and with the
  full kernel search). Everything goes into one text file, `ofa-report-<date>-<time>.txt`,
  with the program's version, the system, the processor and the memory. Each step runs as a
  process of its own: if the driver crashes or hangs in one step, the rest stays in the file.
  The file names the model by its file name only, not its path. On an RTX 5080 with the 7B
  model the report takes about a minute and a half, most of it the processor reference.
- `ofa inspect`, `ofa tokenize` — the contents of a model file and the tokens of a text.
- `--verify` — runs the processor reference next to the GPU and compares every step. The
  reference keeps the weights compressed too and unpacks them row by row, so a 7-billion-weight
  model can be checked without 30 GB of RAM.
- `--profile` — after generation, shows how much time each stage takes: for one token and for
  a batch of the prompt.

Not there yet: other model architectures, running on several devices at once.

## Measurements

2048-token context. Measured on 19 December 2026 with no other program on the RTX 5080; OFA
and llama.cpp were measured one after the other. The prompt is a text of 542 tokens
(llama.cpp: `llama-bench -p 512`); generation follows a short prompt. llama.cpp is the
official b11899 builds for Vulkan and for CUDA; the Vulkan build is the one OFA will be
measured against on AMD cards. The prompt on Intel integrated graphics was measured again on
21 December 2026, when the 8-bit kernel went into the engine: several runs, taking turns with
the previous version and with `--exact`.

**Qwen2.5-7B-Instruct (Q4_K_M, 4.68 GB file), 300 generated tokens:**

| Where | Generation, tokens/s | Prompt, tokens/s | Prompt one token at a time, as before |
|---|---|---|---|
| OFA, NVIDIA RTX 5080 | 131–139 | 1429–1443 | 97–100 |
| OFA, NVIDIA RTX 5080, exact multiplication (`--exact`) | 131–139 | 786–788 | 97–100 |
| llama.cpp (Vulkan), NVIDIA RTX 5080 | 169 | 8810 | |
| llama.cpp (CUDA), NVIDIA RTX 5080 | 171 | 9006 | |
| OFA, Intel integrated graphics (8-bit kernel) | 12.7 | 126–133 | 11.0 |
| OFA, Intel integrated graphics, exact multiplication (`--exact`) | 12.7 | 46–47 | 11.0 |
| llama.cpp (Vulkan), Intel integrated graphics | 9.6 | 124 | |

Memory on the card: OFA takes 4777 MB (the engine's plan), llama.cpp on CUDA 4687 MB.

**Qwen2.5-0.5B-Instruct (Q4_K_M):**

| Where | Generation, tokens/s | Prompt, tokens/s | Prompt one token at a time, as before |
|---|---|---|---|
| OFA, NVIDIA RTX 5080 | 632–700 (200 tokens) | 10,700–11,840 | 453–462 |
| OFA, NVIDIA RTX 5080, exact multiplication (`--exact`) | 632–700 (200 tokens) | 6810–6820 | 453–462 |
| llama.cpp (Vulkan), NVIDIA RTX 5080 | 754–760 (200 tokens) | about 53,500 | |
| llama.cpp (CUDA), NVIDIA RTX 5080 | 841 (200 tokens) | about 57,000 | |
| OFA, Intel integrated graphics (8-bit kernel) | 103–104 (200 tokens) | 2290–2360 | 107–108 |
| OFA, Intel integrated graphics, exact multiplication (`--exact`) | 103–104 (200 tokens) | 990–1000 | 107–108 |
| llama.cpp (Vulkan), Intel integrated graphics | 78 (200 tokens) | 1600 | |

On the RTX 5080 llama.cpp's Vulkan build is almost level with its CUDA build, and at
generation OFA is 1.2–1.3 times slower than it on the 7B and 1.1–1.2 times on the 0.5B. On
Intel integrated graphics OFA generates faster than llama.cpp: by 32% on the 7B and by 33% on
the 0.5B. A 7B token takes about 7.4 ms on the RTX 5080, about 85–90% of it
matrix-times-vector work: the weights are read at about 700 GB/s on average of the card's
960 GB/s. Judging by its generation speed, llama.cpp reads them at no less than 760 GB/s.

Generation slows down as the context grows: attention reads the keys and values of every
earlier position. On the 7B and the RTX 5080 it is 129–138 tokens/s after a prompt of 542
tokens and 116–124 after one of 1588.

With batches the prompt became 14 times faster on the 7B and 25 times on the 0.5B on the RTX
5080, and 12 and 22 times on Intel integrated graphics with the 8-bit kernel. On the RTX 5080
OFA is still 4.7–6 times behind llama.cpp on a long prompt. On Intel integrated graphics it
now reads the prompt faster than llama.cpp: by 2–7% on the 7B (126–133 tokens/s against 124)
and by 43–47% on the 0.5B (2290–2360 against 1600). On a prompt of 1588 tokens the RTX 5080
reads 1494 tokens/s on the 7B and about 12,000 on the 0.5B.

In a batch the time no longer goes into reading the weights but into arithmetic. The plain
batch kernel does about 5.2 trillion multiply-adds per second on the RTX 5080, the kernel on
matrix blocks about 9.4. The blocks themselves do about 31 trillion on uncompressed weights
in `ofa bench`; the difference goes into unpacking the weights into a workgroup's shared
memory and moving them in and out of it. On Intel integrated graphics, on the widest matrix of
the 7B (Q4_K, 18944 × 3584), the 8-bit kernel does about 1.07 trillion multiply-adds per
second and the plain one 0.34. Rounding the inputs to 8 bits takes under 1% of a batch's time.
On the RTX 5080 the quick search on the 7B (one run, 22 December) kept matrix blocks for
nearly every matrix: the 8-bit kernel won only on the 512 × 3584 matrices (0.11 ms against
0.17), and on the widest one it was level with the blocks (1.19 ms against 1.21).

Correctness: the GPU result matches the processor reference (token scores differ by at most
0.0003), and the reference and the tokenizer are checked against llama.cpp. The batched path
is checked against the same reference, which goes one token at a time. With matrix blocks the
scores differ by up to 0.03 (0.013 on the 7B); on prompts of 542 and 1588 tokens not one
chosen token changed. With the 8-bit kernel they differ by up to 0.53 on the 7B and 0.56 on
the 0.5B (a prompt of 542 tokens and 16–24 generated), and there not one chosen token
changed. On another text, of 522 tokens, the 0.5B changed its choice at 3 steps of 17 with the
same largest difference of 0.56; the exact path matched the reference fully on that text. The
largest difference was found on a short text of 147 tokens with the 0.5B: 1.21 on Intel
integrated graphics with the usual choice of kernels, and 1.08 on the RTX 5080 with the 8-bit
kernel on every matrix; every chosen token was the same there.

The chat is checked against `ofa run --raw --exact` on the whole text of the same conversation:
on the 0.5B, on both cards, with `--exact` and the likeliest token, every answer of three
conversations of three messages came out word for word the same, also after a message of 517
tokens. Without `--exact` answers may differ from run to run, even with the same `--seed`: the
kernels are chosen by timing, and those that round, the 8-bit one above all, amplify the
slightest differences in the scores. To repeat an answer, use `--exact`.

## Build and run

You need [Rust](https://rustup.rs) and the [Vulkan SDK](https://vulkan.lunarg.com): the shaders
are compiled at build time by `glslangValidator` from the SDK.

```
cargo build --release
cargo run --release -- probe
cargo run --release -- bench
cargo run --release -- check
cargo run --release -- run model.gguf --prompt "Hello! Who are you?"
cargo run --release -- chat model.gguf --temp 0.7 --top-k 20 --top-p 0.8
cargo run --release -- report model.gguf
```

Useful `run` options: `--device <index>` (as printed by `probe`), `--verify`, `--profile`,
`--max-tokens <n>`, `--ctx <n>`, `--batch <n>` (prompt tokens at a time; 1 for one by one),
`--tune`, `--exact` (no matrix blocks and no 8-bit kernel), `--cpu` (processor reference only).
`chat` takes the same options except `--verify`, `--profile` and `--cpu`; `--max-tokens` limits
every answer, and without it the model answers until it is done.

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
