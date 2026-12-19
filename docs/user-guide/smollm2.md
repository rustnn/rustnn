# SmolLM2 on any backend

`examples/smollm2.rs` chats with `HuggingFaceTB/SmolLM2-135M-Instruct` through `MLContext`.
It authors the graph from the published checkpoint with `MLGraphBuilder`, compiles it on
whichever backend the WebNN hints select, and decodes one token per `dispatch`. The same
source runs on Core ML, ONNX Runtime and the other backends; only the Cargo features differ.

[SmolLM2 on Apple devices](smollm2-on-apple-devices.md) describes the graph, the receipt
fields and the packaging for iPhone, Apple Watch and Apple TV. This page covers what is the
same everywhere.

## How the code is laid out

| File | Content |
|---|---|
| `examples/smollm2/author.rs` | The graph: quantized weights, attention with a fixed key/value window, the precision switch |
| `examples/smollm2/chat.rs` | The session: context options from the WebNN hints, tensors, the decode loop, the chat template |
| `examples/smollm2/cli.rs` | A front end: arguments, the turns of a conversation, the JSON receipt |
| `examples/smollm2.rs`, `examples/smollm2_device.rs` | `cli.rs` as a program and as a static library for the Apple app host |

`chat.rs` is the part to copy into an application. `Chat::open` loads a bundle,
`Chat::say` answers one user turn and streams the text to a closure:

```rust
let mut chat = Chat::open(&target)?;
let turn = chat.say("Tell me a short story.", &decoding, |text| print!("{text}"))?;
```

## Choosing the backend

`--device cpu|gpu|npu` sets the WebNN hints: not accelerated, accelerated, and accelerated
with low power. rustnn then takes the first compiled backend that serves the device; the
order is documented at the top of `src/backend_selection.rs`. `--backend NAME`
restricts the choice to one backend, for example `onnx` or `coreml`. The receipt reports the
backend that ran.

The key/value window is carried between dispatches as tensors on every backend. On Core ML
it is kept inside the model instead (`--carry auto`, the default); `--carry tensors` forces
tensors there too.

## Author and run with ONNX Runtime

Get the checkpoint as in
[step 1 of the Apple page](smollm2-on-apple-devices.md#1-get-the-checkpoint), then (the
library path is the Linux one; [Getting Started](getting-started.md) lists the others):

```bash
make onnxruntime-download
export ORT_DYLIB_PATH=$PWD/target/onnxruntime/onnxruntime-linux-x64-1.29.0/lib/libonnxruntime.so.1.29.0
cargo run --release --features native-examples,onnx-runtime --example smollm2 -- \
  --checkpoint smollm2 --bundle smollm2-bundle-f32 --precision f32
```

`--precision` is the working precision of the weights, the attention and the key/value
window. It is fixed when the bundle is authored:

- `f16`, the default, suits processors that compute in float16: Apple silicon and recent Arm.
- `f32` suits x86. Most x86 processors have no float16 arithmetic, so a runtime converts
  every element on the way in and out.

The stored weights are the same 8-bit values either way, so the bundle size barely changes.

## MIGraphX on an AMD GPU

With the `migraphx-runtime` feature and [MIGraphX](../integration/migraphx.md) installed, the
same bundle runs on an AMD GPU. The GPU computes in float16, so the default precision is the
faster one here:

```bash
export MIGRAPHX_DYLIB_PATH=/path/to/libmigraphx_c.so
cargo run --release --features native-examples,migraphx-runtime --example smollm2 -- \
  --bundle smollm2-bundle --device gpu --cache smollm2-cache
```

MIGraphX generates GPU kernels when the graph is built, which takes seconds. `--cache` keeps
what the backend compiled for the next run. Core ML writes its compiled bundles to the
directory given; MIGraphX stores its programs in rustnn's own cache directory
(`~/.cache/rustnn/migraphx` on Linux), 314 MiB for the float16 graph.

Reference run, 2026-12-18: the machine of the ONNX Runtime run below with its Radeon 8060S,
ROCm 10.2.0 and MIGraphX 2.19, the fixed prompt, 64 tokens, median of five runs.

| Bundle | Build | Build from the cache | Decode | Token hash |
|---|---|---|---|---|
| `--precision f16` | 13.7 s | 1.5 s | 353 tok/s | `2db53a2d95685f0b` |
| `--precision f32` | 17.4 s | 2.1 s | 191 tok/s | `2db53a2d95685f0b` |

The run that fills the cache builds in 15.1 s and 19.6 s. From process start to the end of the
float16 reply, a run takes 14.4 s without the cache and 2.1 s with it.

## A conversation

Each `--prompt` is one turn. The model answers it with the earlier turns in context, and a
later turn only pays for its own tokens:

```bash
... --example smollm2 -- --bundle smollm2-bundle-f32 --max-new-tokens 96 \
  --prompt "Tell me a short story about a small robot." \
  --prompt "What was the robot's name?" \
  --prompt "Give the story a happy ending in two sentences." \
  --prompt "Now summarize our conversation in one sentence."
```

The receipt has one entry per turn under `turns` (`user`, `text`, token counts and rate), and
`tokenHash` covers the whole conversation.

Decoding is greedy with the Hugging Face repetition penalty over every token of the
conversation (`--repetition-penalty`, default 1.1). At 1.0 this model repeats itself. In the
conversation above, on ONNX Runtime, the share of distinct tokens among the generated ones
was 0.66 with the default and 0.40 at 1.0, and the longest repeated run of tokens was 4
against 8.

Once the conversation is longer than the window (512 positions by default, `--window` when
authoring), the oldest positions drop out, the system prompt first.

## Reference run: ONNX Runtime on x86

2026-12-17, Framework Desktop with an AMD Ryzen AI Max+ 395, Ubuntu 26.04.1, kernel 7.0.0-48,
ONNX Runtime 1.29.0 (the CPU package `make onnxruntime-download` fetches), `--device cpu`.
The machine was shared, so rates vary by a few tokens per second between runs.

| Bundle | Prompt | Build | Decode | Peak resident | Token hash |
|---|---|---|---|---|---|
| `--precision f32` | fixed prompt, 64 tokens | 1.2 s | 57 tok/s | 4.1 GiB | `2db53a2d95685f0b` |
| `--precision f32` | default chat, 160 tokens | 1.2 s | 53 tok/s | 4.1 GiB | `eda2b430fa39a730` |
| `--precision f32` | conversation above | 1.2 s | 55 tok/s | 4.1 GiB | `7eef8b70b041142e` |
| `--precision f16` | fixed prompt, 64 tokens | 0.6 s | 2.3 tok/s | 0.9 GiB | `2db53a2d95685f0b` |

The fixed prompt is the one from
[the Apple page](smollm2-on-apple-devices.md#2-author-the-bundle-and-run-it-on-a-mac); its
hash equals the Core ML reference runs there, in both precisions. With the default chat
prompt and the penalty, backends part ways after some tokens (here after 78 against Core ML
on an M4), as the Apple page explains for two Apple processors.

On Windows 11 the same example builds and runs with `onnxruntime.dll` in `ORT_DYLIB_PATH`
(2026-12-18, Surface with an Intel Core i7-8650U, ONNX Runtime 1.29.0): the float32 bundle
gives the two hashes above for the fixed prompt and for the conversation, at 11 and 13 tok/s
with a 3.4 GiB peak working set, and a bundle authored there is byte for byte the one
authored on Linux.

What to know about these numbers:

- The decode rate does not change with the number of cores (1, 4, 8 or 16). Each token reads
  every weight once on one thread.
- The example asks ONNX Runtime for `OrtGraphOptimization::Extended`, so the weights are
  dequantized once when the graph is built. That is where the 4 GiB peak comes from. Without
  it the peak is 0.9 GiB and the rate 5.7 tok/s.
- This is the processor only. The ONNX Runtime package used here has no GPU or NPU execution
  provider for this machine.
