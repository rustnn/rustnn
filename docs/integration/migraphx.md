# MIGraphX Backend

The `migraphx` backend runs WebNN graphs on AMD GPUs through
[MIGraphX](https://github.com/ROCm/AMDMIGraphX), the graph compiler of the ROCm stack. It has
no converter of its own: MIGraphX parses the ONNX that `src/converters/onnx.rs` already emits
for ONNX Runtime. The backend is `src/backends/migraphx.rs`.

## Features

| Feature | Use |
|---|---|
| `migraphx-runtime` | The backend; enables `onnx-converter` and `libloading` |
| `zstd-cache-compression` | Compresses the program cache when it is enabled |

Building with `migraphx-runtime` needs neither MIGraphX nor ROCm. Both libraries are loaded
when the first context is created.

## Requirements

- An AMD GPU that ROCm supports, with a working HIP runtime (`libamdhip64.so`).
- MIGraphX built with its GPU target and C API (`libmigraphx_c.so`). `MIGRAPHX_DYLIB_PATH`
  names that file; without it the loader's search path is used. The libraries MIGraphX
  depends on (MIOpen, rocBLAS, the HIP runtime) must be on the loader's search path too.
- MIGraphX 2.14 (ROCm 7.1) and 2.19 (ROCm 10.2) were used. No distribution package existed
  for either on Ubuntu 26.04 at the time of writing, so both were built from source; build
  MIGraphX with `-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--exclude-libs,ALL` when the system's
  `libamd_comgr.so` uses a shared `libLLVM.so`, or rocMLIR's bundled LLVM collides with it
  at startup. MIGraphX after 2.19 passes that flag itself.

When the library or the GPU target is missing, device discovery reports no MIGraphX device
and automatic selection goes on to the next backend.

## Selection

With `accelerated = true` and the `Default` or `HighPerformance` power preference, MIGraphX
is tried after TensorRT-RTX and before CoreML, LiteRT and ONNX Runtime. Force it with
`MLContextOptions::with_rustnn_backend_hint(Backend::Migraphx)`. There is one device,
`BackendDevice::Migraphx`: the GPU MIGraphX's `gpu` target selects.

## How a graph runs

1. `OnnxConverter` lowers the `GraphInfo` to ONNX. Large constants are external data, which
   the backend writes to a temporary directory for MIGraphX's parser.
2. MIGraphX parses the model and compiles it for the `gpu` target. Constant subgraphs are
   folded, operations are fused, and kernels are generated for the GPU, which is the slow
   part of a build.
3. The program is compiled without `offload_copy`: it takes device pointers, and one extra
   parameter per graph output to write that output to.
4. Tensors are HIP device buffers. `dispatch` binds them in place and copies nothing;
   `write_tensor` and `read_tensor` are the only host and device copies. A graph that
   feeds its outputs back as inputs, such as a decoder with a key/value cache, therefore
   never moves that state through host memory.
5. `dispatch` waits for the device before it returns. MIGraphX queues its kernels, and
   without `offload_copy` nothing else waits for them.

## Options

`RustNNOptions::migraphx` is a `MigraphxOptions`:

| Field | Default | Effect |
|---|---|---|
| `program_caching` | `false` | Keep compiled programs on disk and load them on the next build of the same graph |

## Program cache

With `program_caching`, a compiled program is saved under
`<platform cache dir>/rustnn/migraphx` (`~/.cache/rustnn/migraphx` on Linux) and a later
build of the same graph loads it instead of compiling. It is off by default because a
compiled program contains the graph's constants, so an entry is about as large as the model.

The key covers the graph, every constant, a hash of the ONNX converter and backend sources,
and the path, size and modification time of the library in `MIGRAPHX_DYLIB_PATH`. An entry
that MIGraphX no longer accepts is compiled again and replaced. Deleting the directory is
safe. The key does not identify the GPU, so clear the cache after moving a home directory to
a machine with a different GPU.

## Environment variables

| Variable | Effect |
|---|---|
| `MIGRAPHX_DYLIB_PATH` | Path of `libmigraphx_c.so` |
| `RUSTNN_ONNX_DUMP_DIR` | Writes the ONNX model MIGraphX is given, with its weights; `migraphx-driver read` and `migraphx-driver perf --gpu` accept it |
| `MIGRAPHX_TRACE_ONNX_PARSER` | MIGraphX's own switch: prints each instruction as the ONNX is parsed |
| `RUST_LOG` | rustnn logging; `debug` names a cached program that could not be loaded |

MIGraphX reports the cause of a failure on stderr. Its C API returns only a status, so the
`Error::GraphBuildError` or `Error::GraphDispatchError` rustnn returns names the step that
failed and refers to stderr for the cause.

## Testing

```bash
make test-wpt-migraphx                                    # WPT suite, requires a ROCm GPU
WPT_BACKEND=migraphx make test-wpt-op OP=conv2d           # one operation
cargo test --test test_migraphx_backend --features migraphx-runtime
make wpt-sync-migraphx                                    # regenerate the expected failures
cargo check --features migraphx-runtime --all-targets     # what CI runs
```

There is no AMD GPU runner in CI; CI compiles the backend. The integration tests return
early where MIGraphX or the GPU is missing. MIGraphX compiles kernels for every WPT trial;
the full suite takes six and a half minutes on the machine of the reference run below.

## Reference run

2026-12-17 (cached builds 2026-12-18), Framework Desktop with an AMD Ryzen AI Max+ 395 and
Radeon 8060S (`gfx1151`), Ubuntu 26.04.1, kernel 7.0.0-48, amdgpu-dkms 6.19.4, ROCm 10.2.0,
MIGraphX 2.19 built from tag `rocm-10.2`. The graph is the SmolLM2-135M decode step of
`examples/smollm2` ([SmolLM2 on any backend](../user-guide/smollm2.md); 8-bit weights
dequantized in the graph), 2000 tokens decoded one per `dispatch` with the key/value window
bound as tensors. Median of five runs; socket power is the amdgpu `hwmon` `power1_average`
(PPT) sampled at 20 Hz while decoding, against about 9 W idle. The machine was shared.

| Backend, working precision | Decode | Graph build | Socket power, mean / peak | Energy per token |
|---|---|---|---|---|
| MIGraphX GPU, float16 | 337 tok/s | 13.7 s (1.5 s from the program cache) | 63 W / 70 W | 0.19 J |
| MIGraphX GPU, float32 | 182 tok/s | 17.5 s (2.1 s from the program cache) | 62 W / 73 W | 0.34 J |
| ONNX Runtime CPU, float32, graph optimization on | 54 tok/s | 1.3 s | 110 W / 118 W | 2.0 J |
| ONNX Runtime CPU, float16 | 2.2 tok/s | 0.6 s | 89 W / 103 W | 42 J |

In float32 the GPU and the CPU produced the same 2011 tokens in all ten runs.

Each row is one command, with `--backend onnx --device cpu` for the ONNX Runtime rows and
`--cache DIR` for the cached builds:

```bash
cargo run --release --features native-examples,onnx-runtime,migraphx-runtime --example smollm2 -- \
  --bundle smollm2-bundle --backend migraphx --device gpu \
  --prompt-ids 1,9690,198,2683,359,253,5356,29,11181,351,4226 \
  --repetition-penalty 1.0 --ignore-end-of-turn --max-new-tokens 2000
```

What the backend costs: the process holds 2.4 GiB of host memory and 0.6 GiB of GPU memory for
the float16 graph (ONNX Runtime: 4.1 GiB with graph optimization on, 0.9 GiB without); the
MIGraphX and ROCm libraries it loads are about 1.3 GiB on disk, against 28 MiB for ONNX
Runtime's CPU library; and the cached program of this graph is 314 MiB.

A convolutional model on the same machine, 2026-12-18: ResNet-50 from the ONNX model zoo
(`resnet50_Opset16.onnx`, converted with [onnx2webnn](https://github.com/rustnn/onnx2webnn)),
one 224x224 image per `dispatch`, measured with `examples/resnet50_webnn_rust.rs --bench`
(3000 timed dispatches on the GPU, 400 on the CPU). Median of three runs:

| Backend | Latency, mean | Latency, p99 | Graph build | Socket power, mean / peak | Energy per image |
|---|---|---|---|---|---|
| MIGraphX GPU | 3.9 ms | 4.0 ms | 16 s | 89 W / 102 W | 0.35 J |
| ONNX Runtime CPU | 14.2 ms | 21 ms | 0.13 s | 109 W / 123 W | 1.6 J |

Both report the same five classes and probabilities for `examples/images/test.jpg`. The GPU
holds 0.5 GiB for this graph. ONNX Runtime's graph optimization level does not change its
latency here (14.3 ms with `Extended`).

## Limitations

- Operator coverage is the intersection of what the ONNX converter emits and what
  MIGraphX's ONNX parser and GPU target accept.
  `tests/wpt_conformance/migraphx_expected_failures.txt` lists the WPT cases that fail. The
  generated operator support report has no MIGraphX column, because the lowering is the
  ONNX converter's.
- MIGraphX up to 2.19 writes out of bounds for a negative `ScatterND` index on its GPU
  target, which faults the device and fails every later call in the process
  (fixed after 2.19 by ROCm/AMDMIGraphX#5527). rustnn is not affected: the ONNX converter
  wraps `scatterND` indices before the scatter.
- Shapes are static. A graph with a `Dimension::Dynamic` is refused when it is built:
  MIGraphX would bind the dimension to 1 and the program would reject every tensor of another
  size. `dispatch` rejects a tensor whose byte size differs from the compiled parameter.
- One GPU: the one MIGraphX's `gpu` target selects. There is no device index.
- `bfloat16` and `float8e4m3` operands are rejected when the graph is built.
- With MIGraphX 2.19 (ROCm 10.2), repeated runs of the same graph on the same inputs differ
  in the last bits of their results, at the rounding scale of the working precision. On a
  language model the logits moved by up to 0.026 in float16 and 0.00005 in float32, which is
  less than the difference to ONNX Runtime on the CPU, but enough for a greedy decoder to pick
  another token at a near-tie. `MIGRAPHX_DISABLE_MLIR=1` makes results bit-reproducible. In
  the reference run above it lowers the decode rate from 337 to 237 tok/s in float16 and from
  183 to 158 tok/s in float32, and a build takes 50 s instead of 13 to 17 s. MIGraphX 2.14
  (ROCm 7.1) was bit-reproducible as it is.
- With MIGraphX 2.19, `argMin` and `argMax` occasionally return index 0 where another index
  is right when several graphs build and run at once in one process. The WPT `arg_min_max`
  cases, repeated with the harness's parallel test threads, failed in 4 of 9,000 case runs
  (four different cases, integer and float inputs) and in none of 6,000 with one test
  thread. A stress test of one `argMax` graph on 16 threads gave no wrong result in 35,200
  dispatches. The cause is not known.
- Graph builds are slow compared with ONNX Runtime, seconds to minutes for a language
  model depending on the MIGraphX version; use the program cache for graphs that are
  built repeatedly.
