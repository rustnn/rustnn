# Graph files and weights

RustNN requires the `.webnn` extension when loading or saving graph files.
This text format is specific to the project, not a serialization format defined by W3C WebNN.
The format contracts are maintained by `webnn-graph`:

- [Graph syntax](https://github.com/rustnn/webnn-graph/blob/main/docs/webnn-format.md)
- [External weights and packed 4-bit storage](https://github.com/rustnn/webnn-graph/blob/main/docs/external-weights.md)

This guide is included in the loader's Rustdoc as well as the website. The API contracts live
on [load_graph_from_path](https://rustnn.github.io/rustnn/api/rustnn/loader/fn.load_graph_from_path.html)
and [rustnn_save_webnn](https://rustnn.github.io/rustnn/api/rustnn/mlgraphbuilder/struct.MLGraphBuilder.html#method.rustnn_save_webnn).

## Save, load, and compile

Saving a builder writes `model.webnn` and `model.safetensors`. Keep the pair together when
moving the model. Saving borrows the builder without consuming it; it can still be compiled.

```rust,ignore
builder.rustnn_save_webnn(&outputs, "model.webnn")?;
let graph_info = rustnn::load_graph_from_path("model.webnn")?;
let mut graph = context.rustnn_build_graph(graph_info)?;
```

The loader parses the text, resolves external weights and records operations with RustNN’s
shape inference and validation. It returns a backend-independent `GraphInfo`. Compile it with
[MLContext::rustnn_build_graph](https://rustnn.github.io/rustnn/api/rustnn/mlcontext/struct.MLContext.html#method.rustnn_build_graph),
then use the usual tensor write, dispatch, and read calls. Model-output comparisons belong in
execution tests.

RustNN keeps conversion between the `webnn-graph` AST and `GraphInfo` internal.
For inspection and scripting, `webnn-graph` exposes its AST and supports JSON dumps via Serde.
Language bindings can separately serialize and deserialize `GraphInfo` and compile it directly
with `MLContext::rustnn_build_graph` or `MLGraphBuilder::build_graph_info`.
The file loaders accept only `.webnn`.

Loading enforces the generated specification data type rules by default. To use
backend extensions such as packed 4-bit quantization, set
`with_rustnn_allow_int4_uint4(true)` on `MLContextOptions` and pass
those options to `loader::load_graph_from_path_with_options`. This enables
int4/uint4 wherever int8/uint8 are allowed, retaining other type rules, `SameAs`
equality, shape validation, and operand-reference checks. The separate full bypass
setting skips type checks and logs a warning for every operation.

## Load from memory

Use [load_graph_from_text](https://rustnn.github.io/rustnn/api/rustnn/loader/fn.load_graph_from_text.html)
for downloaded, cached or embedded `.webnn` source. Pass `None` for inline constants or supply the complete
SafeTensors archive as a byte slice for `@weights` references.

```rust,ignore
use rustnn::loader::load_graph_from_text;

let inline = load_graph_from_text(inline_text, None)?;
let model = load_graph_from_text(model_text, Some(&archive_bytes))?;
```

The loader never searches disk. A missing archive is an error when the graph references external tensors.
Inline graphs ignore any supplied archive. The returned `GraphInfo` owns its constants, so both source
buffers can be released before compilation.

## Weights and compatibility

When loading from a path, RustNN looks for `<stem>.safetensors`
and then `model.safetensors`. An invalid archive stops loading. Inline graphs need no sidecar.
[Convert legacy weights](https://github.com/rustnn/webnn-graph/blob/main/docs/external-weights.md#legacy-migration)
before loading a model that used a raw blob and JSON manifest.
Resolved bytes are owned by `GraphInfo`, so sidecars are not reread on every dispatch.

The exporter writes ordinary constants using their corresponding SafeTensors storage types.
For logical Int4 and Uint4 it uses the versioned packed-U8 extension: low-nibble-first bytes
in a one-dimensional U8 tensor, with the graph declaration retaining the logical dtype and
shape. Native SafeTensors 4-bit types are not required. Regenerate both graph and sidecar with
compatible tooling; the loader validates the shared format's metadata and packing rules.

Dynamic dimensions require `dynamic-inputs`; constants remain static. See the
[dynamic-shape workflow](https://rustnn.github.io/rustnn/development/flexible-input-shapes/)
and [Dimension](https://rustnn.github.io/rustnn/api/rustnn/graph/enum.Dimension.html).

`float8e4m3` and `bfloat16` are until an implementation of those data types in webnn-graph unsupported.

## Other exports

For text without file output, use
[rustnn_webnn_text_for_outputs](https://rustnn.github.io/rustnn/api/rustnn/mlgraphbuilder/struct.MLGraphBuilder.html#method.rustnn_webnn_text_for_outputs).
For backend formats, finish a `GraphInfo` and use
[ConverterRegistry](https://rustnn.github.io/rustnn/api/rustnn/converters/struct.ConverterRegistry.html).
Persist both the model and any weights returned in
[ConvertedGraph](https://rustnn.github.io/rustnn/api/rustnn/converters/struct.ConvertedGraph.html);
these backend artifacts are separate from the source `.webnn`/SafeTensors pair. See the
[conversion recipe](https://rustnn.github.io/rustnn/user-guide/examples/#convert-to-onnx-without-a-backend).
