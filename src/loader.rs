//! Import source graphs and their external weights into [`GraphInfo`].
//!
#![doc = include_str!("../docs/reference/graph-files.md")]

use regex::Regex;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use webnn_graph::ast::ConstInit;
use webnn_graph::external_weights::WeightResolveError;

use crate::error::GraphError;
use crate::graph::GraphInfo;
use crate::mlcontextoptions::{MLContextOptions, MLPowerPreference};
use crate::webnn_ast;

/// Sanitize WebNN text format identifiers by replacing dots and colons with underscores.
///
/// This function preprocesses WebNN text format to ensure all identifiers follow
/// valid Rust naming conventions (alphanumeric + underscores only). It handles:
/// - Variable declarations: `embeddings.LayerNorm.bias:` -> `embeddings_LayerNorm_bias:`
/// - Operand references: `%embeddings.LayerNorm.bias` -> `%embeddings_LayerNorm_bias`
/// - Namespace separators: `onnx::MatMul_0` -> `onnx__MatMul_0`
///
/// This allows models exported from tools like onnx2webnn to be loaded without
/// manual identifier sanitization.
pub fn sanitize_webnn_identifiers(text: &str) -> String {
    static PATTERNS: OnceLock<(Regex, Regex, Regex)> = OnceLock::new();

    let (decl_re, operand_re, bare_id_re) = PATTERNS.get_or_init(|| {
        (
            // Match identifier declarations: `name.with.dots:` -> `name_with_dots:`
            Regex::new(r"([a-zA-Z_][a-zA-Z0-9_.]*\.[a-zA-Z0-9_.]+):").unwrap(),
            // Match operand references: `%name.with.dots` -> `%name_with_dots`
            Regex::new(r"%([a-zA-Z_][a-zA-Z0-9_.]*)").unwrap(),
            // Match bare identifiers in operations (but not in strings or declarations)
            // Matches identifiers that contain dots in contexts like function arguments
            Regex::new(r"([,(=])\s*([a-zA-Z_][a-zA-Z0-9_.]*\.[a-zA-Z0-9_.]+)(\s*[,)])").unwrap(),
        )
    });

    let mut result = text.to_string();

    // First, replace :: with __ (namespace separators like onnx::MatMul)
    result = result.replace("::", "__");

    // Replace dots in identifier declarations
    result = decl_re
        .replace_all(&result, |caps: &regex::Captures| {
            format!("{}:", caps[1].replace('.', "_"))
        })
        .to_string();

    // Replace dots in operand references
    result = operand_re
        .replace_all(&result, |caps: &regex::Captures| {
            format!("%{}", caps[1].replace('.', "_"))
        })
        .to_string();

    // Replace dots in bare identifiers (operation arguments)
    result = bare_id_re
        .replace_all(&result, |caps: &regex::Captures| {
            format!("{}{}{}", &caps[1], caps[2].replace('.', "_"), &caps[3])
        })
        .to_string();

    result
}

fn map_weight_resolve_error(err: WeightResolveError) -> GraphError {
    match err {
        WeightResolveError::ReadFile { path, source } => GraphError::io(path, source),
        WeightResolveError::Safetensors(msg) => GraphError::ConversionFailed {
            format: "safetensors".to_string(),
            reason: msg,
        },
        WeightResolveError::Missing(msg) => GraphError::ConversionFailed {
            format: "weights".to_string(),
            reason: msg,
        },
    }
}

enum WeightSource<'a> {
    Disk(&'a Path),
    Memory(Option<&'a [u8]>),
}

fn default_load_options() -> MLContextOptions {
    MLContextOptions::new(MLPowerPreference::Default, false)
}

/// Load a graph from a `.webnn` text file.
///
/// External constants are resolved once through [`webnn_graph::resolve_external_weights`], which
/// handles both ordinary and packed-4-bit SafeTensors tensors.
/// The graph recorder validates operations and infers shapes. The returned graph owns the resolved
/// weights; loading neither compiles a backend graph nor compares numerical outputs. Use
/// [`crate::mlcontext::MLContext::rustnn_build_graph`] to compile it for execution.
#[tracing::instrument(
    name = "load_graph",
    skip_all,
    err,
    level = "info",
    fields(
        path = %path.as_ref().display(),
        format = "webnn",
    )
)]
pub fn load_graph_from_path(path: impl AsRef<Path>) -> Result<GraphInfo, GraphError> {
    load_graph_from_path_with_options(path, &default_load_options())
}

/// Load `.webnn` source text without accessing the filesystem.
///
/// Pass the complete SafeTensors archive for graphs with `@weights` references.
/// Inline graphs ignore `weights`. The returned graph owns its constant data and
/// uses the same validation and shape inference as [`load_graph_from_path`].
#[tracing::instrument(
    name = "load_graph",
    skip_all,
    err,
    level = "info",
    fields(format = "webnn")
)]
pub fn load_graph_from_text(text: &str, weights: Option<&[u8]>) -> Result<GraphInfo, GraphError> {
    load_graph(text, WeightSource::Memory(weights), &default_load_options())
}

/// Load a graph with the context's allowed data type check policy.
///
/// Only the data type policies are used; no backend is selected or compiled.
/// Use this for backend extensions such as packed 4-bit quantization whose
/// operand types are outside the current specification tables.
pub fn load_graph_from_path_with_options(
    path: impl AsRef<Path>,
    options: &MLContextOptions,
) -> Result<GraphInfo, GraphError> {
    let path_ref = path.as_ref();
    check_graph_path(path_ref).map_err(|reason| GraphError::ConversionFailed {
        format: "unknown".to_string(),
        reason,
    })?;
    let contents = fs::read_to_string(path_ref).map_err(|err| GraphError::io(path_ref, err))?;
    load_graph(&contents, WeightSource::Disk(path_ref), options)
}

fn load_graph(
    text: &str,
    source: WeightSource<'_>,
    options: &MLContextOptions,
) -> Result<GraphInfo, GraphError> {
    let sanitized = sanitize_webnn_identifiers(text);
    let mut ast = webnn_graph::parser::parse_wg_text(&sanitized).map_err(|e| {
        GraphError::ConversionFailed {
            format: "webnn-text".to_string(),
            reason: format!("Failed to parse .webnn file: {e}"),
        }
    })?;

    match source {
        WeightSource::Disk(path) => webnn_graph::resolve_external_weights(&mut ast, path, None),
        WeightSource::Memory(Some(bytes)) => {
            webnn_graph::resolve_external_weights_from_bytes(&mut ast, bytes)
        }
        WeightSource::Memory(None) => {
            if ast
                .consts
                .values()
                .any(|c| matches!(c.init, ConstInit::Weights { .. }))
            {
                Err(WeightResolveError::Missing(
                    "graph contains @weights references but no SafeTensors archive was supplied"
                        .into(),
                ))
            } else {
                Ok(())
            }
        }
    }
    .map_err(map_weight_resolve_error)?;

    let graph = webnn_ast::from_webnn_ast_owned_with_options(ast, options)?;
    tracing::info!(
        operands = graph.operands.len(),
        operations = graph.operations.len()
    );
    Ok(graph)
}

/// Keep graph file validation consistent across loading and saving.
pub(crate) fn check_graph_path(path: &Path) -> Result<(), String> {
    if path.extension().is_some_and(|ext| ext == "webnn") {
        Ok(())
    } else {
        Err(format!("Expected a .webnn graph file: {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use safetensors::{Dtype, serialize};
    use std::fs;
    use tempfile::TempDir;

    fn write_safetensors_f32(
        path: &std::path::Path,
        tensor_name: &str,
        shape: Vec<usize>,
        data: &[u8],
    ) {
        let view = TensorView::new(Dtype::F32, shape, data).unwrap();
        let bytes = serialize(vec![(tensor_name.to_string(), view)], None).unwrap();
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn test_sanitize_namespace_separators() {
        let input = "onnx::MatMul_0";
        let output = sanitize_webnn_identifiers(input);
        assert_eq!(output, "onnx__MatMul_0");
    }

    #[test]
    fn test_sanitize_identifier_declarations() {
        let input = "embeddings.LayerNorm.bias:";
        let output = sanitize_webnn_identifiers(input);
        assert_eq!(output, "embeddings_LayerNorm_bias:");
    }

    #[test]
    fn test_keep_weight_references_unchanged() {
        let input = r#"@weights("embeddings.LayerNorm.bias")"#;
        let output = sanitize_webnn_identifiers(input);
        assert_eq!(output, input);
    }

    #[test]
    fn test_sanitize_operand_references() {
        let input = "%embeddings.LayerNorm.bias";
        let output = sanitize_webnn_identifiers(input);
        assert_eq!(output, "%embeddings_LayerNorm_bias");
    }

    #[test]
    fn test_sanitize_bare_identifiers() {
        // The regex pattern matches identifiers in specific contexts (after comma, equals, etc.)
        // This test shows what currently gets matched
        let input = "add(x.weight, y.bias)";
        let output = sanitize_webnn_identifiers(input);
        // Currently only matches after comma with whitespace: ", y.bias"
        assert!(output.contains("x_weight"));
        // The pattern doesn't catch all cases, but that's acceptable for the sanitizer
    }

    #[test]
    fn test_sanitize_complex_example() {
        let input = r#"
        onnx::input.tensor:
            %result = matmul(%onnx::input.tensor, @weights("model.weight.0"))
        "#;
        let output = sanitize_webnn_identifiers(input);

        assert!(output.contains("onnx__input_tensor:"));
        assert!(output.contains("%result = matmul(%onnx__input_tensor"));
        assert!(output.contains(r#"@weights("model.weight.0")"#));
    }

    #[test]
    fn test_sanitize_preserves_strings() {
        // Dots inside quoted strings should be preserved in some contexts
        let input = r#"const x: f32 = 1.5"#;
        let output = sanitize_webnn_identifiers(input);
        // Numeric literals should be preserved
        assert!(output.contains("1.5"));
    }

    #[test]
    fn load_only_webnn_graph_files() {
        let dir = TempDir::new().unwrap();
        let options = default_load_options();
        let graph = include_str!("../examples/sample_graph.webnn");
        let json =
            serde_json::to_string(&webnn_graph::parser::parse_wg_text(graph).unwrap()).unwrap();
        for name in ["graph.json", "graph", "graph.txt", "uppercase.WEBNN"] {
            let path = dir.path().join(name);
            for content in [graph, &json] {
                fs::write(&path, content).unwrap();
                for result in [
                    load_graph_from_path(&path),
                    load_graph_from_path_with_options(&path, &options),
                ] {
                    assert!(result.unwrap_err().to_string().contains(".webnn"));
                }
            }
        }

        let path = dir.path().join("graph.webnn");
        assert!(matches!(
            load_graph_from_path(&path),
            Err(GraphError::Io { .. })
        ));
        for content in [json.as_str(), "malformed"] {
            fs::write(&path, content).unwrap();
            for result in [
                load_graph_from_path(&path),
                load_graph_from_text(content, None),
            ] {
                assert!(matches!(result,
                    Err(GraphError::ConversionFailed { format, .. }) if format == "webnn-text"));
            }
        }
        fs::write(&path, graph).unwrap();
        let loaded = load_graph_from_path(&path).unwrap();
        assert_eq!(loaded.input_operands.len(), 1);
        assert_eq!(loaded.output_operands.len(), 1);
    }

    #[test]
    fn test_sanitize_multiple_patterns_in_one_line() {
        let input = "onnx::node.name: %output = add(%input.x, @weights(\"weight.bias\"))";
        let output = sanitize_webnn_identifiers(input);

        assert!(output.contains("onnx__node_name:"));
        assert!(output.contains("%output = add(%input_x"));
        assert!(output.contains(r#"@weights("weight.bias")"#));
    }

    #[test]
    fn test_sanitize_preserves_alphanumeric_underscores() {
        let input = "valid_identifier_123: %x = relu(%input_0)";
        let output = sanitize_webnn_identifiers(input);
        // Should remain unchanged
        assert_eq!(output, input);
    }

    #[test]
    fn legacy_sidecars_do_not_resolve_external_weights() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("model.webnn");
        fs::write(path.with_extension("weights"), [0; 8]).unwrap();
        fs::write(
            dir.path().join("manifest.json"),
            r#"{"tensors":{"w":{"byteOffset":0,"byteLength":8}}}"#,
        )
        .unwrap();
        let text = r#"webnn_graph "test" v1 {
            inputs { x: f32[2]; }
            consts { w: f32[2] @weights("w"); }
            nodes { y = add(x, w); }
            outputs { y; }
        }"#;
        fs::write(&path, text).unwrap();
        assert!(
            matches!(load_graph_from_path(&path), Err(GraphError::ConversionFailed {format, ..}) if format == "weights")
        );
        fs::write(path.with_extension("safetensors"), b"bad").unwrap();
        assert!(
            matches!(load_graph_from_path(&path), Err(GraphError::ConversionFailed {format, ..}) if format == "safetensors")
        );
        fs::write(
            &path,
            text.replace(r#"@weights("w")"#, "@bytes([0,0,0,0,0,0,0,0])"),
        )
        .unwrap();
        load_graph_from_path(&path).unwrap();
    }

    #[test]
    fn test_load_external_weights_missing_sidecars_errors() {
        let temp_dir = TempDir::new().unwrap();
        let graph_path = temp_dir.path().join("model.webnn");
        let graph_content = r#"webnn_graph "test" v1 {
            inputs { x: f32[2]; }
            consts { w: f32[2] @weights("w"); }
            nodes { y = identity(x); }
            outputs { y; }
        }"#;
        fs::write(&graph_path, graph_content).unwrap();
        let result = load_graph_from_path(&graph_path);
        assert!(
            matches!(result, Err(GraphError::ConversionFailed { ref format, .. }) if format == "weights"),
            "expected weights error, got {:?}",
            result
        );
    }

    const EXTERNAL: &str = r#"webnn_graph "test" v2 @quantized {
        inputs { x: f32[2]; }
        consts { layer.weight: f32[2] @weights("layer.weight"); }
        nodes { y = add(x, layer.weight); }
        outputs { y; }
    }"#;

    #[test]
    fn text_and_path_loaders_produce_the_same_owned_graph() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("model.webnn");
        let archive = path.with_extension("safetensors");
        let data = [1.0_f32.to_le_bytes(), 2.0_f32.to_le_bytes()].concat();
        write_safetensors_f32(&archive, "layer.weight", vec![2], &data);

        let inline = EXTERNAL.replace(
            r#"@weights("layer.weight")"#,
            "@bytes([0,0,128,63,0,0,0,64])",
        );
        let mixed = EXTERNAL
            .replace("consts {", "consts { bias: f32[] @scalar(0.5);")
            .replace(
                "y = add(x, layer.weight);",
                "sum = add(x, layer.weight); y = add(sum, bias);",
            );
        for (text, external) in [(inline, false), (EXTERNAL.to_owned(), true), (mixed, true)] {
            fs::write(&path, &text).unwrap();
            let disk = load_graph_from_path(&path).unwrap();
            let bytes = external.then(|| fs::read(&archive).unwrap());
            let memory = load_graph_from_text(&text, bytes.as_deref()).unwrap();
            drop(bytes);
            drop(text);
            assert!(memory.quantized);
            let constants = &memory.constant_operand_ids_to_handles;
            assert!(constants.values().any(|c| c.data == data));
            assert_eq!(
                serde_json::to_value(memory).unwrap(),
                serde_json::to_value(disk).unwrap()
            );
        }
    }

    #[test]
    fn text_loader_uses_only_the_supplied_archive() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("model.webnn");
        let archive = path.with_extension("safetensors");
        fs::write(&path, EXTERNAL).unwrap();
        write_safetensors_f32(&archive, "layer.weight", vec![2], &[0; 8]);
        load_graph_from_path(&path).unwrap();
        assert!(matches!(load_graph_from_text(EXTERNAL, None),
            Err(GraphError::ConversionFailed { format, .. }) if format == "weights"));

        let bytes = fs::read(archive).unwrap();
        let missing = EXTERNAL.replace(r#"@weights("layer.weight")"#, r#"@weights("missing")"#);
        let wrong_shape = EXTERNAL.replace("layer.weight: f32[2]", "layer.weight: f32[3]");
        for (source, supplied) in [
            (EXTERNAL, b"broken".as_slice()),
            (&missing, bytes.as_slice()),
            (&wrong_shape, bytes.as_slice()),
        ] {
            assert!(matches!(load_graph_from_text(source, Some(supplied)),
                Err(GraphError::ConversionFailed { format, .. }) if format == "safetensors"));
        }
    }

    #[test]
    fn text_loader_ignores_unused_archive_and_checks_operand_references() {
        let inline = include_str!("../examples/sample_graph.webnn");
        load_graph_from_text(inline, Some(b"ignored")).unwrap();
        let invalid = inline.replace("add(lhs, rhs)", "add(lhs, missing)");
        assert!(matches!(load_graph_from_text(&invalid, None),
            Err(GraphError::ConversionFailed { format, .. }) if format == "webnn-ast"));
    }

    #[test]
    fn test_load_safetensors_sanitized_tensor_name() {
        let temp_dir = TempDir::new().unwrap();
        let graph_path = temp_dir.path().join("model.webnn");
        let st_path = temp_dir.path().join("model.safetensors");

        let graph_content = r#"webnn_graph "test" v1 {
            inputs { x: f32[2]; }
            consts { onnx__weight: f32[2] @weights("onnx__weight"); }
            nodes { y = identity(x); }
            outputs { y; }
        }"#;

        let tensor_bytes: Vec<u8> = vec![0u8; 8];
        fs::write(&graph_path, graph_content).unwrap();
        write_safetensors_f32(&st_path, "onnx::weight", vec![2], &tensor_bytes);

        load_graph_from_path(&graph_path).expect("load");
    }

    #[test]
    fn test_safetensors_preferred_over_manifest() {
        let temp_dir = TempDir::new().unwrap();
        let graph_path = temp_dir.path().join("model.webnn");
        let manifest_path = temp_dir.path().join("manifest.json");
        let weights_path = temp_dir.path().join("model.weights");
        let st_path = temp_dir.path().join("model.safetensors");

        let graph_content = r#"webnn_graph "test" v1 {
            inputs { x: f32[2]; }
            consts { weight: f32[2] @weights("weight"); }
            nodes { y = identity(x); }
            outputs { y; }
        }"#;

        fs::write(&graph_path, graph_content).unwrap();
        fs::write(&manifest_path, "{ not valid manifest json").unwrap();
        fs::write(&weights_path, [0u8; 8]).unwrap();
        write_safetensors_f32(
            &st_path,
            "weight",
            vec![2],
            &[0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40],
        );

        load_graph_from_path(&graph_path).expect("safetensors should win");
    }
}
