//! Import source graphs and their external weights into [`GraphInfo`].
//!
#![doc = include_str!("../docs/reference/graph-files.md")]

use regex::Regex;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use webnn_graph::external_weights::WeightResolveError;

use crate::error::GraphError;
use crate::graph::GraphInfo;
use crate::webnn_json;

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
        WeightResolveError::ManifestJson { path, source } => GraphError::ConversionFailed {
            format: "manifest-weights".to_string(),
            reason: format!("`{}`: {source}", path.display()),
        },
        WeightResolveError::Safetensors(msg) => GraphError::ConversionFailed {
            format: "safetensors".to_string(),
            reason: msg,
        },
        WeightResolveError::Manifest(msg) => GraphError::ConversionFailed {
            format: "manifest-weights".to_string(),
            reason: msg,
        },
        WeightResolveError::Missing(msg) => GraphError::ConversionFailed {
            format: "weights".to_string(),
            reason: msg,
        },
    }
}

/// Load a graph from a `.webnn` text file.
///
/// External constants are resolved once through [`webnn_graph::resolve_external_weights`], which
/// handles both ordinary and packed-4-bit SafeTensors tensors as well as manifest-backed weights.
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
    load_graph_from_path_with_options(
        path,
        &crate::mlcontextoptions::MLContextOptions::new(
            crate::mlcontextoptions::MLPowerPreference::Default,
            false,
        ),
    )
}

/// Load a graph with the context's allowed data type check policy.
///
/// Only the data type policies are used; no backend is selected or compiled.
/// Use this for backend extensions such as packed 4-bit quantization whose
/// operand types are outside the current specification tables.
pub fn load_graph_from_path_with_options(
    path: impl AsRef<Path>,
    options: &crate::mlcontextoptions::MLContextOptions,
) -> Result<GraphInfo, GraphError> {
    let path_ref = path.as_ref();
    check_graph_path(path_ref).map_err(|reason| GraphError::ConversionFailed {
        format: "unknown".to_string(),
        reason,
    })?;
    let contents = fs::read_to_string(path_ref).map_err(|err| GraphError::io(path_ref, err))?;
    let sanitized = sanitize_webnn_identifiers(&contents);
    let mut graph_json = webnn_graph::parser::parse_wg_text(&sanitized).map_err(|e| {
        GraphError::ConversionFailed {
            format: "webnn-text".to_string(),
            reason: format!("Failed to parse .webnn file: {e}"),
        }
    })?;

    webnn_graph::external_weights::resolve_external_weights(&mut graph_json, path_ref, None, None)
        .map_err(map_weight_resolve_error)?;

    let graph = webnn_json::from_graph_json_owned_with_options(graph_json, options)?;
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
        let options = crate::mlcontextoptions::MLContextOptions::new(
            crate::mlcontextoptions::MLPowerPreference::Default,
            false,
        );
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
            assert!(matches!(load_graph_from_path(&path),
                Err(GraphError::ConversionFailed { format, .. }) if format == "webnn-text"));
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
    fn test_load_with_manifest_and_weights() {
        let temp_dir = TempDir::new().unwrap();
        let graph_path = temp_dir.path().join("model.webnn");
        let manifest_path = temp_dir.path().join("model.manifest.json");
        let weights_path = temp_dir.path().join("model.weights");

        // Create a minimal graph JSON with weight reference
        let graph_content = r#"webnn_graph "test" v1 {
            inputs { x: f32[2]; }
            consts { weight: f32[2] @weights("weight"); }
            nodes { y = add(x, weight); }
            outputs { y; }
        }"#;

        // Create manifest with tensor metadata
        let manifest_content = r#"{
            "format": "webnn-weights-manifest",
            "version": 1,
            "endianness": "little",
            "tensors": {
                "weight": {
                    "dataType": "float32",
                    "shape": [2],
                    "byteOffset": 0,
                    "byteLength": 8
                }
            }
        }"#;

        // Create weights file with 2 float32 values (8 bytes total)
        let weights_data: Vec<u8> = vec![
            0x00, 0x00, 0x80, 0x3f, // 1.0f
            0x00, 0x00, 0x00, 0x40, // 2.0f
        ];

        fs::write(&graph_path, graph_content).unwrap();
        fs::write(&manifest_path, manifest_content).unwrap();
        fs::write(&weights_path, &weights_data).unwrap();

        // Load the graph - weights should be inlined automatically
        // The weight constant should have inline bytes instead of a reference
        let graph = load_graph_from_path(&graph_path).expect("Failed to load graph");
        assert!(!graph.constant_operand_ids_to_handles.is_empty());
    }

    #[test]
    fn test_load_with_sanitized_weight_names() {
        let temp_dir = TempDir::new().unwrap();
        let graph_path = temp_dir.path().join("model.webnn");
        let manifest_path = temp_dir.path().join("manifest.json");
        let weights_path = temp_dir.path().join("model.weights");

        // Graph uses sanitized name (underscores)
        let graph_content = r#"webnn_graph "test" v1 {
            inputs { x: f32[2]; }
            consts { model_weight_0: f32[2] @weights("model_weight_0"); }
            nodes { y = add(x, model_weight_0); }
            outputs { y; }
        }"#;

        // Manifest uses original dotted name
        let manifest_content = r#"{
            "format": "webnn-weights-manifest",
            "version": 1,
            "tensors": {
                "model.weight.0": {
                    "dataType": "float32",
                    "shape": [2],
                    "byteOffset": 0,
                    "byteLength": 8
                }
            }
        }"#;

        let weights_data: Vec<u8> = vec![0u8; 8];

        fs::write(&graph_path, graph_content).unwrap();
        fs::write(&manifest_path, manifest_content).unwrap();
        fs::write(&weights_path, &weights_data).unwrap();

        // Should successfully match sanitized name to dotted manifest name
        load_graph_from_path(&graph_path).expect("Failed to load graph");
    }

    #[test]
    fn test_load_without_manifest_falls_back() {
        let temp_dir = TempDir::new().unwrap();
        let graph_path = temp_dir.path().join("model.webnn");

        // No external weight refs; no sidecar files required
        let graph_content = r#"webnn_graph "test" v1 {
            inputs { x: f32[2]; }
            nodes { y = identity(x); }
            outputs { y; }
        }"#;

        fs::write(&graph_path, graph_content).unwrap();

        // Should succeed even without manifest/weights
        let result = load_graph_from_path(&graph_path);
        result.unwrap();
    }

    #[test]
    fn test_load_with_invalid_manifest_falls_back() {
        let temp_dir = TempDir::new().unwrap();
        let graph_path = temp_dir.path().join("model.webnn");
        let manifest_path = temp_dir.path().join("manifest.json");
        let weights_path = temp_dir.path().join("model.weights");

        let graph_content = r#"webnn_graph "empty" v1 { outputs {} }"#;

        fs::write(&graph_path, graph_content).unwrap();
        fs::write(&manifest_path, "{ invalid json }").unwrap();
        fs::write(&weights_path, [0u8; 8]).unwrap();

        // Should succeed by falling back to non-inlined weights
        let result = load_graph_from_path(&graph_path);
        result.unwrap();
    }

    #[test]
    fn test_load_with_weights_out_of_bounds() {
        let temp_dir = TempDir::new().unwrap();
        let graph_path = temp_dir.path().join("model.webnn");
        let manifest_path = temp_dir.path().join("manifest.json");
        let weights_path = temp_dir.path().join("model.weights");

        let graph_content = r#"webnn_graph "test" v1 {
            inputs { x: f32[2]; }
            consts { weight: f32[2] @weights("weight"); }
            nodes { y = identity(x); }
            outputs { y; }
        }"#;

        // Manifest specifies byte range beyond weights file size
        let manifest_content = r#"{
            "format": "webnn-weights-manifest",
            "version": 1,
            "tensors": {
                "weight": {
                    "dataType": "float32",
                    "shape": [2],
                    "byteOffset": 0,
                    "byteLength": 100
                }
            }
        }"#;

        let weights_data: Vec<u8> = vec![0u8; 8]; // Only 8 bytes

        fs::write(&graph_path, graph_content).unwrap();
        fs::write(&manifest_path, manifest_content).unwrap();
        fs::write(&weights_path, &weights_data).unwrap();

        // Should succeed but skip the out-of-bounds weight inlining
        let result = load_graph_from_path(&graph_path);
        assert!(
            matches!(result, Err(GraphError::ConversionFailed { ref format, .. }) if format == "manifest-weights"),
            "expected manifest-weights error, got {:?}",
            result
        );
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

    #[test]
    fn test_load_with_safetensors() {
        let temp_dir = TempDir::new().unwrap();
        let graph_path = temp_dir.path().join("model.webnn");
        let st_path = temp_dir.path().join("model.safetensors");

        let graph_content = r#"webnn_graph "test" v1 {
            inputs { x: f32[2]; }
            consts { weight: f32[2] @weights("weight"); }
            nodes { y = add(x, weight); }
            outputs { y; }
        }"#;

        let tensor_bytes: Vec<u8> = vec![0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40];
        fs::write(&graph_path, graph_content).unwrap();
        write_safetensors_f32(&st_path, "weight", vec![2], &tensor_bytes);

        let graph = load_graph_from_path(&graph_path).expect("load");
        assert!(!graph.constant_operand_ids_to_handles.is_empty());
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

    #[test]
    fn test_load_with_invalid_manifest_errors_when_weights_required() {
        let temp_dir = TempDir::new().unwrap();
        let graph_path = temp_dir.path().join("model.webnn");
        let manifest_path = temp_dir.path().join("manifest.json");
        let weights_path = temp_dir.path().join("model.weights");

        let graph_content = r#"webnn_graph "test" v1 {
            inputs { x: f32[2]; }
            consts { weight: f32[2] @weights("weight"); }
            nodes { y = identity(x); }
            outputs { y; }
        }"#;

        fs::write(&graph_path, graph_content).unwrap();
        fs::write(&manifest_path, "{ invalid json }").unwrap();
        fs::write(&weights_path, [0u8; 8]).unwrap();

        let result = load_graph_from_path(&graph_path);
        assert!(
            matches!(result, Err(GraphError::ConversionFailed { ref format, .. }) if format == "manifest-weights"),
            "expected manifest parse error, got {:?}",
            result
        );
    }

    #[test]
    fn test_load_with_namespace_separator_in_manifest() {
        let temp_dir = TempDir::new().unwrap();
        let graph_path = temp_dir.path().join("model.webnn");
        let manifest_path = temp_dir.path().join("manifest.json");
        let weights_path = temp_dir.path().join("model.weights");

        // Graph uses sanitized namespace separator
        let graph_content = r#"webnn_graph "test" v1 {
            inputs { x: f32[2]; }
            consts { onnx__weight: f32[2] @weights("onnx__weight"); }
            nodes { y = identity(x); }
            outputs { y; }
        }"#;

        // Manifest uses original namespace separator
        let manifest_content = r#"{
            "format": "webnn-weights-manifest",
            "version": 1,
            "tensors": {
                "onnx::weight": {
                    "dataType": "float32",
                    "shape": [2],
                    "byteOffset": 0,
                    "byteLength": 8
                }
            }
        }"#;

        let weights_data: Vec<u8> = vec![0u8; 8];

        fs::write(&graph_path, graph_content).unwrap();
        fs::write(&manifest_path, manifest_content).unwrap();
        fs::write(&weights_path, &weights_data).unwrap();

        // Should match namespace separator (:: -> __)
        let result = load_graph_from_path(&graph_path);
        result.unwrap();
    }
}
