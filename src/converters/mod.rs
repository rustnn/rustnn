//! Converters from [`GraphInfo`] to backend-specific model formats.
//!
//! Each backend in [`crate::backends`] converts the graph with the matching converter when
//! a graph is built: ONNX protobuf (`OnnxConverter`), CoreML MLProgram
//! ([`CoremlMlProgramConverter`]), a native TensorRT network (`TrtxConverter`), a TFLite
//! flatbuffer (`LiteRtConverter`) or a CANN offline model (`CannConverter`). The
//! [`ConverterRegistry`] exposes converters enabled by `<backend>-converter` features by
//! format name. Runtime features include their matching converter.
//!
#![doc = include_str!("../../docs/development/converters.md")]

use std::collections::HashMap;
#[cfg(feature = "burn-cpu-converter")]
mod burn;
#[cfg(feature = "burn-cpu-converter")]
pub use burn::BurnConverter;

use crate::error::GraphError;
use crate::graph::GraphInfo;

#[cfg(feature = "cann-converter")]
mod cann_fold;
#[cfg(feature = "coreml-converter")]
mod coreml_blockwise;
#[cfg(feature = "coreml-converter")]
mod coreml_constant_fold;
#[cfg(feature = "coreml-converter")]
mod coreml_mlprogram;
#[cfg(feature = "coreml-converter")]
pub(crate) mod coreml_names;
#[cfg(feature = "coreml-converter")]
mod coreml_reflect_pad;
#[cfg(feature = "coreml-converter")]
pub mod coreml_state;
#[cfg(feature = "litert-converter")]
pub mod litert;
#[cfg(feature = "onnx-converter")]
pub mod onnx;
#[cfg(any(feature = "onnx-converter", feature = "trtx-converter"))]
mod pool2d_shared;
#[cfg(feature = "trtx-converter")]
mod trtx;
#[cfg(feature = "trtx-converter")]
mod trtx_gru;
#[cfg(feature = "trtx-converter")]
mod trtx_lstm;
#[cfg(feature = "trtx-converter")]
mod trtx_rnn;
/// Replays a graph through the browser WebNN API (`wasm32` only).
#[cfg(feature = "webnn-runtime")]
#[allow(missing_docs)]
pub mod webnn;
#[cfg(feature = "coreml-converter")]
mod weight_file_builder;

#[cfg(all(feature = "coreml-runtime", any(target_vendor = "apple", test)))]
pub(crate) use coreml_mlprogram::CoremlConstantCopies;
#[cfg(feature = "coreml-converter")]
pub use coreml_mlprogram::CoremlMlProgramConverter;
#[cfg(feature = "coreml-runtime")]
pub(crate) use coreml_mlprogram::CoremlPassthrough;
#[cfg(all(feature = "coreml-runtime", target_vendor = "apple"))]
pub(crate) use coreml_mlprogram::{
    INPUT_ALIASES_METADATA_KEY, OUTPUT_ALIASES_METADATA_KEY, OUTPUT_CONSTANT_COPIES_METADATA_KEY,
    OUTPUT_PASSTHROUGHS_METADATA_KEY,
};
#[cfg(feature = "litert-converter")]
pub use litert::LiteRtConverter;
#[cfg(feature = "onnx-converter")]
pub use onnx::OnnxConverter;
#[cfg(feature = "trtx-runtime")]
pub(crate) use trtx::LOGGER as trtx_logger;
#[cfg(feature = "trtx-converter")]
pub use trtx::TrtxConverter;
#[cfg(feature = "coreml-converter")]
pub(crate) use weight_file_builder::WeightFileBuilder;
#[cfg(all(feature = "coreml-runtime", any(target_vendor = "apple", test)))]
pub(crate) use weight_file_builder::weight_ranges;

#[cfg(any(feature = "cann-converter", feature = "cann-runtime-mock"))]
pub mod cann;
#[cfg(any(feature = "cann-converter", feature = "cann-runtime-mock"))]
pub use cann::CannConverter;

/// Filename (relative to the `.onnx` file directory) for ONNX external initializer data produced by the ONNX converter.
///
/// When [`ConvertedGraph::weights_data`] is `Some`, write those bytes next to the model using this exact name so
/// `external_data` `location` entries resolve correctly for ONNX Runtime and other tools.
pub const ONNX_EXTERNAL_WEIGHTS_FILENAME: &str = "rustnn_external_weights.data";

/// Get operand name for an operand ID, or generate a default name
///
/// This is a shared helper used by all converters to ensure consistent
/// operand naming across different backend formats.
#[allow(dead_code)]
pub(crate) fn operand_name(graph: &GraphInfo, id: u32) -> String {
    graph
        .operand(id)
        .and_then(|op| op.name.clone())
        .unwrap_or_else(|| format!("operand_{}", id))
}

/// Output of a [`GraphConverter`]: the serialized model plus an optional weights sidecar.
#[derive(Debug, Clone)]
pub struct ConvertedGraph {
    /// Format name, for example `"onnx"` or `"coreml"`.
    pub format: &'static str,
    /// MIME type of `data`.
    pub content_type: &'static str,
    /// The serialized model.
    pub data: Vec<u8>,
    /// Optional weight file data for formats that require external weights (e.g., CoreML Float16)
    pub weights_data: Option<Vec<u8>>,
}

/// Summary of a `.mlmodelc` bundle written by [`ConvertedGraph::write_coreml_bundle`].
#[cfg(feature = "coreml-export")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CoremlBundleStats {
    /// Size of the MLProgram protobuf that was lowered to MIL text.
    pub input_bytes: usize,
    /// Bytes written to `model.mil`.
    pub output_bytes: usize,
    /// MIL operations in the program, including nested blocks.
    pub operation_count: usize,
    /// Constants in the program (inline and weight-file references).
    pub const_count: usize,
}

impl ConvertedGraph {
    /// Write this CoreML conversion as a runnable `.mlmodelc` bundle in pure Rust.
    ///
    /// Requires the `coreml-export` feature and a `format` of `"coreml"`. The bundle holds the
    /// MIL program as source text (`model.mil`), the bundle metadata and, when
    /// [`weights_data`](Self::weights_data) is `Some`, `weights/weights.bin`; Core ML compiles
    /// the MIL for the device when the bundle is loaded with `MLModel(contentsOf:)`. This
    /// invokes no Apple compiler, subprocess or network service, so it runs on any host,
    /// including Linux CI, and produces a bundle that watchOS, App Extensions and App Clips
    /// can load without `MLModel.compileModel`. `directory` is created if needed; existing
    /// bundle files in it are replaced.
    ///
    /// Loading the bundle is a separate Core ML runtime operation; use
    /// `CoremlOptions::compile_route` to make the CoreML backend take this route for graphs it
    /// builds.
    #[cfg(feature = "coreml-export")]
    pub fn write_coreml_bundle(
        &self,
        directory: impl AsRef<std::path::Path>,
    ) -> Result<CoremlBundleStats, GraphError> {
        if self.format != "coreml" {
            return Err(GraphError::ConversionFailed {
                format: self.format.to_string(),
                reason: "only CoreML conversions can be written as .mlmodelc bundles".to_string(),
            });
        }
        let stats = mlmodelc_export::compile_to_dir(
            &self.data,
            self.weights_data.as_deref(),
            directory.as_ref(),
        )
        .map_err(|error| GraphError::ConversionFailed {
            format: "coreml".to_string(),
            reason: format!(
                ".mlmodelc export to {} failed: {error}",
                directory.as_ref().display()
            ),
        })?;
        Ok(CoremlBundleStats {
            input_bytes: stats.input_bytes,
            output_bytes: stats.output_bytes,
            operation_count: stats.operation_count,
            const_count: stats.const_count,
        })
    }
}

/// Lowers a [`GraphInfo`] to one backend format.
pub trait GraphConverter {
    /// Format name used as the registry key (lower case).
    fn format(&self) -> &'static str;
    /// Convert the whole graph; fails on operations or data types the format cannot express.
    fn convert(&self, graph: &GraphInfo) -> Result<ConvertedGraph, GraphError>;
}

/// Converters enabled in this build, indexed by format name.
pub struct ConverterRegistry {
    converters: HashMap<&'static str, Box<dyn GraphConverter + Send + Sync>>,
}

impl ConverterRegistry {
    /// Registry with every converter compiled into this build.
    pub fn with_defaults() -> Self {
        #[allow(unused_mut)]
        let mut registry = Self {
            converters: HashMap::new(),
        };
        #[cfg(feature = "onnx-converter")]
        registry.register(Box::new(OnnxConverter));
        #[cfg(feature = "burn-cpu-converter")]
        registry.register(Box::new(BurnConverter));
        #[cfg(feature = "coreml-converter")]
        registry.register(Box::new(CoremlMlProgramConverter));
        #[cfg(feature = "trtx-converter")]
        registry.register(Box::new(TrtxConverter::new()));
        #[cfg(feature = "litert-converter")]
        registry.register(Box::new(LiteRtConverter::new()));
        #[cfg(any(feature = "cann-converter", feature = "cann-runtime-mock"))]
        registry.register(Box::new(CannConverter));
        registry
    }

    /// Add or replace the converter for its format name.
    pub fn register(&mut self, converter: Box<dyn GraphConverter + Send + Sync>) {
        self.converters.insert(converter.format(), converter);
    }

    /// Sorted format names.
    pub fn available_formats(&self) -> Vec<&'static str> {
        let mut keys: Vec<_> = self.converters.keys().copied().collect();
        keys.sort_unstable();
        keys
    }

    /// Convert `graph` with the converter registered for `format` (case-insensitive).
    pub fn convert(&self, format: &str, graph: &GraphInfo) -> Result<ConvertedGraph, GraphError> {
        let key = format.to_ascii_lowercase();
        let Some(converter) = self.converters.get(key.as_str()) else {
            return Err(GraphError::UnknownConverter {
                requested: format.to_string(),
                available: self.available_formats(),
            });
        };
        converter.convert(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::{ConverterRegistry, GraphConverter};
    use crate::error::GraphError;
    use crate::graph::{DataType, GraphInfo, Operand, OperandDescriptor, OperandKind};

    fn s(shape: &[u32]) -> Vec<crate::graph::Dimension> {
        crate::graph::to_dimension_vector(shape)
    }

    struct DummyConverter;

    impl GraphConverter for DummyConverter {
        fn format(&self) -> &'static str {
            "dummy"
        }

        fn convert(&self, _graph: &GraphInfo) -> Result<super::ConvertedGraph, GraphError> {
            Ok(super::ConvertedGraph {
                format: "dummy",
                content_type: "application/octet-stream",
                data: vec![1, 2, 3],
                weights_data: None,
            })
        }
    }

    #[test]
    fn converts_via_registry() {
        let mut registry = ConverterRegistry {
            converters: Default::default(),
        };
        registry.register(Box::new(DummyConverter));

        let graph = GraphInfo {
            operands: vec![Operand {
                kind: OperandKind::Input,
                descriptor: OperandDescriptor {
                    data_type: DataType::Float32,
                    shape: s(&[]),
                    pending_permutation: vec![],
                },
                name: Some("x".to_string()),
            }],
            input_operands: vec![0],
            output_operands: vec![],
            operations: vec![],
            constant_operand_ids_to_handles: Default::default(),
            quantized: false,
        };

        let converted = registry.convert("dummy", &graph).unwrap();
        assert_eq!(converted.format, "dummy");
        assert_eq!(converted.data, vec![1, 2, 3]);
    }

    #[test]
    fn test_with_defaults_registers_converters() {
        let registry = ConverterRegistry::with_defaults();
        let formats = registry.available_formats();

        #[cfg(feature = "onnx-converter")]
        assert!(formats.contains(&"onnx"));
        let expected = [
            (cfg!(feature = "onnx-converter"), "onnx"),
            (cfg!(feature = "coreml-converter"), "coreml"),
            (cfg!(feature = "litert-converter"), "litert"),
            (cfg!(feature = "trtx-converter"), "trtx"),
            (
                cfg!(any(
                    feature = "cann-converter",
                    feature = "cann-runtime-mock"
                )),
                "cann",
            ),
            (cfg!(feature = "burn-cpu-converter"), "burn"),
        ];
        for (enabled, format) in expected {
            assert_eq!(formats.contains(&format), enabled, "{format}");
        }
    }

    #[cfg(not(any(
        feature = "onnx-runtime",
        feature = "coreml-runtime",
        feature = "litert-runtime",
        feature = "trtx-runtime",
        feature = "cann-runtime",
        feature = "cann-runtime-mock",
        feature = "burn-cpu-runtime",
        feature = "webnn-runtime",
    )))]
    #[test]
    fn converters_do_not_enable_execution() {
        use crate::mlcontext::{MLContext, MLContextOptions, MLPowerPreference};

        let options = MLContextOptions::new(MLPowerPreference::Default, false);
        assert!(matches!(
            MLContext::create(&options),
            Err(crate::error::Error::NoBackendAvailable { .. })
        ));
    }

    #[test]
    fn test_available_formats_sorted() {
        let registry = ConverterRegistry::with_defaults();
        let formats = registry.available_formats();

        // Verify formats are sorted
        let mut sorted_formats = formats.clone();
        sorted_formats.sort_unstable();
        assert_eq!(formats, sorted_formats);
    }

    #[test]
    fn test_convert_unknown_format_returns_error() {
        let registry = ConverterRegistry::with_defaults();
        let graph = GraphInfo {
            operands: vec![],
            input_operands: vec![],
            output_operands: vec![],
            operations: vec![],
            constant_operand_ids_to_handles: Default::default(),
            quantized: false,
        };

        let result = registry.convert("unknown_format", &graph);
        assert!(result.is_err());

        match result.unwrap_err() {
            GraphError::UnknownConverter {
                requested,
                available,
            } => {
                assert_eq!(requested, "unknown_format");
                assert_eq!(available, registry.available_formats());
            }
            _ => panic!("Expected UnknownConverter error"),
        }
    }

    #[test]
    fn test_convert_case_insensitive() {
        let mut registry = ConverterRegistry {
            converters: Default::default(),
        };
        registry.register(Box::new(DummyConverter));

        let graph = GraphInfo {
            operands: vec![],
            input_operands: vec![],
            output_operands: vec![],
            operations: vec![],
            constant_operand_ids_to_handles: Default::default(),
            quantized: false,
        };

        // Should work with different cases
        registry.convert("dummy", &graph).unwrap();
        registry.convert("DUMMY", &graph).unwrap();
        registry.convert("Dummy", &graph).unwrap();
    }

    #[test]
    fn test_operand_name_with_named_operand() {
        let graph = GraphInfo {
            operands: vec![Operand {
                kind: OperandKind::Input,
                descriptor: OperandDescriptor {
                    data_type: DataType::Float32,
                    shape: s(&[1, 2]),
                    pending_permutation: vec![],
                },
                name: Some("input_tensor".to_string()),
            }],
            input_operands: vec![0],
            output_operands: vec![],
            operations: vec![],
            constant_operand_ids_to_handles: Default::default(),
            quantized: false,
        };

        let name = super::operand_name(&graph, 0);
        assert_eq!(name, "input_tensor");
    }

    #[test]
    fn test_operand_name_with_unnamed_operand() {
        let graph = GraphInfo {
            operands: vec![Operand {
                kind: OperandKind::Input,
                descriptor: OperandDescriptor {
                    data_type: DataType::Float32,
                    shape: s(&[1, 2]),
                    pending_permutation: vec![],
                },
                name: None,
            }],
            input_operands: vec![0],
            output_operands: vec![],
            operations: vec![],
            constant_operand_ids_to_handles: Default::default(),
            quantized: false,
        };

        let name = super::operand_name(&graph, 0);
        assert_eq!(name, "operand_0");
    }

    #[test]
    fn test_operand_name_invalid_id() {
        let graph = GraphInfo {
            operands: vec![],
            input_operands: vec![],
            output_operands: vec![],
            operations: vec![],
            constant_operand_ids_to_handles: Default::default(),
            quantized: false,
        };

        let name = super::operand_name(&graph, 999);
        assert_eq!(name, "operand_999");
    }

    struct DummyConverterWithWeights;

    impl GraphConverter for DummyConverterWithWeights {
        fn format(&self) -> &'static str {
            "dummy_with_weights"
        }

        fn convert(&self, _graph: &GraphInfo) -> Result<super::ConvertedGraph, GraphError> {
            Ok(super::ConvertedGraph {
                format: "dummy_with_weights",
                content_type: "application/octet-stream",
                data: vec![1, 2, 3],
                weights_data: Some(vec![4, 5, 6, 7, 8]),
            })
        }
    }

    #[test]
    fn test_converted_graph_with_weights() {
        let mut registry = ConverterRegistry {
            converters: Default::default(),
        };
        registry.register(Box::new(DummyConverterWithWeights));

        let graph = GraphInfo {
            operands: vec![],
            input_operands: vec![],
            output_operands: vec![],
            operations: vec![],
            constant_operand_ids_to_handles: Default::default(),
            quantized: false,
        };

        let converted = registry.convert("dummy_with_weights", &graph).unwrap();
        assert_eq!(converted.format, "dummy_with_weights");
        assert_eq!(converted.data, vec![1, 2, 3]);
        assert_eq!(converted.weights_data, Some(vec![4, 5, 6, 7, 8]));
    }

    #[test]
    fn test_converted_graph_clone() {
        let original = super::ConvertedGraph {
            format: "test",
            content_type: "application/octet-stream",
            data: vec![1, 2, 3],
            weights_data: Some(vec![4, 5]),
        };

        let cloned = original.clone();
        assert_eq!(cloned.format, original.format);
        assert_eq!(cloned.content_type, original.content_type);
        assert_eq!(cloned.data, original.data);
        assert_eq!(cloned.weights_data, original.weights_data);
    }
}
