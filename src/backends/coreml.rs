//! CoreML backend for the unified WebNN IDL API on supported Apple targets.
//!
//! Mirrors the ONNX Runtime backend in `src/backends/ort.rs`: a `CoremlContext`
//! owns persistent native tensor storage, a `CoremlBuilder` converts a [`GraphInfo`]
//! to a CoreML MLProgram and compiles it once, and `CoremlGraph` holds the
//! compiled model for repeated dispatch.
//!
#![doc = include_str!("../../docs/integration/coreml.md")]
#![cfg(feature = "coreml-runtime")]

use std::collections::HashMap;
use std::fmt;

use log::debug;

use crate::GraphInfo;
use crate::backend_selection::DeviceType;
use crate::converters::CoremlMlProgramConverter;
use crate::converters::coreml_state::carried_state_pairs;
use crate::error::Error;
use crate::executors::coreml::{
    BundleCacheRequest, CompiledCoremlModel, CoremlByteInput, CoremlState, CoremlTensorBinding,
    CoremlTensorStorage, compile_model_cached, run_coreml_bytes, run_coreml_tensors,
};
use crate::graph::{DataType, WeightsToHash};
use crate::mlcontext::RustNNOptions;
use crate::mlcontext::{
    MLBackendBuilder, MLBackendContext, MLBackendGraph, MLGraph, MLNamedTensors, MLTensor,
    MLTensorDescriptor,
};
use crate::mlcontextoptions::{
    BackendStatistics, CoremlCompileRoute, CoremlFloat16Precision, CoremlOptions,
    CoremlTensorStatistics,
};
use crate::operators::Operation;

/// Number of bytes required to store a tensor described by `descriptor`.
fn tensor_byte_len(descriptor: &MLTensorDescriptor) -> usize {
    descriptor.rustnn_required_bytes()
}

/// Bind CoreML to the active tensor extents, not the graph's allocation bounds.
fn runtime_input_descriptor(
    graph_descriptor: &crate::graph::OperandDescriptor,
    shape: &[u64],
) -> crate::error::Result<crate::graph::OperandDescriptor> {
    let shape = shape
        .iter()
        .map(|&size| {
            u32::try_from(size)
                .map(crate::graph::Dimension::Static)
                .map_err(|_| Error::GraphDispatchError {
                    source: format!("runtime input dimension {size} exceeds u32::MAX").into(),
                })
        })
        .collect::<crate::error::Result<Vec<_>>>()?;
    Ok(crate::graph::OperandDescriptor {
        data_type: graph_descriptor.data_type,
        shape,
        pending_permutation: graph_descriptor.pending_permutation.clone(),
    })
}

/// Context-owned tensor storage; native arrays never alias distinct tensors.
#[derive(Debug)]
pub(crate) struct CoremlTensor {
    storage: CoremlTensorStorage,
}

/// A compiled CoreML model held by [`MLGraph`] (mirrors `OrtGraph`).
pub(crate) struct CoremlGraph {
    model: CompiledCoremlModel,
    output_backings_eligible: bool,
    /// The `MLState` carrying the graph's state pairs between dispatches; `None` for a
    /// stateless model.
    state: Option<CoremlState>,
}

impl CoremlGraph {
    pub(crate) fn load_diagnostics(&self) -> &crate::executors::coreml::CoremlLoadDiagnostics {
        self.model.load_diagnostics()
    }

    /// Replace the carried state with a fresh zero-initialized one. No-op without states.
    pub(crate) fn reset_state(&mut self) -> crate::error::Result<()> {
        if self.state.is_some() {
            self.state = Some(
                self.model
                    .new_state()
                    .map_err(|e| Error::GraphDispatchError { source: e.into() })?,
            );
        }
        Ok(())
    }
}

impl fmt::Debug for CoremlGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoremlGraph")
            .field("model", &self.model)
            .finish()
    }
}

/// Weight bytes from which a build converts its graph in place
/// ([`CoremlMlProgramConverter::convert_owned`]). Smaller graphs keep the borrowing
/// conversion, where the extra copies do not matter.
const IN_PLACE_CONVERSION_MIN_WEIGHT_BYTES: usize = 32 << 20;

pub(crate) struct CoremlBuilder {
    device_type: DeviceType,
    options: CoremlOptions,
}

impl fmt::Debug for CoremlBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoremlBuilder")
            .field("device_type", &self.device_type)
            .field("options", &self.options)
            .finish()
    }
}

impl<'context, 'builder> MLBackendBuilder<'context, 'builder> for CoremlBuilder {
    fn build(&mut self, graph_info: GraphInfo) -> crate::error::Result<MLGraph<'context>> {
        let output_backings_eligible = supports_output_backings(&graph_info);
        let float16_precision = self.options.float16_precision;
        let compile_route = self.options.compile_route;
        let pairs = carried_state_pairs(&graph_info, &self.options)
            .map_err(|e| Error::GraphBuildError { source: e.into() })?;
        let carried: Vec<(String, String)> = pairs
            .iter()
            .map(|pair| (pair.input_name(&graph_info), pair.output_name(&graph_info)))
            .collect();
        // The checks below read the graph as the caller built it, so take what they need
        // before a conversion that rewrites it.
        let has_inputs = !graph_info.input_operands.is_empty();
        let has_float16 = has_float16_operand(&graph_info);
        let in_memory_asset = supports_in_memory_asset(&graph_info);
        let graph_hash = self
            .options
            .compiled_bundle_cache
            .is_some()
            .then(|| graph_info.hash_identifier("coreml", WeightsToHash::All));
        // A graph with large weights is converted in place: the borrowing conversion holds
        // the weights three times (the graph, its rewritten clone and the weight file),
        // which a watch or a phone cannot afford for a language model. This build owns the
        // graph and reads only its descriptors afterwards. Input-free graphs keep the
        // borrowing conversion, whose constant-copy checks read the original constants.
        let weight_bytes: usize = graph_info
            .constant_operand_ids_to_handles
            .values()
            .map(|constant| constant.data.len())
            .sum();
        let in_place = has_inputs && weight_bytes >= IN_PLACE_CONVERSION_MIN_WEIGHT_BYTES;
        let mut graph_info = graph_info;
        let (model_data, weights_data) = if in_place {
            let (data, weights) = CoremlMlProgramConverter
                .convert_owned(&mut graph_info, float16_precision, &pairs)
                .map_err(|e| Error::GraphBuildError { source: e.into() })?;
            // Free the constants before the weight file comes back into memory.
            graph_info.constant_operand_ids_to_handles = Default::default();
            let weights = weights
                .map(crate::converters::WeightBlob::into_bytes)
                .transpose()
                .map_err(|e| Error::GraphBuildError { source: e.into() })?;
            (data, weights)
        } else {
            let converted = CoremlMlProgramConverter
                .convert_with_carried_state(&graph_info, float16_precision, &pairs)
                .map_err(|e| Error::GraphBuildError { source: e.into() })?;
            (converted.data, converted.weights_data)
        };
        // False for every graph with inputs, which is all the in-place conversion takes.
        let constant_copy_eligible = !in_place
            && CoremlMlProgramConverter::constant_copy_asset_eligible(&graph_info, &model_data);
        // Native float16 keeps the in-memory default with its reproduced URL cases.
        // Exact float16 was qualified through URL compilation: in memory, its widened
        // float16 subtraction loses NaN classes under a CPU and Neural Engine request,
        // and the A12 GPU flushes float16 subnormals when it widens a constant.
        // Data-free programs of proven constant copies stay in memory, where BNNS does
        // not crash on them. An input-free program with no float16 operand has nothing
        // for the exact lowering to change, and the URL compiler evaluates such a program
        // itself, so it follows the Native rule: through the URL compiler, iOS and tvOS 26
        // and 27 return 0 for WPT's data-free uint8 clamp that saturates to 255.
        let use_asset = match float16_precision {
            CoremlFloat16Precision::Exact if has_inputs || has_float16 => constant_copy_eligible,
            _ => in_memory_asset,
        };
        // The exporter loads from a URL too, so it needs the same proof under either lowering.
        let constant_copy_program =
            compile_route != CoremlCompileRoute::Native && constant_copy_eligible;
        // The compiled-bundle cache keeps the `.mlmodelc` of the URL route, so with the
        // cache enabled a program that would load in memory compiles from a URL instead.
        // Two classes keep the route chosen above, and with it their values: input-free
        // programs (the constant-copy and uint8 clamp cases above), and float16 graphs
        // under the native lowering, where URL compilation is known to differ from the
        // in-memory result (WPT float16 l2Pool2d with layout=nhwc returns inf). Either is
        // cached only when its own route is already a URL route, which the Rust export
        // route is for everything except the constant-copy programs.
        let cache_moves_route = self.options.compiled_bundle_cache.is_some()
            && has_inputs
            && !(float16_precision == CoremlFloat16Precision::Native && has_float16);
        let use_asset = use_asset && !cache_moves_route;
        // Core ML's in-memory asset cannot plan a stateful program ("Failed to build the
        // model execution plan using in-memory model with error code: -14", macOS 27.3,
        // for a two-operation recurrence as well as a language model); the URL compiler can.
        let use_asset = use_asset && carried.is_empty();
        let cache = self
            .options
            .compiled_bundle_cache
            .as_deref()
            .zip(graph_hash)
            .map(|(directory, graph_hash)| BundleCacheRequest {
                directory,
                graph_hash,
                float16_precision,
                carried_state: &carried,
            });
        let mut model = compile_model_cached(
            model_data,
            weights_data,
            self.device_type,
            use_asset,
            constant_copy_program,
            compile_route,
            cache,
        )
        .map_err(|e| Error::GraphBuildError { source: e.into() })?;
        // Every carried pair starts as zeros inside the model; `MLGraph::rustnn_reset_state`
        // recreates the state.
        let state = if carried.is_empty() {
            None
        } else {
            Some(
                model
                    .new_state()
                    .map_err(|e| Error::GraphBuildError { source: e.into() })?,
            )
        };
        model.record_carried_state_pairs(carried.clone());
        let mut graph = MLGraph::new(
            MLBackendGraph::CoremlModel(Box::new(CoremlGraph {
                model,
                output_backings_eligible,
                state,
            })),
            &graph_info,
        )?;
        // The pairs leave the dispatch contract: the model neither reads them as inputs nor
        // returns them as outputs.
        for (input, output) in &carried {
            graph.input_descriptors.remove(input);
            graph.output_descriptors.remove(output);
        }
        Ok(graph)
    }
}

/// A fixed output feature does not prove that the whole graph is static.
/// Dynamic intermediates can still make a proposed output backing unsafe.
fn supports_output_backings(graph: &GraphInfo) -> bool {
    graph.operands.iter().all(|operand| {
        operand
            .descriptor
            .shape
            .iter()
            .all(|dimension| matches!(dimension, crate::graph::Dimension::Static(_)))
    })
}

/// The exact float16 lowering differs from the native one only where a float16 operand
/// exists.
fn has_float16_operand(graph: &GraphInfo) -> bool {
    graph
        .operands
        .iter()
        .any(|operand| operand.descriptor.data_type == DataType::Float16)
}

/// CoreML's in-memory model compiler does not currently behave identically to
/// URL compilation for every MIL program. Keep the memory path as the default,
/// but use the established URL path for graphs with demonstrated correctness
/// differences.
fn supports_in_memory_asset(graph: &GraphInfo) -> bool {
    !graph.operations.iter().any(|operation| match operation {
        // MLModelAsset reports an invalid output feature shape when MIL gather
        // consumes a rank-0 index, although the URL compiler accepts it.
        Operation::Gather { indices, .. } => graph
            .operand(*indices)
            .is_some_and(|operand| operand.descriptor.shape.is_empty()),
        // The in-memory execution path loses int32 precision around 2^31 when
        // evaluating the typed `mul(x, -1)` used to lower WebNN neg.
        Operation::Neg { input, .. } => graph
            .operand(*input)
            .is_some_and(|operand| operand.descriptor.data_type == DataType::Int32),
        // The in-memory compiler produces different convTranspose2d results for
        // some padding/outputPadding combinations and quantized convTranspose2d
        // (WPT conv_transpose2d and qdq_subgraph); URL compilation matches WebNN.
        Operation::ConvTranspose2d { .. } => true,
        // Zero-epsilon instanceNormalization of tiny-variance inputs loses its
        // epsilon on the in-memory route (WPT instance-normalization-zero-epsilon).
        Operation::InstanceNormalization { options, .. } => options
            .as_ref()
            .is_some_and(|options| options.epsilon == 0.0),
        // Integer triangular subtraction is exact through URL compilation;
        // the memory path loses low bits of retained int32 values beyond 2^24.
        Operation::Triangular { input, options, .. } => {
            let upper = options
                .as_ref()
                .and_then(|options| options.upper)
                .unwrap_or(true);
            let diagonal = options
                .as_ref()
                .map(|options| options.diagonal)
                .unwrap_or(0);
            ((upper && diagonal > 0) || (!upper && diagonal < 0))
                && graph
                    .operand(*input)
                    .is_some_and(|operand| operand.descriptor.data_type == DataType::Int32)
        }
        _ => false,
    })
}

#[derive(Debug)]
pub(crate) struct CoremlContext {
    device_type: DeviceType,
    tensors: Vec<CoremlTensor>,
    options: CoremlOptions,
    statistics: CoremlTensorStatistics,
}

impl CoremlContext {
    pub(crate) fn new_from_device_type(
        device_type: DeviceType,
        options: Option<&RustNNOptions>,
    ) -> crate::error::Result<Self> {
        Ok(Self {
            device_type,
            tensors: Vec::new(),
            options: options.map(|o| o.coreml.clone()).unwrap_or_default(),
            statistics: CoremlTensorStatistics::default(),
        })
    }

    fn dispatch_native(
        &mut self,
        graph: &MLGraph,
        inputs: &MLNamedTensors,
        outputs: &MLNamedTensors,
    ) -> crate::error::Result<HashMap<String, Vec<u8>>> {
        let coreml_graph =
            graph
                .backend
                .as_coreml_model()
                .ok_or_else(|| Error::GraphDispatchError {
                    source: "MLGraph is not a CoreML model graph".into(),
                })?;
        let model = &coreml_graph.model;
        self.statistics.last_compute_units = model.compute_unit();
        let active = |descriptors: &HashMap<String, crate::graph::OperandDescriptor>,
                      bindings: &MLNamedTensors| {
            descriptors
                .iter()
                .map(|(name, descriptor)| {
                    let tensor =
                        bindings
                            .get(name.as_str())
                            .ok_or_else(|| Error::GraphDispatchError {
                                source: format!("missing tensor '{name}'").into(),
                            })?;
                    Ok((
                        name.clone(),
                        runtime_input_descriptor(descriptor, tensor.shape())?,
                    ))
                })
                .collect::<crate::error::Result<HashMap<_, _>>>()
        };
        let input_descriptors = active(&graph.input_descriptors, inputs)?;
        let output_descriptors = active(&graph.output_descriptors, outputs)?;
        fn bind<'a>(
            descriptors: &'a HashMap<String, crate::graph::OperandDescriptor>,
            tensors: &MLNamedTensors,
            storage: &'a [CoremlTensor],
        ) -> HashMap<String, CoremlTensorBinding<'a>> {
            descriptors
                .iter()
                .map(|(name, descriptor)| {
                    (
                        name.clone(),
                        CoremlTensorBinding {
                            storage: &storage[tensors[name.as_str()].id].storage,
                            descriptor,
                        },
                    )
                })
                .collect::<HashMap<_, _>>()
        }
        let native_inputs = bind(&input_descriptors, inputs, &self.tensors);
        let native_outputs = bind(&output_descriptors, outputs, &self.tensors);
        run_coreml_tensors(
            model,
            &native_inputs,
            &native_outputs,
            self.options.output_backings && coreml_graph.output_backings_eligible,
            coreml_graph.state.as_ref(),
            &mut self.statistics,
        )
        .map_err(|e| Error::GraphDispatchError { source: e.into() })
    }
}

impl<'context> MLBackendContext<'context> for CoremlContext {
    fn backend_statistics(&self) -> Option<BackendStatistics> {
        Some(BackendStatistics::Coreml(self.statistics))
    }
    fn accelerated(&self) -> bool {
        self.device_type != DeviceType::Cpu
    }

    fn create_builder<'builder>(
        &mut self,
    ) -> crate::error::Result<Box<dyn MLBackendBuilder<'context, 'builder> + 'builder>>
    where
        'context: 'builder,
    {
        Ok(Box::new(CoremlBuilder {
            device_type: self.device_type,
            options: self.options.clone(),
        }))
    }

    fn create_tensor(&mut self, descriptor: &MLTensorDescriptor) -> crate::error::Result<MLTensor> {
        let n = tensor_byte_len(descriptor);
        let storage =
            CoremlTensorStorage::new(descriptor.data_type(), n, self.options.reuse_tensor_storage)
                .map_err(|e| Error::TensorCreationError {
                    source: e.into(),
                    descriptor: descriptor.clone(),
                })?;
        self.statistics.native_allocations += u64::from(storage.is_native());
        self.tensors.push(CoremlTensor { storage });
        Ok(MLTensor {
            id: self.tensors.len() - 1,
            constant: false,
            descriptor: descriptor.clone(),
        })
    }

    fn create_constant_tensor(
        &mut self,
        descriptor: &MLTensorDescriptor,
        input_data: &[u8],
    ) -> crate::error::Result<MLTensor> {
        let mut tensor = self.create_tensor(descriptor)?;
        tensor.constant = true;
        self.write_tensor(&tensor, input_data)
            .map_err(|e| Error::TensorCreationError {
                source: e.into(),
                descriptor: descriptor.clone(),
            })?;
        Ok(tensor)
    }

    fn read_tensor(&mut self, tensor: &MLTensor, array: &mut [u8]) -> crate::error::Result<()> {
        let logical = tensor_byte_len(tensor.descriptor());
        if array.len() < logical {
            return Err(Error::TensorReadError {
                source: format!(
                    "buffer too small: need {} logical bytes, got {}",
                    logical,
                    array.len()
                )
                .into(),
                tensor: tensor.clone(),
            });
        }
        self.tensors[tensor.id]
            .storage
            .read(&mut array[..logical])
            .map_err(|e| Error::TensorReadError {
                source: e.into(),
                tensor: tensor.clone(),
            })?;
        self.statistics.host_read_bytes += logical as u64;
        Ok(())
    }

    fn write_tensor(&mut self, tensor: &MLTensor, array: &[u8]) -> crate::error::Result<()> {
        self.tensors[tensor.id]
            .storage
            .write(array)
            .map_err(|e| Error::TensorWriteError {
                source: e.into(),
                tensor: tensor.clone(),
            })?;
        self.statistics.host_write_bytes += array.len() as u64;
        Ok(())
    }

    fn dispatch(
        &mut self,
        graph: &mut MLGraph,
        inputs: &MLNamedTensors,
        outputs: &MLNamedTensors,
    ) -> crate::error::Result<()> {
        // Gather raw-byte inputs keyed by feature name, then run; the borrow of
        // `self.tensors` is released before we write outputs back.
        let proven_copy_outputs = graph
            .backend
            .as_coreml_model()
            .ok_or_else(|| Error::GraphDispatchError {
                source: "MLGraph is not a CoreML model graph".into(),
            })?
            .model
            .proven_copy_output_count();
        let out_bytes = if self.options.reuse_tensor_storage {
            self.dispatch_native(graph, inputs, outputs)?
        } else {
            let coreml_graph =
                graph
                    .backend
                    .as_coreml_model()
                    .ok_or_else(|| Error::GraphDispatchError {
                        source: "MLGraph is not a CoreML model graph".into(),
                    })?;

            let runtime_descriptors = graph
                .input_descriptors
                .iter()
                .map(|(name, descriptor)| {
                    let tensor =
                        inputs
                            .get(name.as_str())
                            .ok_or_else(|| Error::GraphDispatchError {
                                source: format!("missing input '{name}' for CoreML dispatch")
                                    .into(),
                            })?;
                    Ok((
                        name.clone(),
                        runtime_input_descriptor(descriptor, tensor.shape())?,
                    ))
                })
                .collect::<crate::error::Result<HashMap<_, _>>>()?;

            let mut byte_inputs: HashMap<String, CoremlByteInput> =
                HashMap::with_capacity(graph.input_descriptors.len());
            for (name, descriptor) in &runtime_descriptors {
                let tensor =
                    inputs
                        .get(name.as_str())
                        .ok_or_else(|| Error::GraphDispatchError {
                            source: format!("missing input '{name}' for CoreML dispatch").into(),
                        })?;
                // OperandDescriptor uses checked usize arithmetic, including on
                // arm64_32; do not truncate a u64 element count before checking.
                let logical =
                    descriptor
                        .byte_length()
                        .ok_or_else(|| Error::GraphDispatchError {
                            source: format!("input '{name}': cannot compute byte length").into(),
                        })?;
                let full = self.tensors[tensor.id]
                    .storage
                    .host()
                    .map_err(|e| Error::GraphDispatchError { source: e.into() })?;
                let bytes = full
                    .get(..logical)
                    .ok_or_else(|| Error::GraphDispatchError {
                        source: format!(
                            "input '{name}': tensor buffer shorter than logical size ({logical} bytes)"
                        )
                        .into(),
                    })?;
                debug!(
                    target: "rustnn::backends::coreml",
                    "dispatch input '{}' tensor_id={} shape={:?} logical_bytes={}",
                    name,
                    tensor.id,
                    tensor.shape(),
                    logical
                );
                byte_inputs.insert(
                    name.clone(),
                    CoremlByteInput {
                        data: bytes,
                        descriptor,
                    },
                );
            }

            self.statistics.last_compute_units = coreml_graph.model.compute_unit();
            self.statistics.input_copy_bytes += byte_inputs
                .values()
                .map(|i| i.data.len() as u64)
                .sum::<u64>();
            let result = run_coreml_bytes(
                &coreml_graph.model,
                &byte_inputs,
                &graph.output_descriptors,
                coreml_graph.state.as_ref(),
            )
            .map_err(|e| Error::GraphDispatchError { source: e.into() })?;
            self.statistics.output_copy_bytes +=
                result.values().map(|b| b.len() as u64).sum::<u64>();
            result
        };

        for (&name, ml_tensor) in outputs.iter() {
            if self.tensors[ml_tensor.id].storage.is_native() {
                continue;
            }
            let data = out_bytes
                .get(name)
                .ok_or_else(|| Error::GraphDispatchError {
                    source: format!("model did not produce output '{name}'").into(),
                })?;
            let logical = tensor_byte_len(ml_tensor.descriptor());

            // The executor converts to the graph's declared WebNN dtype,
            // including sign/zero extension of CoreML's Int32 proxies.
            let effective = data.as_slice();

            // Do not silently truncate a maximum-sized result to an active
            // output binding: successful dispatch must return the exact size.
            if effective.len() != logical {
                return Err(Error::GraphDispatchError {
                    source: format!(
                        "output '{name}': CoreML produced {} bytes, descriptor expects {logical}",
                        data.len()
                    )
                    .into(),
                });
            }
            self.tensors[ml_tensor.id]
                .storage
                .write(effective)
                .map_err(|e| Error::GraphDispatchError { source: e.into() })?;
        }
        // Count logical copies only after the whole dispatch succeeds, in all
        // storage modes. An arithmetic-derived alias is not a proven source copy.
        self.statistics.proven_copy_outputs += proven_copy_outputs;
        Ok(())
    }

    fn rustnn_resize_tensor(
        &mut self,
        tensor: &mut MLTensor,
        new_shape: &[u64],
    ) -> crate::error::Result<()> {
        let mut new_desc = tensor.descriptor().clone();
        new_desc.set_shape(new_shape.to_vec());
        let new_bytes = new_desc.rustnn_required_bytes();
        let allocated = self.tensors[tensor.id]
            .storage
            .reserve(new_bytes, true)
            .map_err(|e| Error::GraphDispatchError { source: e.into() })?;
        self.statistics.native_allocations += u64::from(allocated);
        tensor.descriptor = new_desc;
        Ok(())
    }

    fn rustnn_set_tensor_capacity(
        &mut self,
        tensor: &mut MLTensor,
        max_shape: &[u64],
    ) -> crate::error::Result<()> {
        let bits = tensor.data_type().rustnn_element_size_bits();
        let elements: u64 = max_shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::GraphDispatchError {
                source: "rustnn_set_tensor_capacity: shape element count overflow".into(),
            })?;
        let new_bytes = usize::try_from(elements)
            .ok()
            .and_then(|elements| elements.checked_mul(bits))
            .and_then(|b| b.checked_add(7))
            .map(|b| b / 8)
            .ok_or_else(|| Error::GraphDispatchError {
                source: "rustnn_set_tensor_capacity: byte length overflow".into(),
            })?;
        let allocated = self.tensors[tensor.id]
            .storage
            .reserve(new_bytes.max(1), false)
            .map_err(|e| Error::GraphDispatchError { source: e.into() })?;
        self.statistics.native_allocations += u64::from(allocated);
        Ok(())
    }
}

#[cfg(test)]
mod test {
    #[test]
    fn output_backings_require_static_intermediates_as_well_as_inputs_and_outputs() {
        use crate::graph::{
            DataType, Dimension, DynamicDimension, GraphInfo, Operand, OperandDescriptor,
            OperandKind,
        };

        let mut graph = GraphInfo {
            operands: [
                OperandKind::Input,
                OperandKind::Intermediate,
                OperandKind::Output,
            ]
            .into_iter()
            .map(|kind| Operand {
                kind,
                name: None,
                descriptor: OperandDescriptor {
                    data_type: DataType::Float32,
                    shape: vec![Dimension::Static(1)],
                    pending_permutation: vec![],
                },
            })
            .collect(),
            input_operands: vec![0],
            output_operands: vec![2],
            ..Default::default()
        };
        assert!(super::supports_output_backings(&graph));
        for index in 0..graph.operands.len() {
            for name in ["sequence", ""] {
                // Even max_size=1 is a dynamic dimension, not a static proof.
                graph.operands[index].descriptor.shape[0] = Dimension::Dynamic(DynamicDimension {
                    name: name.into(),
                    max_size: 1,
                });
                assert!(!super::supports_output_backings(&graph));
                graph.operands[index].descriptor.shape[0] = Dimension::Static(1);
            }
        }
        for operand in &mut graph.operands {
            operand.descriptor.shape.clear();
        }
        assert!(super::supports_output_backings(&graph));
    }

    use crate::executors::coreml::CoremlLoadRoute;
    use crate::mlcontext::{
        Backend, LoadDiagnostics, MLContext, MLContextOptions, MLGraph, MLNamedOperands,
        MLNamedTensors, MLOperandDescriptor, MLPowerPreference, MLTensorDescriptor,
    };
    use crate::mlgraphbuilder::MLGraphBuilder;
    use crate::operator_enums::MLOperandDataType;

    /// Build a context backed by CoreML. Returns `None` (test skipped) if no
    /// accelerated backend is available on this machine.
    fn coreml_context<'a>() -> Option<MLContext<'a>> {
        coreml_context_with(crate::mlcontext::CoremlFloat16Precision::Native)
    }

    fn coreml_context_with<'a>(
        precision: crate::mlcontext::CoremlFloat16Precision,
    ) -> Option<MLContext<'a>> {
        let mut options = crate::mlcontext::RustNNOptions::default();
        options.coreml.float16_precision = precision;
        let context = MLContext::create(
            &MLContextOptions::new(MLPowerPreference::Default, true)
                .with_rustnn_backend_hint(Backend::Coreml)
                .with_rustnn_options(options),
        );
        match context {
            Ok(ctx) => Some(ctx),
            Err(crate::error::Error::NoBackendAvailableForBackendHint { .. }) => None,
            Err(e) => panic!("unexpected context creation error: {e:?}"),
        }
    }

    #[test]
    fn compile_route_follows_the_float16_lowering() {
        use crate::executors::coreml::CoremlLoadRoute;
        use crate::mlcontext::{CoremlFloat16Precision, LoadDiagnostics};
        for precision in [
            CoremlFloat16Precision::Native,
            CoremlFloat16Precision::Exact,
        ] {
            for dtype in [
                MLOperandDataType::Float16,
                MLOperandDataType::Float32,
                MLOperandDataType::Int32,
            ] {
                let Some(mut context) = coreml_context_with(precision) else {
                    return;
                };
                let mut builder = MLGraphBuilder::new(&mut context).unwrap();
                let input = builder
                    .input("input", &MLOperandDescriptor::new(dtype, vec![11]))
                    .unwrap();
                let output = builder.relu(input).unwrap();
                let graph = builder
                    .build(&MLNamedOperands::from([("result", output)]))
                    .unwrap();
                let Some(LoadDiagnostics::Coreml(diagnostic)) = graph.rustnn_load_diagnostics()
                else {
                    panic!("missing CoreML load diagnostics")
                };
                let expected = if precision == CoremlFloat16Precision::Exact {
                    CoremlLoadRoute::CompiledUrl
                } else {
                    CoremlLoadRoute::InMemoryAsset
                };
                assert_eq!(diagnostic.route, expected, "{precision:?} {dtype:?}");
            }
        }
    }

    /// Input-free programs keep the exact lowering's URL route only for float16 work. WPT
    /// mlNumber "cast float to integer overflows" (a uint8 constant clamped with minValue
    /// 1000) returns 0 through the URL compiler on iOS and tvOS 26 and 27, and 255 in memory;
    /// a float16 constant widened to float32 loses its subnormals in memory on the A12 GPU.
    #[test]
    fn input_free_exact_programs_keep_the_url_route_only_for_float16_work() {
        use crate::executors::coreml::CoremlLoadRoute;
        use crate::mlcontext::CoremlFloat16Precision;
        use crate::operator_options::MLClampOptions;
        for precision in [
            CoremlFloat16Precision::Native,
            CoremlFloat16Precision::Exact,
        ] {
            let Some(mut context) = coreml_context_with(precision) else {
                return;
            };
            {
                let mut builder = MLGraphBuilder::new(&mut context).unwrap();
                let constant = builder
                    .constant_from_bytes(
                        &MLOperandDescriptor::new(MLOperandDataType::Uint8, vec![4]),
                        vec![255, 127, 5, 0],
                    )
                    .unwrap();
                let output = builder
                    .clamp_with_options(
                        constant,
                        MLClampOptions {
                            min_value: Some(serde_json::json!(1000)),
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let graph = builder
                    .build(&MLNamedOperands::from([("result", output)]))
                    .unwrap();
                assert_eq!(
                    load_route(&graph),
                    CoremlLoadRoute::InMemoryAsset,
                    "{precision:?} uint8 clamp"
                );
            }
            let mut builder = MLGraphBuilder::new(&mut context).unwrap();
            let half = builder
                .constant_from_bytes(
                    &MLOperandDescriptor::new(MLOperandDataType::Float16, vec![4]),
                    [0x03ff_u16, 0x0001, 0x3c00, 0x8001]
                        .into_iter()
                        .flat_map(u16::to_le_bytes)
                        .collect(),
                )
                .unwrap();
            let wide = builder.cast(half, MLOperandDataType::Float32).unwrap();
            let graph = builder
                .build(&MLNamedOperands::from([("result", wide)]))
                .unwrap();
            let expected = if precision == CoremlFloat16Precision::Exact {
                CoremlLoadRoute::CompiledUrl
            } else {
                CoremlLoadRoute::InMemoryAsset
            };
            assert_eq!(
                load_route(&graph),
                expected,
                "{precision:?} float16 widening"
            );
        }
    }

    #[test]
    fn url_compilation_is_limited_to_reproduced_route_differences() {
        use crate::graph::{
            DataType, GraphInfo, Operand, OperandDescriptor, OperandKind, to_dimension_vector,
        };
        use crate::operator_options::{MLConvTranspose2dOptions, MLInstanceNormalizationOptions};
        use crate::operators::Operation;
        let operand = |shape: &[u32]| Operand {
            kind: OperandKind::Input,
            name: Some("input".into()),
            descriptor: OperandDescriptor {
                data_type: DataType::Float32,
                shape: to_dimension_vector(shape),
                pending_permutation: vec![],
            },
        };
        let graph = |operation| GraphInfo {
            operands: vec![operand(&[1, 2, 2, 2]), operand(&[1, 2, 2, 2])],
            operations: vec![operation],
            ..Default::default()
        };
        for (epsilon, url) in [(0.0, true), (1e-5, false)] {
            let instance = graph(Operation::InstanceNormalization {
                input: 0,
                options: Some(MLInstanceNormalizationOptions {
                    epsilon,
                    ..Default::default()
                }),
                outputs: vec![1],
            });
            assert_eq!(
                super::supports_in_memory_asset(&instance),
                !url,
                "{epsilon}"
            );
        }
        let transpose = graph(Operation::ConvTranspose2d {
            input: 0,
            filter: 1,
            options: Some(MLConvTranspose2dOptions::default()),
            outputs: vec![2],
        });
        assert!(!super::supports_in_memory_asset(&transpose));
        let relu = graph(Operation::Relu {
            input: 0,
            options: None,
            outputs: vec![1],
        });
        assert!(super::supports_in_memory_asset(&relu));
    }

    #[test]
    fn triangular_url_compilation_is_limited_to_excluded_main_int32() {
        use crate::graph::{
            DataType, GraphInfo, Operand, OperandDescriptor, OperandKind, to_dimension_vector,
        };
        use crate::operator_options::MLTriangularOptions;
        use crate::operators::Operation;

        for dtype in [DataType::Float16, DataType::Float32, DataType::Int32] {
            for upper in [false, true] {
                for diagonal in [-1, 0, 1] {
                    let graph = GraphInfo {
                        operands: vec![Operand {
                            kind: OperandKind::Input,
                            name: Some("input".into()),
                            descriptor: OperandDescriptor {
                                data_type: dtype,
                                shape: to_dimension_vector(&[3, 3]),
                                pending_permutation: vec![],
                            },
                        }],
                        operations: vec![Operation::Triangular {
                            input: 0,
                            options: Some(MLTriangularOptions {
                                upper: Some(upper),
                                diagonal,
                                ..Default::default()
                            }),
                            outputs: vec![1],
                        }],
                        ..Default::default()
                    };
                    let needs_url = dtype == DataType::Int32
                        && ((upper && diagonal > 0) || (!upper && diagonal < 0));
                    assert_eq!(
                        super::supports_in_memory_asset(&graph),
                        !needs_url,
                        "{dtype:?}, upper={upper}, diagonal={diagonal}"
                    );
                }
            }
        }
    }

    #[test]
    fn coreml_graph_and_compiled_model_are_send() {
        fn assert_send<T: Send>() {}
        assert_send::<super::CoremlGraph>();
        assert_send::<crate::executors::coreml::CompiledCoremlModel>();
    }

    #[test]
    fn runtime_descriptor_checks_dimensions_and_byte_length() {
        use crate::graph::{DataType, OperandDescriptor, to_dimension_vector};
        let descriptor = OperandDescriptor {
            data_type: DataType::Float32,
            shape: to_dimension_vector(&[8, 4]),
            pending_permutation: vec![1, 0],
        };
        let active = super::runtime_input_descriptor(&descriptor, &[2, 4]).unwrap();
        assert_eq!(active.shape, to_dimension_vector(&[2, 4]));
        assert_eq!(active.byte_length(), Some(32));
        assert_eq!(active.pending_permutation, descriptor.pending_permutation);
        assert!(super::runtime_input_descriptor(&descriptor, &[u64::from(u32::MAX) + 1]).is_err());
        let overflowing = super::runtime_input_descriptor(
            &descriptor,
            &[u64::from(u32::MAX), u64::from(u32::MAX), 4],
        )
        .unwrap();
        assert_eq!(overflowing.byte_length(), None);
        let scalar = super::runtime_input_descriptor(&descriptor, &[]).unwrap();
        assert_eq!(scalar.byte_length(), Some(4));
    }

    #[cfg(feature = "dynamic-inputs")]
    fn check_dynamic_gather_dispatch(op_name: &str) {
        use crate::graph::{
            DataType, Dimension, DynamicDimension, Operand, OperandDescriptor, OperandKind,
        };
        use crate::operators::Operation;

        let dim = Dimension::Dynamic(DynamicDimension {
            name: "count".into(),
            max_size: 4,
        });
        let index_shape = if op_name == "gather" {
            vec![dim.clone()]
        } else {
            vec![dim.clone(), Dimension::Static(2)]
        };
        let output_shape = if op_name == "gatherND" {
            vec![dim]
        } else {
            vec![dim, Dimension::Static(2)]
        };
        let operation = match op_name {
            "gather" => Operation::Gather {
                input: 0,
                indices: 1,
                batch_dimensions: None,
                options: None,
                outputs: vec![2],
            },
            "gatherElements" => Operation::GatherElements {
                input: 0,
                indices: 1,
                batch_dimensions: None,
                options: None,
                outputs: vec![2],
            },
            "gatherND" => Operation::GatherND {
                input: 0,
                indices: 1,
                options: None,
                outputs: vec![2],
            },
            _ => unreachable!(),
        };
        let operand = |name: &str, kind, data_type, shape| Operand {
            name: Some(name.into()),
            kind,
            descriptor: OperandDescriptor {
                data_type,
                shape,
                pending_permutation: vec![],
            },
        };
        let graph_info = crate::GraphInfo {
            operands: vec![
                operand(
                    "table",
                    OperandKind::Input,
                    DataType::Float32,
                    crate::graph::to_dimension_vector(&[4, 2]),
                ),
                operand("indices", OperandKind::Input, DataType::Int64, index_shape),
                operand(
                    "result",
                    OperandKind::Output,
                    DataType::Float32,
                    output_shape,
                ),
            ],
            operations: vec![operation],
            input_operands: vec![0, 1],
            output_operands: vec![2],
            ..Default::default()
        };
        let mut context = MLContext::create(
            &MLContextOptions::new(MLPowerPreference::Default, false)
                .with_rustnn_backend_hint(Backend::Coreml),
        )
        .unwrap();
        let mut graph = MLGraphBuilder::new(&mut context)
            .unwrap()
            .build_graph_info(graph_info)
            .unwrap();
        let table = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4, 2]).to_writable(),
            )
            .unwrap();
        context
            .write_tensor(&table, &[10.0f32, 11., 20., 21., 30., 31., 40., 41.])
            .unwrap();
        let (all_indices, all_expected): (&[i64], &[f32]) = match op_name {
            "gather" => (
                &[0, -1, 100, -100],
                &[10., 11., 40., 41., 40., 41., 10., 11.],
            ),
            "gatherElements" => (
                &[0, -1, -1, 0, 100, -100, -100, 100],
                &[10., 41., 40., 11., 40., 11., 10., 41.],
            ),
            "gatherND" => (&[0, -1, -1, 0, 100, -100, -100, 100], &[11., 40., 40., 11.]),
            _ => unreachable!(),
        };
        // Reuse one compiled model while growing and shrinking active dimensions.
        // Each dispatch binds fresh, immutable-shape MLTensors.
        for count in [1u64, 4, 2, 1] {
            let index_shape = if op_name == "gather" {
                vec![count]
            } else {
                vec![count, 2]
            };
            let output_shape = if op_name == "gatherND" {
                vec![count]
            } else {
                vec![count, 2]
            };
            let index_count = index_shape.iter().product::<u64>() as usize;
            let output_count = output_shape.iter().product::<u64>() as usize;
            let indices = context
                .create_tensor(
                    &MLTensorDescriptor::new(MLOperandDataType::Int64, index_shape).to_writable(),
                )
                .unwrap();
            let output = context
                .create_tensor(
                    &MLTensorDescriptor::new(MLOperandDataType::Float32, output_shape.clone())
                        .to_readable(),
                )
                .unwrap();
            context
                .write_tensor(&indices, &all_indices[..index_count])
                .unwrap();
            context
                .dispatch(
                    &mut graph,
                    &MLNamedTensors::from([("table", &table), ("indices", &indices)]),
                    &MLNamedTensors::from([("result", &output)]),
                )
                .unwrap();
            let mut result = vec![f32::NAN; output_count];
            context.read_tensor(&output, &mut result).unwrap();
            assert_eq!(output.shape(), output_shape);
            assert_eq!(
                result,
                all_expected[..output_count],
                "{op_name} active count {count}"
            );
        }
    }

    #[cfg(feature = "dynamic-inputs")]
    #[test]
    fn coreml_dynamic_gather_dispatch() {
        check_dynamic_gather_dispatch("gather");
    }

    #[cfg(feature = "dynamic-inputs")]
    #[test]
    fn coreml_dynamic_gather_elements_dispatch() {
        check_dynamic_gather_dispatch("gatherElements");
    }

    #[cfg(feature = "dynamic-inputs")]
    #[test]
    fn coreml_dynamic_gather_nd_dispatch() {
        check_dynamic_gather_dispatch("gatherND");
    }

    #[test]
    fn coreml_scalar_gather_returns_scalar_values() {
        for constant_index in [false, true] {
            let mut context = MLContext::create(
                &MLContextOptions::new(MLPowerPreference::Default, false)
                    .with_rustnn_backend_hint(Backend::Coreml),
            )
            .unwrap();
            let mut builder = MLGraphBuilder::new(&mut context).unwrap();
            let data_desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![3]);
            let index_desc = MLOperandDescriptor::new(MLOperandDataType::Int32, vec![]);
            let data = builder.input("data", &data_desc).unwrap();
            let index = if constant_index {
                builder.constant_from_slice(&index_desc, &[-1i32]).unwrap()
            } else {
                builder.input("index", &index_desc).unwrap()
            };
            let result = builder.gather(data, index).unwrap();
            let mut graph = builder
                .build(&MLNamedOperands::from([("result", result)]))
                .unwrap();
            let data = context
                .create_tensor(
                    &MLTensorDescriptor::from_operand_descriptor(&data_desc).to_writable(),
                )
                .unwrap();
            let index = context
                .create_tensor(
                    &MLTensorDescriptor::from_operand_descriptor(&index_desc).to_writable(),
                )
                .unwrap();
            let result = context
                .create_tensor(
                    &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![]).to_readable(),
                )
                .unwrap();
            context.write_tensor(&data, &[10.0f32, 20., 30.]).unwrap();
            let cases: &[(i32, f32)] = if constant_index {
                &[(-1, 30.)]
            } else {
                &[(0, 10.), (2, 30.), (-1, 30.), (-100, 10.), (100, 30.)]
            };
            for &(value, expected) in cases {
                context.write_tensor(&index, &value.to_le_bytes()).unwrap();
                let inputs = if constant_index {
                    MLNamedTensors::from([("data", &data)])
                } else {
                    MLNamedTensors::from([("data", &data), ("index", &index)])
                };
                context
                    .dispatch(
                        &mut graph,
                        &inputs,
                        &MLNamedTensors::from([("result", &result)]),
                    )
                    .unwrap();
                let mut bytes = [0u8; 4];
                context.read_tensor(&result, &mut bytes).unwrap();
                assert!(result.shape().is_empty());
                assert_eq!(f32::from_le_bytes(bytes), expected, "scalar index {value}");
            }
        }
    }

    #[test]
    fn coreml_relu_add_f32() {
        crate::instrumentation::test_support::init_subscriber();
        let Some(mut context) = coreml_context() else {
            return;
        };

        let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, [2, 2].to_vec());

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let a = builder.input("a", &desc).unwrap();
        let b = builder.input("b", &desc).unwrap();
        let a = builder.relu(a).unwrap();
        let output = builder.add(a, b).unwrap();
        let mut outputs = MLNamedOperands::new();
        outputs.insert("out", output);
        let mut graph = builder.build(&outputs).unwrap();

        let mut io_desc = MLTensorDescriptor::from_operand_descriptor(&desc);
        io_desc.set_writable(true);
        io_desc.set_readable(true);

        let a = context.create_tensor(&io_desc).unwrap();
        let b = context.create_tensor(&io_desc).unwrap();
        let out = context.create_tensor(&io_desc).unwrap();

        // relu(-1, 2, -3, 4) = (0, 2, 0, 4); + (1,1,1,1) = (1, 3, 1, 5)
        context.write_tensor(&a, &[-1.0f32, 2., -3., 4.]).unwrap();
        context.write_tensor(&b, &[1.0f32, 1., 1., 1.]).unwrap();

        let mut inputs = MLNamedTensors::new();
        inputs.insert("a", &a);
        inputs.insert("b", &b);
        let mut out_bindings = MLNamedTensors::new();
        out_bindings.insert("out", &out);

        context
            .dispatch(&mut graph, &inputs, &out_bindings)
            .unwrap();

        let mut result = vec![0.0f32; 4];
        context.read_tensor(&out, &mut result).unwrap();
        assert_eq!(result, &[1.0f32, 3., 1., 5.]);
    }

    /// A graph with inputs and at least 32 MiB of constants builds through the in-place
    /// conversion: the transpose of the weight folds in the build's own graph, the weight
    /// file goes through a temporary file, and the constants are dropped before it is read
    /// back. A one-hot `x` reads one column of the weight back exactly.
    #[test]
    fn a_build_with_large_weights_converts_in_place() {
        let (rows, depth) = (4160usize, 2048usize);
        assert!(rows * depth * 4 >= super::IN_PLACE_CONVERSION_MIN_WEIGHT_BYTES);
        // Quarter steps below 250 are exact in float16 as well as float32.
        let value = |row: usize, column: usize| ((row * 7 + column * 3) % 1000) as f32 * 0.25;
        let Some(mut context) = coreml_context() else {
            return;
        };

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let x = builder
            .input(
                "x",
                &MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1, depth as u64]),
            )
            .unwrap();
        let mut bytes = Vec::with_capacity(rows * depth * 4);
        for row in 0..rows {
            for column in 0..depth {
                bytes.extend_from_slice(&value(row, column).to_le_bytes());
            }
        }
        let weight = builder
            .constant_from_bytes(
                &MLOperandDescriptor::new(
                    MLOperandDataType::Float32,
                    vec![rows as u64, depth as u64],
                ),
                bytes,
            )
            .unwrap();
        let weight = builder.transpose(weight).unwrap();
        let y = builder.matmul(x, weight).unwrap();
        let mut graph = builder.build(&MLNamedOperands::from([("y", y)])).unwrap();

        let x = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, depth as u64])
                    .to_writable(),
            )
            .unwrap();
        let y = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, rows as u64])
                    .to_readable(),
            )
            .unwrap();
        for column in [0, 1, depth - 1] {
            let mut one_hot = vec![0.0f32; depth];
            one_hot[column] = 1.0;
            context.write_tensor(&x, &one_hot).unwrap();
            context
                .dispatch(
                    &mut graph,
                    &MLNamedTensors::from([("x", &x)]),
                    &MLNamedTensors::from([("y", &y)]),
                )
                .unwrap();
            let mut result = vec![f32::NAN; rows];
            context.read_tensor(&y, &mut result).unwrap();
            let expected: Vec<f32> = (0..rows).map(|row| value(row, column)).collect();
            assert_eq!(result, expected, "column {column}");
        }
    }

    fn load_route(graph: &MLGraph<'_>) -> CoremlLoadRoute {
        let Some(LoadDiagnostics::Coreml(diagnostics)) = graph.rustnn_load_diagnostics() else {
            panic!("CoreML graph did not report load diagnostics");
        };
        diagnostics.route
    }

    #[test]
    fn coreml_in_memory_model_dispatch_and_drop_on_another_thread() {
        crate::instrumentation::test_support::init_subscriber();
        let Some(mut context) = coreml_context() else {
            return;
        };

        let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, [4].to_vec());
        let expected = [11.0f32, 22., 33., 44.];
        let mut graph = {
            let mut builder = MLGraphBuilder::new(&mut context).unwrap();
            // Only proven constant copies use the asset route after typed
            // arithmetic boundaries move to URL compilation. This also moves
            // the retained constant owner and feature bindings across threads.
            let constant = builder
                .constant_from_bytes(&desc, bytemuck::cast_slice(&expected).to_vec())
                .unwrap();
            let out = builder.identity(constant).unwrap();
            let mut outputs = MLNamedOperands::new();
            outputs.insert("out", out);
            builder.build(&outputs).unwrap()
        };
        assert_eq!(load_route(&graph), CoremlLoadRoute::InMemoryAsset);

        let mut io_desc = MLTensorDescriptor::from_operand_descriptor(&desc);
        io_desc.set_writable(true);
        io_desc.set_readable(true);
        let out = context.create_tensor(&io_desc).unwrap();

        // Moving the context, graph and tensors into the closure only compiles
        // while they are `Send`; the model is released on this thread.
        let result = std::thread::spawn(move || {
            context
                .dispatch(
                    &mut graph,
                    &MLNamedTensors::new(),
                    &MLNamedTensors::from([("out", &out)]),
                )
                .unwrap();
            let mut result = vec![0.0f32; 4];
            context.read_tensor(&out, &mut result).unwrap();
            result
        })
        .join()
        .unwrap();
        assert_eq!(result, expected);
    }

    /// Same lifecycle for the compiled-URL route (int32 neg selects it),
    /// including the temporary `.mlmodelc` cleanup on the receiving thread.
    #[test]
    #[cfg(not(feature = "trtx-runtime"))]
    fn coreml_url_model_dispatch_and_drop_on_another_thread() {
        crate::instrumentation::test_support::init_subscriber();
        let Some(mut context) = coreml_context() else {
            return;
        };

        let desc = MLOperandDescriptor::new(MLOperandDataType::Int32, [4].to_vec());
        let mut graph = {
            let mut builder = MLGraphBuilder::new(&mut context).unwrap();
            let x = builder.input("x", &desc).unwrap();
            let out = builder.neg(x).unwrap();
            let mut outputs = MLNamedOperands::new();
            outputs.insert("out", out);
            builder.build(&outputs).unwrap()
        };
        assert_eq!(load_route(&graph), CoremlLoadRoute::CompiledUrl);

        let mut io_desc = MLTensorDescriptor::from_operand_descriptor(&desc);
        io_desc.set_writable(true);
        io_desc.set_readable(true);
        let x = context.create_tensor(&io_desc).unwrap();
        let out = context.create_tensor(&io_desc).unwrap();
        context.write_tensor(&x, &[1i32, -2, 3, -4]).unwrap();

        let result = std::thread::spawn(move || {
            context
                .dispatch(
                    &mut graph,
                    &MLNamedTensors::from([("x", &x)]),
                    &MLNamedTensors::from([("out", &out)]),
                )
                .unwrap();
            let mut result = vec![0i32; 4];
            context.read_tensor(&out, &mut result).unwrap();
            result
        })
        .join()
        .unwrap();
        assert_eq!(result, [-1, 2, -3, 4]);
    }

    #[test]
    fn coreml_not_equal_uint8_promotes_inputs_and_executes() {
        crate::instrumentation::test_support::init_subscriber();
        let Some(mut context) = coreml_context() else {
            return;
        };

        let desc = MLOperandDescriptor::new(MLOperandDataType::Uint8, vec![5]);
        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let a = builder.input("a", &desc).unwrap();
        let b = builder.input("b", &desc).unwrap();
        let output = builder.not_equal(a, b).unwrap();
        let mut outputs = MLNamedOperands::new();
        outputs.insert("out", output);
        let mut graph = builder.build(&outputs).unwrap();

        let mut io_desc = MLTensorDescriptor::from_operand_descriptor(&desc);
        io_desc.set_writable(true);
        io_desc.set_readable(true);
        let a = context.create_tensor(&io_desc).unwrap();
        let b = context.create_tensor(&io_desc).unwrap();
        let out = context.create_tensor(&io_desc).unwrap();

        context.write_tensor(&a, &[0u8, 1, 2, 255, 5]).unwrap();
        context.write_tensor(&b, &[0u8, 0, 2, 4, 255]).unwrap();
        context
            .dispatch(
                &mut graph,
                &MLNamedTensors::from([("a", &a), ("b", &b)]),
                &MLNamedTensors::from([("out", &out)]),
            )
            .unwrap();

        let mut result = vec![0u8; 5];
        context.read_tensor(&out, &mut result).unwrap();
        assert_eq!(result, [0, 1, 0, 1, 1]);
    }

    #[test]
    fn coreml_add_int32_byte_path() {
        crate::instrumentation::test_support::init_subscriber();
        let Some(mut context) = coreml_context() else {
            return;
        };

        let desc = MLOperandDescriptor::new(MLOperandDataType::Int32, [4].to_vec());

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let a = builder.input("a", &desc).unwrap();
        let b = builder.input("b", &desc).unwrap();
        let output = builder.add(a, b).unwrap();
        let mut outputs = MLNamedOperands::new();
        outputs.insert("out", output);

        // CoreML's MLMultiArray has no native int32 add on every compute unit; if the
        // converter/runtime rejects this graph, skip rather than fail (records a known gap).
        let mut graph = match builder.build(&outputs) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping int32 CoreML test: build failed: {e:?}");
                return;
            }
        };

        let mut io_desc = MLTensorDescriptor::from_operand_descriptor(&desc);
        io_desc.set_writable(true);
        io_desc.set_readable(true);

        let a = context.create_tensor(&io_desc).unwrap();
        let b = context.create_tensor(&io_desc).unwrap();
        let out = context.create_tensor(&io_desc).unwrap();

        context.write_tensor(&a, &[1i32, 2, 3, 4]).unwrap();
        context.write_tensor(&b, &[10i32, 20, 30, 40]).unwrap();

        let mut inputs = MLNamedTensors::new();
        inputs.insert("a", &a);
        inputs.insert("b", &b);
        let mut out_bindings = MLNamedTensors::new();
        out_bindings.insert("out", &out);

        if let Err(e) = context.dispatch(&mut graph, &inputs, &out_bindings) {
            eprintln!("skipping int32 CoreML test: dispatch failed: {e:?}");
            return;
        }

        let mut result = vec![0i32; 4];
        context.read_tensor(&out, &mut result).unwrap();
        assert_eq!(result, &[11, 22, 33, 44]);
    }

    /// Regression guard for the `rustnn_coreml_predict` output-provider lifetime
    /// bug: the shim returned the prediction result through a plain `__bridge`
    /// cast, so ARC deallocated it when the shim returned and the very next use
    /// (reading outputs in `run_coreml_bytes`) SIGSEGVed. The crash only
    /// manifests in optimized builds (`cargo test --release`); in debug builds
    /// the freed memory happened to survive long enough to read.
    #[test]
    fn coreml_repeated_dispatch_provider_lifetime() {
        crate::instrumentation::test_support::init_subscriber();

        let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, [4].to_vec());
        for _ in 0..5 {
            let Some(mut context) = coreml_context() else {
                return;
            };
            let mut builder = MLGraphBuilder::new(&mut context).unwrap();
            let a = builder.input("a", &desc).unwrap();
            let b = builder.input("b", &desc).unwrap();
            let y = builder.add(a, b).unwrap();
            let mut outputs = MLNamedOperands::new();
            outputs.insert("y", y);
            let mut graph = builder.build(&outputs).unwrap();

            let mut io_desc = MLTensorDescriptor::from_operand_descriptor(&desc);
            io_desc.set_writable(true);
            io_desc.set_readable(true);

            let a = context.create_tensor(&io_desc).unwrap();
            let b = context.create_tensor(&io_desc).unwrap();
            let out = context.create_tensor(&io_desc).unwrap();
            context.write_tensor(&a, &[1.0f32, 2., 3., 4.]).unwrap();
            context.write_tensor(&b, &[10.0f32, 20., 30., 40.]).unwrap();

            let mut inputs = MLNamedTensors::new();
            inputs.insert("a", &a);
            inputs.insert("b", &b);
            let mut out_bindings = MLNamedTensors::new();
            out_bindings.insert("y", &out);

            context
                .dispatch(&mut graph, &inputs, &out_bindings)
                .unwrap();

            let mut result = vec![0.0f32; 4];
            context.read_tensor(&out, &mut result).unwrap();
            assert_eq!(result, &[11.0f32, 22., 33., 44.]);
        }
    }
}

#[cfg(test)]
mod carried_state_tests {
    use crate::backend_selection::Backend;
    use crate::executors::coreml::{CacheOutcome, CoremlLoadRoute};
    use crate::mlcontext::{
        LoadDiagnostics, MLContext, MLContextOptions, MLGraph, MLNamedOperands, MLNamedTensors,
        MLOperandDescriptor, MLPowerPreference, MLTensor, MLTensorDescriptor, RustNNOptions,
    };
    use crate::mlcontextoptions::CoremlOptions;
    use crate::mlgraphbuilder::MLGraphBuilder;
    use crate::operator_enums::MLOperandDataType;

    const STEPS: usize = 3;
    const X: [f32; 4] = [1.0, 2.0, 3.0, 4.0];

    fn coreml_context<'a>(coreml: CoremlOptions) -> Option<MLContext<'a>> {
        let options = RustNNOptions {
            coreml,
            ..Default::default()
        };
        let context = MLContext::create(
            &MLContextOptions::new(MLPowerPreference::Default, true)
                .with_rustnn_backend_hint(Backend::Coreml)
                .with_rustnn_options(options),
        );
        match context {
            Ok(ctx) => Some(ctx),
            Err(crate::error::Error::NoBackendAvailableForBackendHint { .. }) => None,
            Err(e) => panic!("unexpected context creation error: {e:?}"),
        }
    }

    fn descriptor() -> MLOperandDescriptor {
        MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1, 4])
    }

    /// `next_state_0 = state_0 + x`; `y = next_state_0 + x`.
    fn build<'c>(context: &mut MLContext<'c>) -> MLGraph<'c> {
        let mut builder = MLGraphBuilder::new(context).unwrap();
        let x = builder.input("x", &descriptor()).unwrap();
        let state = builder.input("state_0", &descriptor()).unwrap();
        let next_state = builder.add(state, x).unwrap();
        let y = builder.add(next_state, x).unwrap();
        let mut outputs = MLNamedOperands::new();
        outputs.insert("next_state_0", next_state);
        outputs.insert("y", y);
        builder.build(&outputs).unwrap()
    }

    fn tensor(context: &mut MLContext<'_>) -> MLTensor {
        let mut io = MLTensorDescriptor::from_operand_descriptor(&descriptor());
        io.set_writable(true);
        io.set_readable(true);
        context.create_tensor(&io).unwrap()
    }

    /// Three steps with the state carried by the caller through a host round trip.
    fn stateless_outputs(reuse_tensor_storage: bool) -> Option<Vec<[f32; 4]>> {
        let mut context = coreml_context(CoremlOptions {
            reuse_tensor_storage,
            ..Default::default()
        })?;
        let mut graph = build(&mut context);
        assert!(graph.input_descriptors.contains_key("state_0"));
        assert!(graph.output_descriptors.contains_key("next_state_0"));
        let (x, state, next_state, y) = (
            tensor(&mut context),
            tensor(&mut context),
            tensor(&mut context),
            tensor(&mut context),
        );
        context.write_tensor(&x, &X).unwrap();
        context.write_tensor(&state, &[0.0f32; 4]).unwrap();
        let mut ys = Vec::new();
        for _ in 0..STEPS {
            let mut inputs = MLNamedTensors::new();
            inputs.insert("x", &x);
            inputs.insert("state_0", &state);
            let mut outputs = MLNamedTensors::new();
            outputs.insert("next_state_0", &next_state);
            outputs.insert("y", &y);
            context.dispatch(&mut graph, &inputs, &outputs).unwrap();
            let mut carried = [0.0f32; 4];
            context.read_tensor(&next_state, &mut carried).unwrap();
            context.write_tensor(&state, &carried).unwrap();
            let mut out = [0.0f32; 4];
            context.read_tensor(&y, &mut out).unwrap();
            ys.push(out);
        }
        Some(ys)
    }

    fn stateful_step(
        context: &mut MLContext<'_>,
        graph: &mut MLGraph<'_>,
        x: &MLTensor,
        y: &MLTensor,
    ) -> [f32; 4] {
        let mut inputs = MLNamedTensors::new();
        inputs.insert("x", x);
        let mut outputs = MLNamedTensors::new();
        outputs.insert("y", y);
        context.dispatch(graph, &inputs, &outputs).unwrap();
        let mut out = [0.0f32; 4];
        context.read_tensor(y, &mut out).unwrap();
        out
    }

    #[test]
    fn carried_state_matches_the_host_round_trip_and_resets() {
        crate::instrumentation::test_support::init_subscriber();
        let expected = [
            [2.0, 4.0, 6.0, 8.0],
            [3.0, 6.0, 9.0, 12.0],
            [4.0, 8.0, 12.0, 16.0],
        ];
        for reuse_tensor_storage in [false, true] {
            let Some(stateless) = stateless_outputs(reuse_tensor_storage) else {
                return;
            };
            assert_eq!(stateless, expected);

            let explicit = CoremlOptions {
                reuse_tensor_storage,
                carried_state_pairs: vec![("state_0".into(), "next_state_0".into())],
                ..Default::default()
            };
            #[allow(unused_mut)]
            let mut variants = vec![
                (explicit.clone(), CoremlLoadRoute::CompiledUrl),
                (
                    CoremlOptions {
                        reuse_tensor_storage,
                        carry_state_automatically: true,
                        ..Default::default()
                    },
                    CoremlLoadRoute::CompiledUrl,
                ),
            ];
            // The pure-Rust exporter writes the same stateful program.
            #[cfg(feature = "coreml-export")]
            variants.push((
                CoremlOptions {
                    compile_route: crate::mlcontextoptions::CoremlCompileRoute::RustExport,
                    ..explicit
                },
                CoremlLoadRoute::RustExport,
            ));
            for (coreml, route) in variants {
                let mut context = coreml_context(coreml).unwrap();
                let mut graph = build(&mut context);
                // The pair leaves the dispatch contract and is reported by the diagnostics.
                assert_eq!(graph.input_descriptors.keys().collect::<Vec<_>>(), ["x"]);
                assert_eq!(graph.output_descriptors.keys().collect::<Vec<_>>(), ["y"]);
                let Some(LoadDiagnostics::Coreml(diagnostics)) = graph.rustnn_load_diagnostics()
                else {
                    panic!("CoreML load diagnostics");
                };
                // A stateful program never takes the in-memory asset.
                assert_eq!(diagnostics.route, route);
                assert!(diagnostics.failures.is_empty(), "{diagnostics:?}");
                assert_eq!(
                    diagnostics.carried_state_pairs,
                    [("state_0".to_string(), "next_state_0".to_string())]
                );

                let (x, y, state) = (
                    tensor(&mut context),
                    tensor(&mut context),
                    tensor(&mut context),
                );
                context.write_tensor(&x, &X).unwrap();
                let stateful: Vec<[f32; 4]> = (0..STEPS)
                    .map(|_| stateful_step(&mut context, &mut graph, &x, &y))
                    .collect();
                assert_eq!(stateful, stateless, "reuse={reuse_tensor_storage}");

                // Binding the carried pair is an error: the model has no such features.
                let mut inputs = MLNamedTensors::new();
                inputs.insert("x", &x);
                inputs.insert("state_0", &state);
                let mut outputs = MLNamedTensors::new();
                outputs.insert("y", &y);
                assert!(context.dispatch(&mut graph, &inputs, &outputs).is_err());

                // A reset starts again from zeros; without a reset the state keeps growing.
                assert_eq!(
                    stateful_step(&mut context, &mut graph, &x, &y),
                    [5.0, 10.0, 15.0, 20.0]
                );
                graph.rustnn_reset_state().unwrap();
                assert_eq!(stateful_step(&mut context, &mut graph, &x, &y), expected[0]);
            }
        }
    }

    /// The cached bundle of a stateful graph is its own entry and carries state on a hit.
    #[test]
    fn stateful_graphs_use_the_compiled_bundle_cache() {
        let directory = tempfile::tempdir().unwrap();
        let cached = |pairs: Vec<(String, String)>| CoremlOptions {
            carried_state_pairs: pairs,
            compiled_bundle_cache: Some(directory.path().to_path_buf()),
            ..Default::default()
        };
        let pair = vec![("state_0".to_string(), "next_state_0".to_string())];
        let outcome = |graph: &MLGraph<'_>| match graph.rustnn_load_diagnostics() {
            Some(LoadDiagnostics::Coreml(diagnostics)) => diagnostics.cache,
            _ => panic!("CoreML load diagnostics"),
        };
        for expected in [CacheOutcome::Miss, CacheOutcome::Hit] {
            let Some(mut context) = coreml_context(cached(pair.clone())) else {
                return;
            };
            let mut graph = build(&mut context);
            assert_eq!(outcome(&graph), expected);
            let (x, y) = (tensor(&mut context), tensor(&mut context));
            context.write_tensor(&x, &X).unwrap();
            assert_eq!(
                stateful_step(&mut context, &mut graph, &x, &y),
                [2.0, 4.0, 6.0, 8.0]
            );
            assert_eq!(
                stateful_step(&mut context, &mut graph, &x, &y),
                [3.0, 6.0, 9.0, 12.0]
            );
        }
        // The same graph without pairs is another program and another entry.
        let mut context = coreml_context(cached(Vec::new())).unwrap();
        assert_eq!(outcome(&build(&mut context)), CacheOutcome::Miss);
    }

    /// `next_s = s (op) x`; `h = identity(next_s)`: the new state is also returned.
    fn build_returned_state<'c>(context: &mut MLContext<'c>, op: &str) -> MLGraph<'c> {
        let mut builder = MLGraphBuilder::new(context).unwrap();
        let x = builder.input("x", &descriptor()).unwrap();
        let s = builder.input("s", &descriptor()).unwrap();
        let next = match op {
            "add" => builder.add(s, x).unwrap(),
            "sub" => builder.sub(s, x).unwrap(),
            _ => {
                let weights = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![12, 4]);
                let values = |scale: f32| -> Vec<f32> {
                    (0..48).map(|i| ((i % 7) as f32 - 3.0) * scale).collect()
                };
                let weight = builder.constant_from_vec(&weights, values(0.125)).unwrap();
                let recurrent = builder.constant_from_vec(&weights, values(0.0625)).unwrap();
                builder
                    .gru_cell_with_options(x, weight, recurrent, s, 4, Default::default())
                    .unwrap()
            }
        };
        let h = builder.identity(next).unwrap();
        let mut outputs = MLNamedOperands::new();
        outputs.insert("next_s", next);
        outputs.insert("h", h);
        builder.build(&outputs).unwrap()
    }

    /// A float32 state that is also a model output. Core ML returns zeros for the `add`
    /// form unless the stored copy is kept apart from the returned value.
    #[test]
    fn a_returned_state_matches_the_host_round_trip() {
        for op in ["add", "sub", "gruCell"] {
            let Some(mut context) = coreml_context(CoremlOptions::default()) else {
                return;
            };
            let mut graph = build_returned_state(&mut context, op);
            let (x, s, next_s, h) = (
                tensor(&mut context),
                tensor(&mut context),
                tensor(&mut context),
                tensor(&mut context),
            );
            context.write_tensor(&x, &X).unwrap();
            context.write_tensor(&s, &[0.0f32; 4]).unwrap();
            let mut expected = Vec::new();
            for _ in 0..STEPS {
                let inputs = MLNamedTensors::from([("x", &x), ("s", &s)]);
                let outputs = MLNamedTensors::from([("next_s", &next_s), ("h", &h)]);
                context.dispatch(&mut graph, &inputs, &outputs).unwrap();
                let mut carried = [0.0f32; 4];
                context.read_tensor(&next_s, &mut carried).unwrap();
                context.write_tensor(&s, &carried).unwrap();
                let mut out = [0.0f32; 4];
                context.read_tensor(&h, &mut out).unwrap();
                expected.push(out);
            }
            match op {
                "add" => assert_eq!(expected[2], X.map(|value| 3.0 * value)),
                "sub" => assert_eq!(expected[2], X.map(|value| -3.0 * value)),
                // The hidden state moves on every step, so a zero output cannot pass.
                _ => assert!(
                    expected[2].iter().all(|value| *value != 0.0),
                    "{expected:?}"
                ),
            }

            for coreml in [
                CoremlOptions {
                    carried_state_pairs: vec![("s".into(), "next_s".into())],
                    ..Default::default()
                },
                CoremlOptions {
                    reuse_tensor_storage: true,
                    carried_state_pairs: vec![("s".into(), "next_s".into())],
                    ..Default::default()
                },
            ] {
                let mut context = coreml_context(coreml).unwrap();
                let mut graph = build_returned_state(&mut context, op);
                assert_eq!(graph.output_descriptors.keys().collect::<Vec<_>>(), ["h"]);
                let (x, h) = (tensor(&mut context), tensor(&mut context));
                context.write_tensor(&x, &X).unwrap();
                let actual: Vec<[f32; 4]> = (0..STEPS)
                    .map(|_| {
                        let inputs = MLNamedTensors::from([("x", &x)]);
                        let outputs = MLNamedTensors::from([("h", &h)]);
                        context.dispatch(&mut graph, &inputs, &outputs).unwrap();
                        let mut out = [0.0f32; 4];
                        context.read_tensor(&h, &mut out).unwrap();
                        out
                    })
                    .collect();
                // The carried value is rounded to float16 once per step; `add` and `sub`
                // stay exact here, the gruCell state does not.
                for (actual, expected) in actual.iter().flatten().zip(expected.iter().flatten()) {
                    let tolerance = if op == "gruCell" { 1e-3 } else { 0.0 };
                    assert!(
                        (actual - expected).abs() <= tolerance,
                        "{op}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    /// Pairs the model cannot hold are build errors that name the pair, and the automatic
    /// mode leaves them alone.
    #[test]
    fn unusable_pairs_are_rejected_by_name_and_skipped_automatically() {
        // `next_prev` is a plain copy of the input `x`; `y` is computed.
        fn copy_graph<'c>(context: &mut MLContext<'c>) -> crate::error::Result<MLGraph<'c>> {
            let mut builder = MLGraphBuilder::new(context).unwrap();
            let x = builder.input("x", &descriptor()).unwrap();
            let prev = builder.input("prev", &descriptor()).unwrap();
            let next_prev = builder.identity(x).unwrap();
            let y = builder.add(prev, x).unwrap();
            let mut outputs = MLNamedOperands::new();
            outputs.insert("next_prev", next_prev);
            outputs.insert("y", y);
            builder.build(&outputs)
        }
        // Every output of this graph has a conventional partner.
        fn all_paired_graph<'c>(context: &mut MLContext<'c>) -> crate::error::Result<MLGraph<'c>> {
            let mut builder = MLGraphBuilder::new(context).unwrap();
            let x = builder.input("x", &descriptor()).unwrap();
            let a = builder.input("a", &descriptor()).unwrap();
            let b = builder.input("b", &descriptor()).unwrap();
            let next_a = builder.add(a, x).unwrap();
            let next_b = builder.add(b, next_a).unwrap();
            let mut outputs = MLNamedOperands::new();
            outputs.insert("next_a", next_a);
            outputs.insert("next_b", next_b);
            builder.build(&outputs)
        }
        let explicit = |pairs: &[(&str, &str)]| CoremlOptions {
            carried_state_pairs: pairs
                .iter()
                .map(|(input, output)| (input.to_string(), output.to_string()))
                .collect(),
            ..Default::default()
        };
        let automatic = CoremlOptions {
            carry_state_automatically: true,
            ..Default::default()
        };
        let carried = |graph: &MLGraph<'_>| match graph.rustnn_load_diagnostics() {
            Some(LoadDiagnostics::Coreml(diagnostics)) => diagnostics.carried_state_pairs,
            _ => panic!("CoreML load diagnostics"),
        };

        let Some(mut context) = coreml_context(explicit(&[("prev", "next_prev")])) else {
            return;
        };
        let error = copy_graph(&mut context).unwrap_err().to_string();
        assert!(
            error.contains("(prev, next_prev)") && error.contains("plain copy of graph input 'x'"),
            "{error}"
        );
        let mut context = coreml_context(automatic.clone()).unwrap();
        assert!(carried(&copy_graph(&mut context).unwrap()).is_empty());

        let mut context = coreml_context(explicit(&[("a", "next_a"), ("b", "next_b")])).unwrap();
        let error = all_paired_graph(&mut context).unwrap_err().to_string();
        assert!(
            error.contains("(b, next_b)") && error.contains("at least one output"),
            "{error}"
        );
        let mut context = coreml_context(automatic).unwrap();
        let graph = all_paired_graph(&mut context).unwrap();
        assert_eq!(carried(&graph), [("a".to_string(), "next_a".to_string())]);
        assert_eq!(
            graph.output_descriptors.keys().collect::<Vec<_>>(),
            ["next_b"]
        );
    }

    #[test]
    fn reset_state_is_a_no_op_for_stateless_graphs() {
        let Some(mut context) = coreml_context(CoremlOptions::default()) else {
            return;
        };
        let mut graph = build(&mut context);
        graph.rustnn_reset_state().unwrap();
        let Some(LoadDiagnostics::Coreml(diagnostics)) = graph.rustnn_load_diagnostics() else {
            panic!("CoreML load diagnostics");
        };
        assert!(diagnostics.carried_state_pairs.is_empty());
    }
}
