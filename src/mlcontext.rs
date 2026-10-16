//! WebNN `MLContext`, `MLGraph`, `MLTensor` and `MLOperand`.
//!
//! [`MLContext::create`] selects a backend from [`MLContextOptions`] (see
//! [`crate::backend_selection`]), [`MLGraphBuilder`] compiles a graph for that backend, and
//! [`MLContext::dispatch`] executes it on tensors created by [`MLContext::create_tensor`].
//! Methods that are not part of the WebNN specification carry a `rustnn_` prefix.
//!
//! Async parts of the JavaScript API (`compute`, `readTensor`, `writeTensor`) are
//! synchronous here; the corresponding methods are marked `//async` in the source until an
//! async API is settled. Unimplemented methods are marked in their own documentation.

#![allow(dead_code, unused_variables)]

use log::trace;

use crate::GraphInfo;
use crate::OperandDescriptor;
pub use crate::backend_selection::{Backend, BackendDevice, DeviceType};
#[cfg(feature = "trtx-runtime")]
use crate::backends::trtx::TrtxGraph;
use crate::error::Error;
use crate::error::Result;
use crate::graph::{Dimension, Operand, get_static_or_max_size};
use crate::mlgraphbuilder::get_operand;
use crate::operator_options::OperandIndex;
use crate::runtime_checks::{RuntimeShapeState, TensorKind};

use crate::backends::cann::CannContext;
use crate::backends::coreml::CoremlContext;
use crate::backends::litert::LiteRtContext;
use crate::backends::ort::OrtContext;
use crate::backends::trtx::TrtxContext;
use std::collections::BTreeMap;
use std::{
    collections::HashMap,
    fmt::Display,
    marker::PhantomData,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

pub use crate::mlcontextoptions::{
    BackendStatistics, CoremlCompileRoute, CoremlFloat16Precision, CoremlOptions,
    CoremlTensorStatistics, LiteRtOptions, MLContextOptions, MLPowerPreference, OrtOptions,
    RustNNOptions, TrtxOptions,
};

/// <https://www.w3.org/TR/webnn/#typedefdef-mlnamedtensors>
pub type MLNamedTensors<'names> = BTreeMap<&'names str, &'names MLTensor>;
/// <https://www.w3.org/TR/webnn/#typedefdef-mlnamedoperands>
pub type MLNamedOperands<'names> = BTreeMap<&'names str, MLOperand>;

fn checked_tensor_capacity_bytes(data_type: MLOperandDataType, shape: &[u64]) -> Result<u64> {
    let bytes = shape
        .iter()
        .try_fold(1u64, |elements, &size| elements.checked_mul(size))
        .and_then(|elements| elements.checked_mul(data_type.rustnn_element_size_bits() as u64))
        .and_then(|bits| bits.checked_add(7))
        .map(|bits| bits / 8)
        .filter(|&bytes| usize::try_from(bytes).is_ok())
        .ok_or_else(|| Error::GraphDispatchError {
            source: "rustnn_set_tensor_capacity: tensor byte length overflow".into(),
        })?;
    Ok(bytes)
}

fn validate_unique_tensor_bindings(
    inputs: &MLNamedTensors,
    outputs: &MLNamedTensors,
) -> Result<()> {
    let mut all_tensor_ids = HashMap::new();
    for (&name, &tensor) in inputs.iter().chain(outputs.iter()) {
        if let Some(other_name) = all_tensor_ids.insert(tensor.id, name) {
            return Err(Error::DuplicateTensorBinding {
                aliased_tensor: tensor.clone(),
                first_binding: other_name.to_string(),
                other_binding: name.to_string(),
            });
        }
    }
    Ok(())
}

pub use crate::mlgraphbuilder::MLGraphBuilder;
use crate::{
    backend_selection::{select_backend, select_backend_by_gpu},
    operator_enums::MLOperandDataType,
};

// Backend traits

pub(crate) trait ListDevices {
    fn list_devices() -> Vec<BackendDevice>;

    /// Enumerate devices while retaining initialization failures for backend selection.
    fn try_list_devices() -> Result<Vec<BackendDevice>> {
        Ok(Self::list_devices())
    }
}

// could make public later if interface stabilized
pub(crate) trait MLBackendContext<'context>: std::fmt::Debug + Send + Sync {
    fn backend_statistics(&self) -> Option<BackendStatistics> {
        None
    }
    fn accelerated(&self) -> bool;
    fn create_builder<'builder>(
        &mut self,
    ) -> Result<Box<dyn MLBackendBuilder<'context, 'builder> + 'builder>>
    where
        'context: 'builder;
    fn create_tensor(&mut self, descriptor: &MLTensorDescriptor) -> Result<MLTensor>;
    fn destroy_tensor(&mut self, tensor: &MLTensor) -> Result<()>;
    fn rustnn_resize_tensor(&mut self, tensor: &mut MLTensor, new_shape: &[u64]) -> Result<()>;
    fn rustnn_set_tensor_capacity(
        &mut self,
        tensor: &mut MLTensor,
        max_shape: &[u64],
    ) -> Result<()>;
    fn create_constant_tensor(
        &mut self,
        descriptor: &MLOperandDescriptor,
        input_data: &[u8],
    ) -> Result<MLTensor> {
        let tensor_desc = MLTensorDescriptor::from_operand_descriptor(descriptor);
        let mut tensor = self.create_tensor(&tensor_desc)?;
        tensor.constant = true;
        self.write_tensor(&tensor, input_data).map_err(|e| {
            crate::error::Error::TensorCreationError {
                source: e.into(),
                descriptor: tensor_desc.clone(),
            }
        })?; // need to free tensor in case of error
        Ok(tensor)
    }
    /*async*/
    fn read_tensor(&mut self, tensor: &MLTensor, array: &mut [u8]) -> Result<()>;
    /*async*/
    fn write_tensor(&mut self, tensor: &MLTensor, array: &[u8]) -> Result<()>;
    fn dispatch(
        &mut self,
        graph: &mut MLGraph,
        inputs: &MLNamedTensors,
        outputs: &MLNamedTensors,
    ) -> Result<()>;
}

pub(crate) trait MLBackendBuilder<'context, 'builder>: std::fmt::Debug + Send {
    /*async*/
    fn build(&mut self, graph: GraphInfo) -> Result<MLGraph<'context>>;

    fn register_constant(&mut self, graph: &mut GraphInfo, new_id: u32) -> Result<()> {
        Ok(())
    }
}

// can be made a Box<dyn better_any::Tid<'context> + 'context> for dynamic dispatch
// dyn Any does not work since Any requires 'static
#[derive(Debug)]
pub(crate) enum MLBackendGraph<'context> {
    #[cfg(feature = "trtx-runtime")]
    TrtxEngine(TrtxGraph<'context>),
    #[cfg(feature = "onnx-runtime")]
    OnnxSession(
        crate::backends::ort::OrtGraph,
        std::marker::PhantomData<&'context ()>,
    ),
    #[cfg(feature = "coreml-runtime")]
    // Boxed: the compiled model with its load diagnostics and state is far larger than
    // the other variants.
    CoremlModel(Box<crate::backends::coreml::CoremlGraph>),
    #[cfg(feature = "litert-runtime")]
    LiteRtGraph(crate::backends::litert::LiteRtGraph),
    #[cfg(any(feature = "cann-runtime", feature = "cann-runtime-mock"))]
    CannEngine(crate::backends::cann::CannGraph),
    #[cfg(feature = "burn-cpu-runtime")]
    BurnPlan(crate::backends::burn::BurnCompiledGraph),
    PhantomData(PhantomData<&'context u8>),
}

impl<'context> MLBackendGraph<'context> {
    #[cfg(feature = "burn-cpu-runtime")]
    pub(crate) fn as_burn_plan_mut(
        &mut self,
    ) -> Option<&mut crate::backends::burn::BurnCompiledGraph> {
        match self {
            Self::BurnPlan(plan) => Some(plan),
            _ => None,
        }
    }
    #[cfg(feature = "trtx-runtime")]
    pub(crate) fn as_trtx_engine_mut(&mut self) -> Option<&mut TrtxGraph<'context>> {
        if let Self::TrtxEngine(v) = self {
            Some(v)
        } else {
            None
        }
    }

    #[cfg(feature = "onnx-runtime")]
    pub(crate) fn as_onnx_session_mut(&mut self) -> Option<&mut crate::backends::ort::OrtGraph> {
        match self {
            Self::OnnxSession(g, _) => Some(g),
            _ => None,
        }
    }

    #[cfg(feature = "coreml-runtime")]
    pub(crate) fn as_coreml_model(&self) -> Option<&crate::backends::coreml::CoremlGraph> {
        if let Self::CoremlModel(v) = self {
            Some(v.as_ref())
        } else {
            None
        }
    }

    #[cfg(feature = "coreml-runtime")]
    pub(crate) fn as_coreml_model_mut(
        &mut self,
    ) -> Option<&mut crate::backends::coreml::CoremlGraph> {
        if let Self::CoremlModel(v) = self {
            Some(v.as_mut())
        } else {
            None
        }
    }
}

// types for MLContext

/// Placeholder for the WebGPU device of `ML.createContext(GPUDevice)`; not implemented yet.
// aka WebGpuDevice
#[derive(Debug)]
pub struct GpuDevice {}

/// Reason a context was lost. <https://www.w3.org/TR/webnn/#api-mlcontext>
#[derive(Debug)]
pub struct MLContextLostInfo {
    message: String,
}

impl MLContextLostInfo {
    /// Human-readable description of why the context was lost.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl Display for MLContextLostInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

/// <https://www.w3.org/TR/webnn/#api-mltensor>
#[derive(Debug, Clone)]
pub struct MLTensor {
    pub(crate) id: usize,
    pub(crate) context_id: u64,
    pub(crate) constant: bool,
    /// internal slots as per <https://www.w3.org/TR/webnn/#api-mltensor>
    pub(crate) descriptor: MLTensorDescriptor,
    destroyed: Arc<AtomicBool>,
    //// pending promises, need to be canceled when tensor is destroyed
}

impl MLTensor {
    /// Element data type.
    pub(crate) fn new(id: usize, descriptor: MLTensorDescriptor) -> Self {
        Self {
            id,
            context_id: 0,
            constant: false,
            descriptor,
            destroyed: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Element data type.
    pub fn data_type(&self) -> MLOperandDataType {
        self.descriptor.data_type
    }
    /// Active shape; changed by `MLContext::rustnn_resize_tensor` for dynamic graphs.
    pub fn shape(&self) -> &[u64] {
        &self.descriptor.shape
    }
    /// Whether `MLContext::read_tensor` may read this tensor.
    pub fn readable(&self) -> bool {
        self.descriptor.readable
    }
    /// Whether `MLContext::write_tensor` may write this tensor.
    pub fn writable(&self) -> bool {
        self.descriptor.writable
    }
    /// Whether the tensor was created as a constant.
    pub fn constant(&self) -> bool {
        self.constant
    }
    /// Releases this tensor's backend resources.
    ///
    /// All clones of this handle become destroyed. Calling `destroy` more than
    /// once is allowed and has no effect after the first call.
    pub fn destroy(&self, context: &mut MLContext<'_>) -> Result<()> {
        context.destroy_tensor(self)
    }
    /// Deprecated spelling of [`Self::destroy`].
    #[deprecated(note = "use MLTensor::destroy")]
    pub fn destoy(&self, context: &mut MLContext<'_>) -> Result<()> {
        self.destroy(context)
    }

    /// Whether this tensor has released its backend storage.
    pub fn destroyed(&self) -> bool {
        self.destroyed.load(Ordering::Acquire)
    }

    /// Bytes a host buffer needs for `read_tensor` / `write_tensor` (4-bit types are packed).
    pub fn rustnn_required_bytes(&self) -> usize {
        self.descriptor.rustnn_required_bytes()
    }

    pub(crate) fn descriptor(&self) -> &MLTensorDescriptor {
        &self.descriptor
    }
}

/// Backend-specific details of a successful graph load.
///
/// This RustNN extension reports loading, not measured operator placement or
/// prediction-time scheduling. More backends may add variants in the future.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LoadDiagnostics {
    /// CoreML's requested and successful load policy, route and earlier failures.
    #[cfg(feature = "coreml-runtime")]
    Coreml(crate::executors::coreml::CoremlLoadDiagnostics),
}

/// A graph compiled for one backend by [`MLGraphBuilder::build`]. <https://www.w3.org/TR/webnn/#api-mlgraph>
///
/// `input_descriptors` and `output_descriptors` are the named graph inputs and outputs that
/// [`MLContext::dispatch`] validates tensor bindings against.
#[derive(Debug)]
pub struct MLGraph<'context> {
    pub(crate) backend: MLBackendGraph<'context>,

    /// Graph inputs by name, as declared with `MLGraphBuilder::input`.
    pub input_descriptors: HashMap<String, OperandDescriptor>,
    /// Graph outputs by name, as passed to `MLGraphBuilder::build`.
    pub output_descriptors: HashMap<String, OperandDescriptor>,
}

impl<'context> MLGraph<'context> {
    /// Inspect a snapshot of this backend's successful load diagnostics.
    ///
    /// Returns `None` when the backend does not provide diagnostics. This extension reports loading,
    /// not measured operator placement or prediction-time scheduling decisions.
    pub fn rustnn_load_diagnostics(&self) -> Option<LoadDiagnostics> {
        #[cfg(feature = "coreml-runtime")]
        {
            self.backend
                .as_coreml_model()
                .map(|graph| LoadDiagnostics::Coreml(graph.load_diagnostics().clone()))
        }
        #[cfg(not(feature = "coreml-runtime"))]
        {
            None
        }
    }

    /// Reset the state the backend carries between dispatches to zeros (rustnn extension).
    ///
    /// CoreML graphs built with `CoremlOptions::carried_state_pairs` or
    /// `carry_state_automatically` keep those pairs inside the compiled model; this replaces
    /// the model's `MLState` with a fresh one, as at build time. Graphs without carried state
    /// return `Ok(())` unchanged. The carried pairs are listed in
    /// `CoremlLoadDiagnostics::carried_state_pairs`.
    pub fn rustnn_reset_state(&mut self) -> Result<()> {
        #[cfg(feature = "coreml-runtime")]
        if let Some(graph) = self.backend.as_coreml_model_mut() {
            return graph.reset_state();
        }
        Ok(())
    }

    pub(crate) fn new(backend: MLBackendGraph<'context>, graph_info: &GraphInfo) -> Result<Self> {
        let (input_descriptors, output_descriptors) = graph_info
            .io_binding_maps()
            .map_err(|e| Error::GraphBuildError { source: e.into() })?;
        Ok(Self {
            backend,
            input_descriptors,
            output_descriptors,
        })
    }

    fn operand_descriptors(
        operands: &HashMap<String, Operand>,
    ) -> HashMap<String, OperandDescriptor> {
        operands
            .iter()
            .map(|(name, op)| (name.clone(), op.descriptor.clone()))
            .collect()
    }

    fn verify_dispatch_bindings(
        &mut self,
        inputs: &MLNamedTensors,
        outputs: &MLNamedTensors,
    ) -> Result<()> {
        let input_shapes: HashMap<String, Vec<usize>> = inputs
            .iter()
            .map(|(&name, tensor)| {
                (
                    name.to_string(),
                    tensor.shape().iter().map(|&d| d as usize).collect(),
                )
            })
            .collect();
        let output_shapes: HashMap<String, Vec<usize>> = outputs
            .iter()
            .map(|(&name, tensor)| {
                (
                    name.to_string(),
                    tensor.shape().iter().map(|&d| d as usize).collect(),
                )
            })
            .collect();

        let mut runtime_shape_state = RuntimeShapeState::new();
        runtime_shape_state
            .validate_named_shapes(&input_shapes, &self.input_descriptors, TensorKind::Input)
            .map_err(|e| Error::GraphDispatchError { source: e.into() })?;
        runtime_shape_state
            .validate_named_shapes(&output_shapes, &self.output_descriptors, TensorKind::Output)
            .map_err(|e| Error::GraphDispatchError { source: e.into() })?;

        for (&name, tensor) in inputs {
            let expected = self.input_descriptors.get(name).expect("validated above");
            if tensor.data_type() != expected.data_type {
                return Err(Error::GraphDispatchError {
                    source: format!(
                        "input '{name}' data type mismatch (expected {:?}, got {:?})",
                        expected.data_type,
                        tensor.data_type()
                    )
                    .into(),
                });
            }
        }

        for (&name, tensor) in outputs {
            let expected = self.output_descriptors.get(name).expect("validated above");
            if tensor.data_type() != expected.data_type {
                return Err(Error::GraphDispatchError {
                    source: format!(
                        "output '{name}' data type mismatch (expected {:?}, got {:?})",
                        expected.data_type,
                        tensor.data_type()
                    )
                    .into(),
                });
            }
        }

        Ok(())
    }
}

/// Placeholder for `MLContext.opSupportLimits()`; not implemented yet.
#[derive(Debug)]
pub struct MLOpSupportLimits {}

/// Data type and shape of a graph operand. <https://www.w3.org/TR/webnn/#dictdef-mloperanddescriptor>
///
/// Shapes are `u64` here (the specification uses `unsigned long`).
#[derive(Debug, Eq, PartialEq, Default, Clone)]
pub struct MLOperandDescriptor {
    pub(crate) data_type: MLOperandDataType,
    pub(crate) shape: Vec<u64>, // TODO: this is u64 instead of WebNN's u32. u32 is screaming for problems on desktop
}

impl From<&MLOperandDescriptor> for OperandDescriptor {
    fn from(val: &MLOperandDescriptor) -> Self {
        OperandDescriptor {
            data_type: val.data_type,
            shape: val
                .shape
                .iter()
                .map(|s| Dimension::Static(*s as u32))
                .collect(),
            pending_permutation: Default::default(),
        }
    }
}

impl MLOperandDescriptor {
    /// Descriptor for `data_type` and `shape` (an empty shape is a scalar).
    pub fn new(data_type: MLOperandDataType, shape: Vec<u64>) -> Self {
        Self { data_type, shape }
    }

    /// Element data type.
    /// Element data type.
    pub fn data_type(&self) -> MLOperandDataType {
        self.data_type
    }

    /// Dimensions, outermost first.
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    /// Replace the data type.
    pub fn set_data_type(&mut self, data_type: MLOperandDataType) {
        self.data_type = data_type;
    }

    /// Replace the shape.
    pub fn set_shape(&mut self, shape: Vec<u64>) {
        self.shape = shape;
    }

    pub(crate) fn rustnn_required_bytes(&self) -> usize {
        let elements = (self.shape().iter().copied().product::<u64>() as usize).max(1);
        self.data_type().rustnn_storage_byte_length(elements).max(1)
    }
}

/// Shape, data type and host-access flags of an [`MLTensor`].
///
/// A tensor is neither readable nor writable by default; use [`Self::to_readable`] /
/// [`Self::to_writable`] or the setters. <https://www.w3.org/TR/webnn/#dictdef-mltensordescriptor>
#[derive(Debug, Eq, PartialEq, Default, Clone)]
pub struct MLTensorDescriptor {
    operand_descriptor: MLOperandDescriptor,
    readable: bool,
    writable: bool,
}

/// Handle to an operand recorded by an [`MLGraphBuilder`]. <https://www.w3.org/TR/webnn/#api-mloperand>
///
/// The handle is an index into the builder's graph; shape and data type are looked up with
/// [`MLOperand::shape`] / [`MLOperand::data_type`] or, while building, with
/// [`MLGraphBuilder::rustnn_operand_shape`] / [`MLGraphBuilder::rustnn_operand_data_type`].
#[derive(Debug, Eq, PartialEq, Default, Copy, Clone, Hash)]
pub struct MLOperand {
    pub(crate) id: usize,
}

// TODO: actually, WebNN requires shape, data_type directly on MLOperand
// would require MLOperand==Operand and we give the user &MLOperand or Rc<MLOperand>
impl MLOperand {
    /// Shape of the operand in `graph` (dynamic dimensions report their maximum size).
    pub fn shape(self, graph: &GraphInfo) -> Result<Vec<u64>> {
        let operand = get_operand(self, graph)?;

        Ok(operand
            .descriptor
            .shape
            .iter()
            .map(|d| get_static_or_max_size(d) as u64)
            .collect())
    }

    /// Data type of the operand in `graph`.
    pub fn data_type(self, graph: &GraphInfo) -> Result<MLOperandDataType> {
        let operand = get_operand(self, graph)?;

        Ok(operand.descriptor.data_type)
    }

    /// Index of the operand in its builder's graph (rustnn extension). Operand fields of the
    /// `ML*Options` structs, such as `MLConv2dOptions::bias`, take this index.
    pub fn rustnn_index(self) -> OperandIndex {
        self.id as OperandIndex
    }
}

impl From<MLOperand> for OperandIndex {
    fn from(operand: MLOperand) -> Self {
        operand.rustnn_index()
    }
}

impl From<u32> for MLOperand {
    fn from(value: u32) -> Self {
        Self { id: value as usize }
    }
}

impl std::ops::Deref for MLTensorDescriptor {
    type Target = MLOperandDescriptor;

    fn deref(&self) -> &Self::Target {
        &self.operand_descriptor
    }
}

impl std::ops::DerefMut for MLTensorDescriptor {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.operand_descriptor
    }
}

impl MLTensorDescriptor {
    /// Descriptor with both host-access flags off.
    pub fn new(data_type: MLOperandDataType, shape: Vec<u64>) -> Self {
        Self {
            operand_descriptor: MLOperandDescriptor { data_type, shape },
            writable: false,
            readable: false,
        }
    }
    /// Descriptor with the data type and shape of an operand descriptor and both flags off.
    pub fn from_operand_descriptor(operand_descriptor: &MLOperandDescriptor) -> Self {
        Self {
            operand_descriptor: operand_descriptor.clone(),
            writable: false,
            readable: false,
        }
    }
    /// Whether the tensor may be read with `MLContext::read_tensor`.
    pub fn readable(&self) -> bool {
        self.readable
    }

    /// Whether the tensor may be written with `MLContext::write_tensor`.
    pub fn writable(&self) -> bool {
        self.writable
    }

    /// Set the writable flag.
    pub fn set_writable(&mut self, writable: bool) {
        self.writable = writable;
    }

    /// Set the readable flag.
    pub fn set_readable(&mut self, readable: bool) {
        self.readable = readable;
    }

    /// Data type and shape part of the descriptor.
    pub fn operand_descriptor(&self) -> &MLOperandDescriptor {
        &self.operand_descriptor
    }

    /// Replace the data type and shape part of the descriptor.
    pub fn set_operand_descriptor(&mut self, operand_descriptor: MLOperandDescriptor) {
        self.operand_descriptor = operand_descriptor;
    }

    /// Copy with the writable flag set.
    pub fn to_writable(&self) -> Self {
        let mut copy = self.clone();
        copy.writable = true;
        copy
    }

    /// Copy with the readable flag set.
    pub fn to_readable(&self) -> Self {
        let mut copy = self.clone();
        copy.readable = true;
        copy
    }
}

/// Execution context bound to one backend device. <https://www.w3.org/TR/webnn/#api-mlcontext>
///
/// Create it with [`MLContext::create`], build graphs with [`MLGraphBuilder::new`], create
/// tensors with [`MLContext::create_tensor`], and run graphs with [`MLContext::dispatch`].
/// The context is `Send + Sync`, so it can be shared behind a `Mutex` across threads.
// TODO: this is wrong. must be 'context and `for <'builder>` to be valid for each builder lifetime (multiple children!)
#[derive(Debug)]
pub struct MLContext<'context> {
    pub(crate) backend: Box<dyn MLBackendContext<'context> + 'context>,
    pub(crate) device: BackendDevice,
    pub(crate) bypass_allowed_data_types_checks: bool,
    pub(crate) allow_int4_uint4: bool,
    id: u64,
}

static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

impl<'context> MLContext<'context> {
    /// Select a backend device for `options` and create the context.
    ///
    /// The WebNN hints (`accelerated`, power preference) and the rustnn hints
    /// ([`MLContextOptions::with_rustnn_backend_hint`], [`MLContextOptions::with_rustnn_device_hint`])
    /// are resolved by [`crate::backend_selection`]. Fails with
    /// [`Error::NoBackendAvailable`] or [`Error::NoBackendAvailableForBackendHint`] when no
    /// compiled backend can serve the request.
    // those are methods on `create_context`
    //pub async
    #[tracing::instrument(
        skip_all,
        err(level = "warn"),
        level = "info",
        fields(
            accelerated = options.accelerated(),
            power_preference = ?options.power_preference(),
            backend_hint = ?options.backend_hint,
            device_hint = ?options.device_hint,
        )
    )]
    pub fn create(options: &MLContextOptions) -> Result<Self> {
        let device = select_backend(options)?;
        tracing::info!(backend = ?device.backend(), device_type = ?device.device_type());
        let backend: Box<dyn MLBackendContext<'context> + 'context> = match device {
            crate::backend_selection::BackendDevice::Onnx { ep_device_idx, .. } => Box::new(
                OrtContext::new_from_ep_idx(ep_device_idx, Some(&options.rustnn_options))?,
            ),
            crate::backend_selection::BackendDevice::Trtx { cuda_device_idx } => Box::new(
                TrtxContext::new(cuda_device_idx, Some(&options.rustnn_options))
                    .map_err(|e| Error::ContextCreationError { source: e.into() })?,
            ),
            crate::backend_selection::BackendDevice::Coreml { device_type } => Box::new(
                CoremlContext::new_from_device_type(device_type, Some(&options.rustnn_options))?,
            ),
            crate::backend_selection::BackendDevice::LiteRt { device_type } => Box::new(
                LiteRtContext::new_from_device_type(device_type, Some(&options.rustnn_options))?,
            ),
            BackendDevice::BurnCpu => {
                #[cfg(feature = "burn-cpu-runtime")]
                {
                    Box::new(crate::backends::burn::BurnContext::new())
                }
                #[cfg(not(feature = "burn-cpu-runtime"))]
                {
                    return Err(Error::ContextCreationError {
                        source: "Burn CPU requires burn-cpu-runtime".into(),
                    });
                }
            }
            crate::backend_selection::BackendDevice::Cann { device_type } => Box::new(
                CannContext::new_from_device_type(device_type, Some(&options.rustnn_options))?,
            ),
        };
        Ok(Self {
            backend,
            device,
            bypass_allowed_data_types_checks: options.bypass_allowed_data_types_checks,
            allow_int4_uint4: options.allow_int4_uint4,
            id: NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed),
        })
    }

    /// Not implemented: `ML.createContext(GPUDevice)`.
    #[expect(unreachable_code)]
    pub async fn create_from_gpu_device(gpu_device: &GpuDevice) -> Result<Self> {
        let device = select_backend_by_gpu(gpu_device)?;
        let backend = match device {
            crate::backend_selection::BackendDevice::Onnx { .. } => todo!(),
            crate::backend_selection::BackendDevice::Trtx { cuda_device_idx } => todo!(),
            crate::backend_selection::BackendDevice::Coreml { device_type } => todo!(),
            crate::backend_selection::BackendDevice::LiteRt { .. } => todo!(),
            crate::backend_selection::BackendDevice::Cann { .. } => todo!(),
            BackendDevice::BurnCpu => todo!(),
        };
        Ok(Self {
            backend,
            device,
            bypass_allowed_data_types_checks: false,
            allow_int4_uint4: false,
            id: NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed),
        })
    }
    /// Whether the selected device is a GPU or NPU rather than a CPU.
    pub fn accelerated(&self) -> bool {
        self.backend.accelerated()
    }

    /// Build a graph loaded from rustnn's `.webnn`/`.json` formats.
    pub fn rustnn_build_graph(&mut self, graph: GraphInfo) -> Result<MLGraph<'context>> {
        let mut builder = self.backend.create_builder()?;
        builder.build(graph)
    }

    /// Not implemented: `MLContext.lost`.
    pub async fn lost(&self) -> MLContextLostInfo {
        todo!()
    }

    /// Not implemented: `MLContext.createConstantTensor`. Use `MLGraphBuilder::constant_from_slice`.
    pub async fn create_constant_tensor(
        &mut self,
        descriptor: &MLOperandDescriptor,
        input_data: &[u8], // with owned variant?
    ) -> MLTensor {
        todo!()
    }

    /// Allocate a tensor on the backend device. <https://www.w3.org/TR/webnn/#api-mlcontext-createtensor>
    // async
    #[tracing::instrument(
        skip_all,
        err,
        level = "debug",
        fields(
            data_type = ?descriptor.data_type(),
            shape = ?descriptor.shape(),
            readable = descriptor.readable(),
            writable = descriptor.writable(),
        )
    )]
    pub fn create_tensor(&mut self, descriptor: &MLTensorDescriptor) -> Result<MLTensor> {
        let mut tensor = self.backend.create_tensor(descriptor)?;
        tensor.context_id = self.id;
        Ok(tensor)
    }

    fn validate_tensor(&self, tensor: &MLTensor) -> Result<()> {
        if tensor.context_id != self.id {
            return Err(Error::TensorContextMismatch {
                tensor: tensor.clone(),
            });
        }
        if tensor.destroyed() {
            return Err(Error::TensorDestroyed {
                tensor: tensor.clone(),
            });
        }
        Ok(())
    }

    /// Releases a tensor owned by this context; repeated calls have no effect.
    pub fn destroy_tensor(&mut self, tensor: &MLTensor) -> Result<()> {
        if tensor.context_id != self.id {
            return Err(Error::TensorContextMismatch {
                tensor: tensor.clone(),
            });
        }
        if tensor.destroyed() {
            return Ok(());
        }
        self.backend.destroy_tensor(tensor)?;
        tensor.destroyed.store(true, Ordering::Release);
        Ok(())
    }

    /// Not implemented: dropping the context releases it. <https://www.w3.org/TR/webnn/#api-mlcontext-destroy>
    // omit destroy()? We're not JS, objects can be destroyed via drop, we could do destroy stuff in Drop
    pub fn destroy(self) {
        todo!()
    }

    /// Backend selected for this context (rustnn extension).
    pub fn rustnn_backend(&self) -> Backend {
        self.device.backend()
    }

    /// Backend device selected for this context (rustnn extension).
    pub fn rustnn_device(&self) -> BackendDevice {
        self.device
    }

    /// Device class (CPU, GPU or NPU) of the selected device (rustnn extension).
    pub fn rustnn_device_type(&self) -> DeviceType {
        self.device.device_type()
    }

    /// Execute `graph` with the named input and output tensors.
    /// <https://www.w3.org/TR/webnn/#api-mlcontext-dispatch>
    ///
    /// Before the backend runs, rustnn rejects a tensor bound under two names
    /// ([`Error::DuplicateTensorBinding`]) and checks every binding's name, shape and data
    /// type against the compiled graph ([`Error::GraphDispatchError`]).
    #[tracing::instrument(
        skip_all,
        err,
        level = "debug",
        fields(
            backend = ?self.device.backend(),
            device_type = ?self.device.device_type(),
            inputs = ?crate::instrumentation::TensorBindings(inputs),
            outputs = ?crate::instrumentation::TensorBindings(outputs),
            input_count = inputs.len(),
            output_count = outputs.len(),
        )
    )]
    pub fn dispatch(
        &mut self,
        graph: &mut MLGraph,
        inputs: &MLNamedTensors,
        outputs: &MLNamedTensors,
    ) -> crate::error::Result<()> {
        // The span carries the bindings with their ids; only the graph is extra here.
        trace!("Dispatch {graph:?}");
        //https://www.w3.org/TR/webnn/#dom-mlcontext-dispatch
        // spec: 4. If allTensors contains any duplicate items, then throw a TypeError.
        validate_unique_tensor_bindings(inputs, outputs)?;
        for tensor in inputs.values().chain(outputs.values()) {
            self.validate_tensor(tensor)?;
        }

        graph.verify_dispatch_bindings(inputs, outputs)?;
        self.backend.dispatch(graph, inputs, outputs)
    }

    /// Not implemented: `MLContext.opSupportLimits()`. Backend coverage is in the generated
    /// operator support report.
    pub fn op_support_limits(&self) -> MLOpSupportLimits {
        todo!()
    }

    /// Copy a readable tensor into `array`; `array` must hold exactly
    /// [`MLTensor::rustnn_required_bytes`] bytes. <https://www.w3.org/TR/webnn/#api-mlcontext-readtensor>
    //async
    #[tracing::instrument(
        skip_all,
        err,
        level = "debug",
        fields(
            tensor_id = tensor.id,
            data_type = ?tensor.data_type(),
            shape = ?tensor.shape(),
            bytes = std::mem::size_of_val(array),
        )
    )]
    pub fn read_tensor<T: bytemuck::Pod>(
        &mut self,
        tensor: &MLTensor,
        array: &mut [T],
    ) -> Result<()> {
        self.validate_tensor(tensor)?;
        trace!(
            "Read {} bytes from tensor {tensor:?}",
            std::mem::size_of_val(array)
        );
        if !tensor.readable() {
            return Err(Error::ReadToNonReadableTensor {
                tensor: tensor.clone(),
            });
        }
        if tensor.rustnn_required_bytes() != std::mem::size_of_val(array) {
            return Err(Error::WrongReadSize {
                read_size: std::mem::size_of_val(array),
                required_size: tensor.rustnn_required_bytes(),
                tensor: tensor.clone(),
            });
        }
        self.backend
            .read_tensor(tensor, bytemuck::cast_slice_mut(array))
    }

    /// Copy `array` into a writable tensor; `array` must hold exactly
    /// [`MLTensor::rustnn_required_bytes`] bytes. <https://www.w3.org/TR/webnn/#api-mlcontext-writetensor>
    //async
    #[tracing::instrument(
        skip_all,
        err,
        level = "debug",
        fields(
            tensor_id = tensor.id,
            data_type = ?tensor.data_type(),
            shape = ?tensor.shape(),
            bytes = std::mem::size_of_val(array),
        )
    )]
    pub fn write_tensor<T: bytemuck::Pod>(&mut self, tensor: &MLTensor, array: &[T]) -> Result<()> {
        self.validate_tensor(tensor)?;
        trace!(
            "Write {} bytes to tensor {tensor:?}",
            std::mem::size_of_val(array)
        );
        if !tensor.writable() {
            return Err(Error::WriteToNonWritableTensor {
                tensor: tensor.clone(),
            });
        }
        if tensor.rustnn_required_bytes() != std::mem::size_of_val(array) {
            return Err(Error::WrongWriteSize {
                write_size: std::mem::size_of_val(array),
                required_size: tensor.rustnn_required_bytes(),
                tensor: tensor.clone(),
            });
        }
        self.backend
            .write_tensor(tensor, bytemuck::cast_slice(array))
    }

    /// Change the active shape of a tensor (rustnn extension for graphs built with
    /// the `dynamic-inputs` feature). Resizing within the capacity reserved with
    /// [`Self::rustnn_set_tensor_capacity`] avoids reallocation; supported backends
    /// may grow storage when the new shape exceeds that capacity.
    #[tracing::instrument(
        name = "resize_tensor",
        skip_all,
        err,
        level = "debug",
        fields(tensor_id = tensor.id, from = ?tensor.shape(), to = ?new_shape)
    )]
    pub fn rustnn_resize_tensor(&mut self, tensor: &mut MLTensor, new_shape: &[u64]) -> Result<()> {
        self.validate_tensor(tensor)?;
        self.backend.rustnn_resize_tensor(tensor, new_shape)
    }

    /// Reserve storage for the largest shape a tensor will take (rustnn extension); see
    /// [`Self::rustnn_resize_tensor`].
    ///
    /// Returns [`Error::TensorCapacityError`] without changing the tensor if the
    /// requested capacity cannot hold its active shape, on every backend.
    #[tracing::instrument(
        name = "set_tensor_capacity",
        skip_all,
        err,
        level = "debug",
        fields(tensor_id = tensor.id, capacity = ?max_shape)
    )]
    pub fn rustnn_set_tensor_capacity(
        &mut self,
        tensor: &mut MLTensor,
        max_shape: &[u64],
    ) -> Result<()> {
        let requested_bytes = checked_tensor_capacity_bytes(tensor.data_type(), max_shape)?;
        // Preserve read/write storage's one-element minimum for zero extents.
        let required_bytes = checked_tensor_capacity_bytes(tensor.data_type(), tensor.shape())?
            .max(tensor.data_type().rustnn_storage_byte_length(1) as u64);
        if requested_bytes < required_bytes {
            return Err(Error::TensorCapacityError {
                requested_shape: max_shape.to_vec(),
                current_shape: tensor.shape().to_vec(),
                requested_bytes,
                required_bytes,
            });
        }
        self.validate_tensor(tensor)?;
        self.backend.rustnn_set_tensor_capacity(tensor, max_shape)
    }

    /// Snapshot the selected backend's diagnostics, or `None` if it does not report them.
    /// Counter meanings are specific to the [`BackendStatistics`] variant; they are not
    /// standardized WebNN metrics or a guarantee of measured accelerator placement.
    pub fn rustnn_backend_statistics(&self) -> Option<BackendStatistics> {
        self.backend.backend_statistics()
    }
}

#[cfg(test)]
mod test {
    use crate::{mlcontext::*, mlgraphbuilder::MLGraphBuilder, webnn_json::from_graph_json};

    #[test]
    fn capacity_shrink_is_rejected_before_calling_any_backend() {
        let mut context = MLContext {
            bypass_allowed_data_types_checks: false,
            allow_int4_uint4: false,
            id: 0,
            // All mutation methods panic, so reaching it would fail this test.
            backend: Box::new(crate::backends::DisabledContext {}),
            device: BackendDevice::LiteRt {
                device_type: DeviceType::Cpu,
            },
        };
        let mut tensor = MLTensor::new(
            0,
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 3]),
        );
        let error = context
            .rustnn_set_tensor_capacity(&mut tensor, &[2])
            .unwrap_err();
        std::assert_matches!(error, Error::TensorCapacityError {
            requested_shape, current_shape, requested_bytes: 8, required_bytes: 24,
        } if requested_shape == [2] && current_shape == [2, 3]);
        assert_eq!(tensor.shape(), [2, 3]);
        tensor.descriptor.set_shape(vec![0]);
        std::assert_matches!(
            context.rustnn_set_tensor_capacity(&mut tensor, &[0]),
            Err(Error::TensorCapacityError {
                requested_bytes: 0,
                required_bytes: 4,
                ..
            })
        );
        assert_eq!(tensor.shape(), [0]);
    }

    #[test]
    fn capacity_byte_counts_handle_scalars_packed_types_and_overflow() {
        assert_eq!(
            checked_tensor_capacity_bytes(MLOperandDataType::Float32, &[]).unwrap(),
            4
        );
        assert_eq!(
            checked_tensor_capacity_bytes(MLOperandDataType::Int4, &[3]).unwrap(),
            2
        );
        assert_eq!(
            checked_tensor_capacity_bytes(MLOperandDataType::Uint4, &[4]).unwrap(),
            2
        );
        for shape in [&[u64::MAX, 2][..], &[u64::MAX][..]] {
            assert!(checked_tensor_capacity_bytes(MLOperandDataType::Float32, shape).is_err());
        }
    }

    #[test]
    fn capacity_overflow_is_rejected_before_calling_any_backend() {
        let mut context = MLContext {
            bypass_allowed_data_types_checks: false,
            allow_int4_uint4: false,
            id: 0,
            backend: Box::new(crate::backends::DisabledContext {}),
            device: BackendDevice::LiteRt {
                device_type: DeviceType::Cpu,
            },
        };
        let mut tensor = MLTensor::new(
            0,
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![]),
        );
        assert!(matches!(
            context.rustnn_set_tensor_capacity(&mut tensor, &[u64::MAX]),
            Err(Error::GraphDispatchError { .. })
        ));
        assert!(tensor.shape().is_empty());
    }

    #[test]
    fn backend_statistics_are_optional() {
        // This backend uses the default trait method, without a runtime dependency.
        let context = MLContext {
            bypass_allowed_data_types_checks: false,
            allow_int4_uint4: false,
            id: 0,
            backend: Box::new(crate::backends::DisabledContext {}),
            device: BackendDevice::LiteRt {
                device_type: DeviceType::Cpu,
            },
        };
        assert_eq!(context.rustnn_backend_statistics(), None);
    }

    #[test]
    fn graph_without_backend_diagnostics_returns_none() {
        let graph = MLGraph::new(
            MLBackendGraph::PhantomData(PhantomData),
            &GraphInfo::default(),
        )
        .unwrap();
        assert_eq!(graph.rustnn_load_diagnostics(), None);
    }

    fn create_add_graph_context_and_graph() -> Option<(MLContext<'static>, MLGraph<'static>)> {
        let contents = r#"
webnn_graph "sample_graph" v1 {
  inputs {
    lhs: f32[2, 2];
  }

  consts {
    rhs: f32[2, 2] @scalar(1.0);
  }

  nodes {
    sum = add(lhs, rhs);
  }

  outputs { sum; }
}"#;

        crate::instrumentation::test_support::init_subscriber();
        let sanitized = crate::loader::sanitize_webnn_identifiers(contents);
        let graph_json = webnn_graph::parser::parse_wg_text(&sanitized).unwrap();
        let graph_info = from_graph_json(&graph_json).unwrap();

        let context = MLContext::create(&MLContextOptions::new(MLPowerPreference::Default, true));
        if matches!(context, Err(crate::error::Error::NoBackendAvailable { .. })) {
            return None;
        };

        let mut context = context.unwrap();
        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let graph = builder.build_graph_info(graph_info).unwrap();
        drop(builder);

        Some((context, graph))
    }

    fn rw_tensor_desc(shape: Vec<u64>) -> MLTensorDescriptor {
        MLTensorDescriptor::new(crate::operator_enums::MLOperandDataType::Float32, shape)
            .to_writable()
            .to_readable()
    }

    #[test]
    fn test_tensor_desc() {
        let default_operand_desc = MLOperandDescriptor::default();
        let mut default_tensor_desc = MLTensorDescriptor::default();
        assert_eq!(default_tensor_desc.shape(), default_operand_desc.shape());
        assert_eq!(
            default_tensor_desc.data_type(),
            default_operand_desc.data_type()
        );
        assert_eq!(default_tensor_desc.data_type(), MLOperandDataType::Float32);
        assert!(!default_tensor_desc.writable());
        assert!(!default_tensor_desc.readable());
        default_tensor_desc.set_writable(true);
        assert!(default_tensor_desc.writable());
        default_tensor_desc.set_writable(true);
        assert!(default_tensor_desc.writable());

        let desc = MLTensorDescriptor::new(MLOperandDataType::Float16, vec![3, 4]);
        let op_desc = MLOperandDescriptor::new(MLOperandDataType::Float16, vec![3, 4]);
        assert_eq!(*desc.operand_descriptor(), op_desc);
    }

    #[test]
    fn test_backend_hint() {
        crate::instrumentation::test_support::init_subscriber();
        let context = MLContext::create(
            &MLContextOptions::new(MLPowerPreference::Default, true)
                .with_rustnn_backend_hint(Backend::Onnx),
        );
        if matches!(
            context,
            Err(crate::error::Error::NoBackendAvailableForBackendHint { .. })
        ) {
            return;
        };
        assert_eq!(context.unwrap().rustnn_backend(), Backend::Onnx);
    }
    #[test]
    fn test_create_context() {
        crate::instrumentation::test_support::init_subscriber();
        let context = MLContext::create(&MLContextOptions::new(MLPowerPreference::Default, true));
        if matches!(context, Err(crate::error::Error::NoBackendAvailable { .. })) {
            return;
        };

        let mut context = context.unwrap();
        dbg!(&context);
        let mut desc = MLTensorDescriptor::new(
            crate::operator_enums::MLOperandDataType::Float32,
            [2, 2].to_vec(),
        );
        desc.set_readable(true);
        desc.set_writable(true);
        let tensor = context.create_tensor(&desc).unwrap();

        let upload = vec![1.0f32, 2., 3., 4.];
        let mut download = vec![0.0f32; 4];
        context.write_tensor(&tensor, &upload).unwrap();
        context.read_tensor(&tensor, &mut download).unwrap();
        assert_eq!(&upload, &download);
    }

    #[test]
    fn test_destroy_tensor_is_shared_and_idempotent() {
        let context = MLContext::create(&MLContextOptions::new(MLPowerPreference::Default, true));
        if matches!(context, Err(crate::error::Error::NoBackendAvailable { .. })) {
            return;
        }

        let mut context = context.unwrap();
        let desc = rw_tensor_desc(vec![2]);
        let tensor = context.create_tensor(&desc).unwrap();
        let clone = tensor.clone();

        assert!(!tensor.destroyed());
        clone.destroy(&mut context).unwrap();
        assert!(tensor.destroyed());
        assert!(clone.destroyed());

        // The WebNN destroy operation is idempotent.
        tensor.destroy(&mut context).unwrap();

        assert!(matches!(
            context.write_tensor(&tensor, &[1.0f32, 2.0]),
            Err(crate::error::Error::TensorDestroyed { .. })
        ));
        let mut output = [0.0f32; 2];
        assert!(matches!(
            context.read_tensor(&tensor, &mut output),
            Err(crate::error::Error::TensorDestroyed { .. })
        ));
    }

    #[test]
    fn test_destroy_tensor_rejects_wrong_context() {
        let first = MLContext::create(&MLContextOptions::new(MLPowerPreference::Default, true));
        let second = MLContext::create(&MLContextOptions::new(MLPowerPreference::Default, true));
        if matches!(first, Err(crate::error::Error::NoBackendAvailable { .. }))
            || matches!(second, Err(crate::error::Error::NoBackendAvailable { .. }))
        {
            return;
        }

        let mut first = first.unwrap();
        let mut second = second.unwrap();
        let tensor = first.create_tensor(&rw_tensor_desc(vec![1])).unwrap();

        assert!(matches!(
            tensor.destroy(&mut second),
            Err(crate::error::Error::TensorContextMismatch { .. })
        ));
        assert!(!tensor.destroyed());
        tensor.destroy(&mut first).unwrap();
        assert!(tensor.destroyed());
    }

    #[test]
    fn test_dispatch() {
        let Some((mut context, mut graph)) = create_add_graph_context_and_graph() else {
            return;
        };
        dbg!(&context);
        let desc = rw_tensor_desc([2, 2].to_vec());

        let input_tensor = context.create_tensor(&desc).unwrap();
        let output_tensor = context.create_tensor(&desc).unwrap();
        let mut inputs = MLNamedTensors::new();
        inputs.insert("lhs", &input_tensor);
        let mut outputs = MLNamedTensors::new();
        outputs.insert("sum", &output_tensor);

        let upload = vec![1.0f32, 2., 3., 4.];
        let upload_f64 = vec![1.0, 2., 3., 4.];
        let mut download = vec![0.0f32; 4];
        context
            .write_tensor(&input_tensor, &upload_f64)
            .unwrap_err();
        context.write_tensor(&input_tensor, &upload).unwrap();
        context.dispatch(&mut graph, &inputs, &outputs).unwrap();
        context.read_tensor(&output_tensor, &mut download).unwrap();
        assert_eq!(&vec![2.0f32, 3., 4., 5.], &download);
    }

    #[test]
    fn test_dispatch_rejects_tensor_bound_as_input_and_output() {
        let descriptor = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let tensor = MLTensor::new(7, descriptor);
        let inputs = MLNamedTensors::from([("lhs", &tensor)]);
        let outputs = MLNamedTensors::from([("sum", &tensor)]);

        let err = validate_unique_tensor_bindings(&inputs, &outputs).unwrap_err();
        std::assert_matches!(
            err,
            crate::error::Error::DuplicateTensorBinding {
                first_binding,
                other_binding,
                ..
            } if first_binding == "lhs" && other_binding == "sum"
        );
    }

    #[test]
    fn test_dispatch_allows_same_name_for_distinct_input_and_output_tensors() {
        let descriptor = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let input_tensor = MLTensor::new(7, descriptor.clone());
        let output_tensor = MLTensor::new(8, descriptor);
        let inputs = MLNamedTensors::from([("value", &input_tensor)]);
        let outputs = MLNamedTensors::from([("value", &output_tensor)]);

        validate_unique_tensor_bindings(&inputs, &outputs).unwrap();
    }

    #[cfg(feature = "trtx-runtime")]
    #[test]
    fn test_trtx_cuda_graph_replay() {
        let Some((mut context, mut graph)) = create_add_graph_context_and_graph() else {
            return;
        };
        if context.rustnn_backend() != Backend::Trtx {
            return;
        }

        let desc = rw_tensor_desc([2, 2].to_vec());
        let input_tensor = context.create_tensor(&desc).unwrap();
        let output_tensor = context.create_tensor(&desc).unwrap();
        let inputs = MLNamedTensors::from([("lhs", &input_tensor)]);
        let outputs = MLNamedTensors::from([("sum", &output_tensor)]);

        for upload in [
            vec![1.0f32, 2., 3., 4.],
            vec![5.0f32, 6., 7., 8.],
            vec![9.0f32, 10., 11., 12.],
        ] {
            context.write_tensor(&input_tensor, &upload).unwrap();
            context.dispatch(&mut graph, &inputs, &outputs).unwrap();

            let mut download = vec![0.0f32; 4];
            context.read_tensor(&output_tensor, &mut download).unwrap();
            assert_eq!(
                upload.iter().map(|value| value + 1.0).collect::<Vec<_>>(),
                download
            );
        }
    }

    #[test]
    fn test_dispatch_invalid_input_name_error_message() {
        let Some((mut context, mut graph)) = create_add_graph_context_and_graph() else {
            return;
        };

        let desc = rw_tensor_desc([2, 2].to_vec());
        let input_tensor = context.create_tensor(&desc).unwrap();
        let output_tensor = context.create_tensor(&desc).unwrap();
        let mut inputs = MLNamedTensors::new();
        inputs.insert("invalid_input", &input_tensor);
        let mut outputs = MLNamedTensors::new();
        outputs.insert("sum", &output_tensor);

        let err = context.dispatch(&mut graph, &inputs, &outputs).unwrap_err();
        std::assert_matches!(
            err,
            crate::error::Error::GraphDispatchError { source }
                if source.to_string() == "missing runtime input tensor `lhs`"
        );
    }

    #[test]
    fn test_dispatch_invalid_input_shape_error_message() {
        let Some((mut context, mut graph)) = create_add_graph_context_and_graph() else {
            return;
        };

        let desc = rw_tensor_desc([2, 3].to_vec());
        let input_tensor = context.create_tensor(&desc).unwrap();
        let output_tensor = context.create_tensor(&desc).unwrap();
        let mut inputs = MLNamedTensors::new();
        inputs.insert("lhs", &input_tensor);
        let mut outputs = MLNamedTensors::new();
        outputs.insert("sum", &output_tensor);

        let err = context.dispatch(&mut graph, &inputs, &outputs).unwrap_err();
        std::assert_matches!(
            err,
            crate::error::Error::GraphDispatchError { source }
                if source.to_string()
                    == "runtime input tensor `lhs` dimension 1 mismatch (expected 2, got 3)"
        );
    }

    #[test]
    fn test_dispatch_invalid_output_shape_error_message() {
        let Some((mut context, mut graph)) = create_add_graph_context_and_graph() else {
            return;
        };

        let in_desc = rw_tensor_desc([2, 2].to_vec());
        let out_desc = rw_tensor_desc([2, 3].to_vec());
        let input_tensor = context.create_tensor(&in_desc).unwrap();
        let output_tensor = context.create_tensor(&out_desc).unwrap();
        let mut inputs = MLNamedTensors::new();
        inputs.insert("lhs", &input_tensor);
        let mut outputs = MLNamedTensors::new();
        outputs.insert("sum", &output_tensor);

        let err = context.dispatch(&mut graph, &inputs, &outputs).unwrap_err();
        std::assert_matches!(
            err,
            crate::error::Error::GraphDispatchError { source }
                if source.to_string()
                    == "runtime output tensor `sum` dimension 1 mismatch (expected 2, got 3)"
        );
    }
}
