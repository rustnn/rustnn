//! Execution backends behind [`crate::mlcontext::MLContext`].
//!
//! A backend implements the crate-private `MLBackendContext` and `MLBackendBuilder` traits:
//! it owns device tensors, converts a graph with its converter from [`crate::converters`],
//! compiles it once into an `MLGraph`, and executes `dispatch` calls against persistent
//! tensors. Backends that are not compiled in are replaced by `DisabledContext` aliases so the
//! selection code in [`crate::backend_selection`] type-checks under every feature set.
//!
//! | Module | Feature | Notes |
//! |---|---|---|
//! | `ort` | `onnx-runtime` | ONNX Runtime sessions; lists CPU/GPU/NPU execution-provider devices |
//! | `trtx` | `trtx-runtime` | TensorRT-RTX engines with refittable weights, engine and runtime caches, CUDA graphs |
//! | `migraphx` | `migraphx-runtime` | MIGraphX programs on a ROCm GPU from the ONNX converter's output; HIP device tensors, optional program cache |
//! | `coreml` | `coreml-runtime` | CoreML MLProgram compiled on macOS; failing shims elsewhere |
//! | `litert` | `litert-runtime` | LiteRT interpreter over a TFLite flatbuffer |
//! | `burn` | `burn-cpu-runtime` | Burn NdArray CPU interpreter with host tensor storage |
//! | `cann` | `cann-runtime`, `cann-runtime-mock` | Huawei HiAI/CANN on OpenHarmony |
//! | `webnn` | `webnn-runtime` | Browser WebNN through generated bindings (`wasm32`) |

use crate::mlcontext::{self, RustNNOptions};

#[cfg(feature = "burn-cpu-runtime")]
pub(crate) mod burn;
pub mod caching;
#[cfg(any(
    feature = "onnx-runtime",
    feature = "burn-cpu-runtime",
    feature = "migraphx-runtime",
    test
))]
pub(crate) mod tensors;

#[cfg(feature = "coreml-runtime")]
pub mod coreml;
#[cfg(feature = "coreml-runtime")]
pub(crate) mod coreml_bundle_cache;

#[cfg(feature = "onnx-runtime")]
pub mod ort;

#[cfg(feature = "trtx-runtime")]
pub mod trtx;

#[cfg(feature = "migraphx-runtime")]
pub mod migraphx;

#[cfg(feature = "litert-runtime")]
pub mod litert;

#[cfg(any(feature = "cann-runtime", feature = "cann-runtime-mock"))]
pub mod cann;

/// Browser WebNN bindings generated from the specification IDL (`wasm32` only).
#[cfg(feature = "webnn-runtime")]
#[allow(missing_docs)]
pub mod webnn;

#[derive(Debug)]
pub(crate) struct DisabledContext {}

impl DisabledContext {
    // Shared constructor for the device-typed disabled backends (CoreML, LiteRT).
    // Both alias `DisabledContext`, so this must be defined exactly once to avoid
    // duplicate-definition errors when more than one such backend is disabled.
    #[allow(dead_code)]
    pub(crate) fn new_from_device_type(
        _device_type: crate::backend_selection::DeviceType,
        _options: Option<&RustNNOptions>,
    ) -> crate::error::Result<Self> {
        panic!("Tried to create a disabled device-typed backend");
    }
}

impl<'context> mlcontext::MLBackendContext<'context> for DisabledContext {
    fn accelerated(&self) -> bool {
        panic!("RustNN is expected to never use a disabled backend")
    }

    fn create_builder<'builder>(
        &mut self,
    ) -> crate::error::Result<Box<dyn mlcontext::MLBackendBuilder<'context, 'builder> + 'builder>>
    where
        'context: 'builder,
    {
        panic!("RustNN is expected to never use a disabled backend")
    }

    fn create_tensor(
        &mut self,
        _descriptor: &mlcontext::MLTensorDescriptor,
    ) -> crate::error::Result<mlcontext::MLTensor> {
        panic!("RustNN is expected to never use a disabled backend")
    }

    fn create_constant_tensor(
        &mut self,
        _descriptor: &mlcontext::MLTensorDescriptor,
        _input_data: &[u8],
    ) -> crate::error::Result<mlcontext::MLTensor> {
        panic!("RustNN is expected to never use a disabled backend")
    }

    fn read_tensor(
        &mut self,
        _tensor: &mlcontext::MLTensor,
        _array: &mut [u8],
    ) -> crate::error::Result<()> {
        panic!("RustNN is expected to never use a disabled backend")
    }

    fn write_tensor(
        &mut self,
        _tensor: &mlcontext::MLTensor,
        _array: &[u8],
    ) -> crate::error::Result<()> {
        panic!("RustNN is expected to never use a disabled backend")
    }

    fn dispatch(
        &mut self,
        _graph: &mut mlcontext::MLGraph,
        _inputs: &mlcontext::MLNamedTensors,
        _outputs: &mlcontext::MLNamedTensors,
    ) -> crate::error::Result<()> {
        panic!("RustNN is expected to never use a disabled backend")
    }

    fn rustnn_resize_tensor(
        &mut self,
        _tensor: &mut mlcontext::MLTensor,
        _new_shape: &[u64],
    ) -> crate::error::Result<()> {
        panic!("RustNN is expected to never use a disabled backend")
    }

    fn rustnn_set_tensor_capacity(
        &mut self,
        _tensor: &mut mlcontext::MLTensor,
        _max_shape: &[u64],
    ) -> crate::error::Result<()> {
        panic!("RustNN is expected to never use a disabled backend")
    }
}

/// Disabled ONNX Runtime backend (built without `onnx-runtime`).
#[cfg(not(feature = "onnx-runtime"))]
pub mod ort {

    pub(crate) use crate::backends::DisabledContext as OrtContext;
    use crate::mlcontext::RustNNOptions;

    impl OrtContext {
        pub(crate) fn new_from_ep_idx(
            _device_idx: usize,
            _options: Option<&RustNNOptions>,
        ) -> crate::error::Result<Self> {
            panic!("Tried to create disabled ONNX backend");
        }
    }
}

/// Disabled TensorRT-RTX backend (built without `trtx-runtime`).
#[cfg(not(feature = "trtx-runtime"))]
pub mod trtx {
    pub(crate) use crate::backends::DisabledContext as TrtxContext;
    use crate::mlcontext::RustNNOptions;

    impl TrtxContext {
        pub(crate) fn new(
            _cuda_device_idx: u32,
            _options: Option<&RustNNOptions>,
        ) -> crate::error::Result<Self> {
            panic!("Tried to create disabled Trtx backend");
        }
    }
}

/// Disabled CANN backend (built without `cann-runtime`).
#[cfg(not(any(feature = "cann-runtime", feature = "cann-runtime-mock")))]
pub mod cann {
    pub(crate) use crate::backends::DisabledContext as CannContext;
}

/// Disabled CoreML backend (built without `coreml-runtime`).
#[cfg(not(feature = "coreml-runtime"))]
pub mod coreml {
    pub(crate) use crate::backends::DisabledContext as CoremlContext;
}

/// Disabled LiteRT backend (built without `litert-runtime`);
#[cfg(not(feature = "litert-runtime"))]
pub mod litert {
    pub(crate) use crate::backends::DisabledContext as LiteRtContext;
}
