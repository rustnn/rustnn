//! NVIDIA TensorRT-RTX backend (`trtx-runtime` feature).
//!
//! Graphs are lowered with [`TrtxConverter`] straight into a TensorRT network, built into an
//! engine, and executed with device tensors on a CUDA stream. Constants are marked
//! refittable and set after the build, so engines are cached by topology (not weights) in
//! the `trtx` cache category; the TensorRT runtime (JIT) cache lives in `trtx-jit`. Cache keys
//! include a hash of the converter sources so converter edits invalidate stale engines.
//! Behaviour is tuned with [`TrtxOptions`]; `TRTX_JSON_DUMP_PATH` dumps engine layer JSON.
//!
#![doc = include_str!("../../docs/integration/tensorrt.md")]

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ops::Deref;
use std::sync::LazyLock;

use cudarc::driver::CudaStream;
use cudarc::driver::{CudaContext, DriverError, result, sys};
use cudarc::driver::{CudaEvent, DevicePtr, DevicePtrMut};
use cudarc::driver::{CudaSlice, PinnedHostSlice};
use log::debug;
use log::info;
use log::trace;
use log::warn;
use std::sync::{Arc, Mutex};
use trtx::CudaEngine;
use trtx::ExecutionContext;
use trtx::Refitter;
use trtx::host_memory::HostMemory;

use crate::GraphInfo;
use crate::backends::caching::CacheResult;
#[cfg(not(feature = "zstd-cache-compression"))]
use crate::backends::caching::DefaultCache as TrtxCache;
use crate::backends::caching::PersistentCache;
#[cfg(feature = "zstd-cache-compression")]
use crate::backends::caching::ZstdCompressedFileCache as TrtxCache;
use crate::converters::TrtxConverter;
use crate::converters::trtx_logger as LOGGER;
use crate::error::Error;
use crate::host_buffer::{HostBuffer, HostTensorStorage};

use crate::error::GraphBuilderError;
use crate::graph::WeightsToHash;
use crate::mlcontext::MLTensor;
use crate::mlcontext::RustNNOptions;
use crate::mlcontext::{ListDevices, MLOperand};
use crate::mlcontext::{MLBackendBuilder, MLGraph, MLNamedTensors};
use crate::mlcontext::{MLBackendContext, MLBackendGraph};
use crate::mlcontextoptions::TrtxOptions;

/// Reexport [trtx::dynamically_load_tensorrt] so RustNN users (like pywebnn) can hint to location
/// of TensorRT library without adding trtx as dependency themselves
pub use trtx::dynamically_load_tensorrt;
/// Reexport TensorRT version information. Useful for users of [dynamically_load_tensorrt]
pub use trtx::trtx_sys::{
    get_tensorrt_major_version, get_tensorrt_minor_version, get_tensorrt_patch_version,
};

const TRTX_JSON_DUMP_PATH_ENV_VAR: &str = "TRTX_JSON_DUMP_PATH";

// TODO: also used in trtexec-rs. Should be part of trtx API?
enum HostMemoryOrVec<'memory> {
    HostMemory(HostMemory<'memory>),
    Cow(Cow<'memory, [u8]>),
}

impl<'memory> AsRef<[u8]> for HostMemoryOrVec<'memory> {
    fn as_ref(&self) -> &[u8] {
        match self {
            HostMemoryOrVec::HostMemory(host_memory) => host_memory.as_ref(),
            HostMemoryOrVec::Cow(items) => items.as_ref(),
        }
    }
}

impl<'memory> Deref for HostMemoryOrVec<'memory> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_ref()
    }
}

impl<'buffer> From<HostMemory<'buffer>> for HostMemoryOrVec<'buffer> {
    fn from(value: HostMemory<'buffer>) -> Self {
        HostMemoryOrVec::HostMemory(value)
    }
}
impl<'memory> From<Cow<'memory, [u8]>> for HostMemoryOrVec<'memory> {
    fn from(value: Cow<'memory, [u8]>) -> Self {
        HostMemoryOrVec::Cow(value)
    }
}

/// Errors of the TensorRT-RTX backend.
///
/// Variant fields carry the values named in the message; they are not documented separately.
#[derive(Debug, thiserror::Error)]
#[allow(missing_docs)]
pub enum TrtxError {
    /// A CUDA driver call failed.
    #[error("Cuda driver error: {source}")]
    CudaError {
        #[from]
        source: DriverError,
    },
    /// A TensorRT call failed.
    #[error("TensorRT error: {source}")]
    TrtxError {
        #[from]
        source: trtx::Error,
    },
    /// No cached engine and `TrtxOptions::fail_on_cache_miss` forbids building one.
    #[error(
        "Engine cache miss: cache_key={cache_key:?}. Failed engine build because TrtxOptions::fail_on_cache_miss options was enabled"
    )]
    TrtxEngineCacheMiss { cache_key: Option<String> },
    /// TensorRT rejected the refit of a constant operand. TensorRT itself only
    /// reports the weight name; "cannot be refitted" means the builder folded
    /// the constant into its consumers, which the converter must then mark as
    /// non-refittable.
    #[error(
        "Failed to refit constant operand {operand_id} ({:?} {:?}, consumed by {consumers:?}): {source}",
        .operand.descriptor.data_type,
        .operand.descriptor.static_or_max_shape()
    )]
    ConstantRefitFailed {
        operand_id: u32,
        operand: crate::Operand,
        consumers: Vec<String>,
        #[source]
        source: trtx::Error,
    },
}
/// Result of TensorRT-RTX backend operations.
pub type TrtxResult<T> = std::result::Result<T, TrtxError>;

// TODO: the mapping to GraphDispatchError/TensorReadError/TensorWriteError
// should be done for all backends in mlcontext.rs
trait ToDispatchResult<T> {
    fn to_dispatch_result(self) -> crate::error::Result<T>;
}

impl<T> ToDispatchResult<T> for trtx::Result<T> {
    fn to_dispatch_result(self) -> crate::error::Result<T> {
        self.map_err(|e| crate::error::Error::GraphDispatchError { source: e.into() })
    }
}
impl<T> ToDispatchResult<T> for std::result::Result<T, DriverError> {
    fn to_dispatch_result(self) -> crate::error::Result<T> {
        self.map_err(|e| crate::error::Error::GraphDispatchError { source: e.into() })
    }
}

trait ToReadTensorResult<T> {
    fn to_read_tensor_result(
        self,
        get_tensor: impl FnOnce() -> MLTensor,
    ) -> crate::error::Result<T>;
}

impl<T> ToReadTensorResult<T> for std::result::Result<T, DriverError> {
    fn to_read_tensor_result(
        self,
        get_tensor: impl FnOnce() -> MLTensor,
    ) -> crate::error::Result<T> {
        self.map_err(|e| crate::error::Error::TensorReadError {
            source: Box::new(e),
            tensor: get_tensor(),
        })
    }
}

trait ToWriteTensorResult<T> {
    fn to_write_tensor_result(
        self,
        get_tensor: impl FnOnce() -> MLTensor,
    ) -> crate::error::Result<T>;
}

impl<T> ToWriteTensorResult<T> for std::result::Result<T, DriverError> {
    fn to_write_tensor_result(
        self,
        get_tensor: impl FnOnce() -> MLTensor,
    ) -> crate::error::Result<T> {
        self.map_err(|e| crate::error::Error::TensorWriteError {
            source: Box::new(e),
            tensor: get_tensor(),
        })
    }
}

pub(crate) struct TrtxGraph<'context> {
    exec: ExecutionContext<'context>,
    _engine: CudaEngine<'context>,
    cuda_stream: Arc<CudaStream>,
    cuda_graphs: HashMap<Vec<(bool, String, usize)>, CapturedCudaGraph>,
    input_consumed: CudaEvent,
    notification_stream: Arc<CudaStream>,
    inference_count: u64,
}

struct CapturedCudaGraph {
    graph: sys::CUgraph,
    executable: sys::CUgraphExec,
    stream: Arc<CudaStream>,
    inputs_reusable: CudaEvent,
}

impl CapturedCudaGraph {
    fn finish_capture(
        stream: &Arc<CudaStream>,
        inputs_reusable: CudaEvent,
    ) -> std::result::Result<Self, DriverError> {
        stream.context().bind_to_thread()?;
        let graph = unsafe { result::stream::end_capture(stream.cu_stream()) }?;
        if graph.is_null() {
            return Err(DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE));
        }

        let mut executable = MaybeUninit::uninit();
        if let Err(error) =
            unsafe { sys::cuGraphInstantiateWithFlags(executable.as_mut_ptr(), graph, 0).result() }
        {
            let _ = unsafe { result::graph::destroy(graph) };
            return Err(error);
        }

        Ok(Self {
            graph,
            executable: unsafe { executable.assume_init() },
            stream: Arc::clone(stream),
            inputs_reusable,
        })
    }

    fn launch(&self, cuda_stream: &CudaStream) -> std::result::Result<(), DriverError> {
        cuda_stream.context().bind_to_thread()?;
        unsafe { result::graph::launch(self.executable, cuda_stream.cu_stream()) }
    }
}

// Export TensorRT's captured input-consumed dependency as an event that streams
// outside the CUDA graph can wait on. The notification branch rejoins the capture
// stream, but its external event can fire before the remaining inference work.
fn capture_input_notification(
    inference_stream: &CudaStream,
    notification_stream: &CudaStream,
    input_consumed: &CudaEvent,
    inputs_reusable: &CudaEvent,
) -> std::result::Result<(), DriverError> {
    notification_stream.wait(input_consumed)?;
    // SAFETY: Both streams and events belong to the same context. The wait above
    // joins notification_stream to the active capture before recording externally.
    unsafe {
        sys::cuEventRecordWithFlags(
            inputs_reusable.cu_event(),
            notification_stream.cu_stream(),
            sys::CUevent_record_flags::CU_EVENT_RECORD_EXTERNAL as u32,
        )
        .result()?
    };
    inference_stream.join(notification_stream)
}

impl Drop for CapturedCudaGraph {
    fn drop(&mut self) {
        if let Err(error) = self.stream.context().bind_to_thread() {
            warn!("Failed to destroy captured CUDA graph: {error}");
            return;
        }
        if let Err(error) = unsafe { result::graph::exec_destroy(self.executable) } {
            warn!("Failed to destroy captured CUDA graph executable: {error}");
        }
        if let Err(error) = unsafe { result::graph::destroy(self.graph) } {
            warn!("Failed to destroy captured CUDA graph: {error}");
        }
    }
}

fn enqueue_inference_v3(
    exec: &mut ExecutionContext<'_>,
    inference_stream: &CudaStream,
) -> crate::error::Result<()> {
    unsafe { exec.enqueue_v3(inference_stream.cu_stream() as *mut c_void) }.to_dispatch_result()
}

impl std::fmt::Debug for TrtxGraph<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrtxGraph")
            .field("engine", &"")
            .field("exec", &self.exec.name())
            .field("cuda_stream", &self.cuda_stream)
            .field("cuda_graph_count", &self.cuda_graphs.len())
            .field("inference_count", &self.inference_count)
            .finish()
    }
}

// SAFETY: `TrtxGraph` exclusively owns its TensorRT engine/execution context
// (kept alive by an `Arc`), captured CUDA graphs and stream, and is `!Sync`, so a
// move never permits concurrent use. Safety depends on these invariants:
// - bind the CUDA context to the calling thread in every entry point, incl. `Drop`;
// - use the stream/engine from one thread at a time and don't share or hand
//   those handles to another owner;
// - don't register stream callbacks/host functions that assume the enqueuing
//   thread or capture thread-local state.
// TensorRT's own callbacks (`DebugListener`, `Profiler`, `ErrorRecorder`) are
// `Send + Sync` and unaffected.
unsafe impl Send for TrtxGraph<'_> {}

impl Drop for TrtxGraph<'_> {
    fn drop(&mut self) {
        // TensorRT and CUDA release device resources in their destructors, so the
        // context must be current on whichever thread drops the graph.
        if let Err(error) = self.cuda_stream.context().bind_to_thread() {
            warn!("Failed to bind the CUDA context while dropping a TensorRT graph: {error}");
        }
    }
}

#[derive(Debug)]
pub(crate) struct TrtxTensor {
    // todo: make all allocs owned by backend, only have view here
    memory: CudaSlice<u8>,
    stream: Arc<CudaStream>,
}

impl TrtxTensor {
    fn new(cuda_ctx: &Arc<CudaContext>, size: usize) -> TrtxResult<Self> {
        debug!("Allocating CUDA tensor of size {size}");
        let stream = cuda_ctx.new_stream()?;
        let memory = stream.alloc_zeros(size)?;
        Ok(Self { memory, stream })
    }
}

/// A backend-owned pinned allocation with one stream ordering all its accesses.
#[derive(Debug)]
pub(crate) struct HostTensor {
    memory: Option<PinnedHostSlice<u8>>,
    ptr: *mut u8,
    len: usize,
    stream: Arc<CudaStream>,
    failed: bool,
}
// SAFETY: The pointer aliases the allocation owned by memory. Access is protected
// by MLContext borrows: device submission needs &mut MLContext and host references
// borrow the context until released. All GPU accesses use this tensor's stream.
unsafe impl Send for HostTensor {}
unsafe impl Sync for HostTensor {}
impl HostTensor {
    fn new(context: &Arc<CudaContext>, len: usize) -> Result<Self, DriverError> {
        let stream = context.new_stream()?;
        // SAFETY: Initialize every byte immediately, before exposing storage.
        // Cacheable pinned memory supports efficient CPU reads as well as writes.
        let mut memory = unsafe { context.alloc_pinned_with_flags::<u8>(len.max(1), 0)? };
        let ptr = memory.as_mut_ptr()?;
        // SAFETY: This is a new allocation of at least len.max(1) writable bytes.
        unsafe { ptr.write_bytes(0, len.max(1)) };
        Ok(Self {
            memory: Some(memory),
            ptr,
            len,
            stream,
            failed: false,
        })
    }
    fn sync(&self) -> crate::error::Result<()> {
        if self.failed {
            return Err(Error::HostBufferError {
                source: "host tensor timeline failed".into(),
            });
        }
        self.stream
            .synchronize()
            .map_err(|source| Error::HostBufferError {
                source: source.into(),
            })
    }
    pub(crate) fn read(&self) -> crate::error::Result<&[u8]> {
        self.sync()?;
        // SAFETY: The timeline is drained and the returned reference borrows the
        // context, excluding further submissions or allocation destruction.
        Ok(unsafe { std::slice::from_raw_parts(self.ptr, self.len) })
    }
    pub(crate) fn write(&mut self) -> crate::error::Result<&mut [u8]> {
        self.sync()?;
        // SAFETY: Exclusive context access and a drained timeline exclude both
        // host aliases and GPU work for this reference's lifetime.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) })
    }
}
impl Drop for HostTensor {
    fn drop(&mut self) {
        if let Err(error) = self.stream.synchronize() {
            log::error!("Cannot free pinned host tensor with unresolved GPU work: {error}");
            // CUDA may still reference this allocation. Retain its owning CUDA
            // context and allocation instead of freeing memory still in use.
            std::mem::forget(self.memory.take());
        }
    }
}

pub(crate) struct TrtxContext<'context> {
    host_tensors: crate::host_buffer::HostTensorStore,
    cuda_ctx: Arc<CudaContext>,
    device_cache_id: String,
    tensors: Vec<TrtxTensor>,
    events: Vec<CudaEvent>,
    runtime: Arc<Mutex<trtx::Runtime<'context>>>,
    config: Arc<Mutex<trtx::BuilderConfig<'context>>>, // needs to be destroyed before builder
    builder: Arc<Mutex<trtx::Builder<'context>>>,
    options: TrtxOptions,
}

impl std::fmt::Debug for TrtxContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrtxContext")
            .field("cuda_ctx", &self.cuda_ctx)
            .field("tensors", &self.tensors)
            //.field("logger", &self.logger)
            //.field("runtime", &self.runtime)
            .finish()
    }
}

impl<'context> TrtxContext<'context> {
    fn transfer_host_tensor(
        &mut self,
        tensor: &MLTensor,
        buffer: &HostBuffer,
        download: bool,
    ) -> crate::error::Result<()> {
        let host = self.host_tensors.cuda_mut(buffer.id)?;
        if host.failed {
            return Err(Error::HostBufferError {
                source: "host tensor timeline failed".into(),
            });
        }
        let device = &mut self.tensors[tensor.id];
        let result = (|| -> Result<(), DriverError> {
            // Merge the device tensor's prior uses into the host buffer timeline.
            // These are GPU event waits, not CPU synchronization.
            host.stream.join(&device.stream)?;
            if download {
                let (src, _record) = device.memory.device_ptr(&host.stream);
                // SAFETY: Backend tables retain both allocations until shutdown.
                // Every access to host.ptr is ordered on host.stream. No host
                // references exist while mutable context access submits this copy.
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        host.ptr.cast(),
                        src,
                        buffer.len(),
                        host.stream.cu_stream(),
                    )
                }
                .result()?;
            } else {
                let (dst, _record) = device.memory.device_ptr_mut(&host.stream);
                // SAFETY: Same ownership and timeline guarantees as downloads.
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        dst,
                        host.ptr.cast(),
                        buffer.len(),
                        host.stream.cu_stream(),
                    )
                }
                .result()?;
            }
            // Future inference, copies or resizing of the device tensor must
            // follow this transfer. This also merges different host timelines
            // when they access the same device tensor.
            device.stream.join(&host.stream)?;
            Ok(())
        })();
        if result.is_err() && host.stream.synchronize().is_err() {
            // Only the exceptional path drains on the CPU. Refuse later access
            // if a partially submitted transfer cannot be proved complete.
            host.failed = true;
        }
        if download {
            result.to_read_tensor_result(|| tensor.clone())
        } else {
            result.to_write_tensor_result(|| tensor.clone())
        }
    }

    pub(crate) fn new(cuda_device_idx: u32, options: Option<&RustNNOptions>) -> TrtxResult<Self> {
        // this retains the primary context
        let cuda_ctx = CudaContext::new(cuda_device_idx as usize)?;
        Self::from_cuda_context(cuda_ctx, options)
    }

    fn from_cuda_context(
        cuda_ctx: Arc<CudaContext>,
        options: Option<&RustNNOptions>,
    ) -> TrtxResult<Self> {
        let device_cache_id = cuda_device_cache_id(&cuda_ctx)?;
        let mut builder = trtx::Builder::new(&LOGGER)?;
        let mut config = builder.create_config()?;
        // Strip marked weights weights from engine and makes them refittable, keeps other weights
        // (mostly scalars)
        config.set_flag(trtx::trtx_sys::BuilderFlag::kREFIT_INDIVIDUAL);
        config.set_flag(trtx::trtx_sys::BuilderFlag::kSTRIP_PLAN);
        // Keep float32 math at full precision, matching the GraphConverter path:
        // TF32 matmul/conv rounds mantissas to 10 bits and drifts many ULP from
        // CPU references (WebNN conformance compares against strict IEEE fp32).
        config.clear_flag(trtx::trtx_sys::BuilderFlag::kTF32);
        if std::env::var(TRTX_JSON_DUMP_PATH_ENV_VAR).is_ok() {
            config.set_profiling_verbosity(trtx::ProfilingVerbosity::kDETAILED);
        }
        let config = Arc::new(config.into());
        let runtime = Arc::new(trtx::Runtime::new(&LOGGER)?.into());
        debug!("Created new TrtxContext");
        Ok(Self {
            cuda_ctx,
            device_cache_id,
            host_tensors: Default::default(),
            tensors: vec![],
            events: vec![],
            runtime,
            builder: Arc::new(builder.into()),
            config,
            options: options.unwrap_or(&RustNNOptions::default()).trtx.clone(),
        })
    }
}

fn cuda_device_cache_id(cuda_ctx: &CudaContext) -> std::result::Result<String, DriverError> {
    let combined =
        cuda_ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GPU_PCI_DEVICE_ID)? as u32;
    let compute_major = cuda_ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?
        as u32;
    let compute_minor = cuda_ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?
        as u32;
    Ok(format_cuda_device_cache_id(
        combined,
        compute_major,
        compute_minor,
    ))
}

fn format_cuda_device_cache_id(combined: u32, compute_major: u32, compute_minor: u32) -> String {
    // CUDA packs the PCI device ID into the high 16 bits and the vendor ID into the low 16 bits.
    let vendor_id = combined & 0xffff;
    let device_id = combined >> 16;
    format!("{vendor_id:04x}_{device_id:04x}_sm{compute_major}{compute_minor}")
}

#[cfg(not(feature = "trtx-enterprise"))]
impl Drop for TrtxContext<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.cuda_ctx.bind_to_thread() {
            warn!(
                "Failed to bind CUDA device {} before saving its TensorRT JIT cache: {error}",
                self.device_cache_id
            );
            return;
        }

        let runtime_cache = TRTX_RUNTIME_CACHE
            .lock()
            .unwrap()
            .get(&self.device_cache_id)
            .cloned();
        let Some(runtime_cache) = runtime_cache else {
            return;
        };

        let serialized = match runtime_cache.serialize() {
            Ok(serialized) => serialized,
            Err(error) => {
                warn!(
                    "Failed to serialize TensorRT JIT cache for CUDA device {}: {error}",
                    self.device_cache_id
                );
                return;
            }
        };
        if let Ok(cache) = JIT_CACHE.as_ref()
            && let Err(error) = cache.set(&jit_cache_disk_key(&self.device_cache_id), &serialized)
        {
            warn!(
                "Failed to save TensorRT JIT cache for CUDA device {}: {error}",
                self.device_cache_id
            );
        }
    }
}

#[allow(dead_code)]
pub(crate) struct TrtxBuilder<'builder> {
    network: Mutex<Option<trtx::NetworkDefinition<'builder>>>,
    builder: Arc<Mutex<trtx::Builder<'builder>>>,
    config: Arc<Mutex<trtx::BuilderConfig<'builder>>>,
    cuda_context: Arc<CudaContext>,
    runtime: Arc<Mutex<trtx::Runtime<'builder>>>,
    device_cache_id: String,
    operands: HashMap<String, MLOperand>,
    caching_enabled: bool,
    #[cfg(not(feature = "trtx-enterprise"))]
    runtime_cache_enabled: bool,
    fail_on_cache_miss: bool,
}

impl std::fmt::Debug for TrtxBuilder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrtxBuilder").finish()
    }
}

const SOURCE_HASH: &str = include_str!(concat!(env!("OUT_DIR"), "/source_hash.txt"));

static ENGINE_CACHE: LazyLock<CacheResult<TrtxCache>> = LazyLock::new(|| TrtxCache::new("trtx"));
#[cfg(not(feature = "trtx-enterprise"))]
static JIT_CACHE: LazyLock<CacheResult<TrtxCache>> = LazyLock::new(|| TrtxCache::new("trtx-jit"));

#[cfg(not(feature = "trtx-enterprise"))]
static TRTX_RUNTIME_CACHE: LazyLock<Mutex<HashMap<String, Arc<trtx::RuntimeCache>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static TRTX_SUFFIX_ENGINES: LazyLock<String> = LazyLock::new(|| {
    format!(
        "trtx_{}.{}.{}_{}",
        unsafe { trtx::trtx_sys::get_tensorrt_major_version() },
        unsafe { trtx::trtx_sys::get_tensorrt_minor_version() },
        unsafe { trtx::trtx_sys::get_tensorrt_patch_version() },
        SOURCE_HASH
    )
});
static TRTX_SUFFIX_JIT_CACHE: LazyLock<String> = LazyLock::new(|| {
    format!(
        "trtx_{}.{}.{}",
        unsafe { trtx::trtx_sys::get_tensorrt_major_version() },
        unsafe { trtx::trtx_sys::get_tensorrt_minor_version() },
        unsafe { trtx::trtx_sys::get_tensorrt_patch_version() },
    )
});

#[cfg(not(feature = "trtx-enterprise"))]
fn jit_cache_disk_key(device_cache_id: &str) -> String {
    format!("{device_cache_id}_{}.cache", *TRTX_SUFFIX_JIT_CACHE)
}

impl<'context, 'builder> MLBackendBuilder<'context, 'builder> for TrtxBuilder<'context> {
    /*async */
    fn build(
        &mut self,
        graph: GraphInfo,
    ) -> crate::error::Result<crate::mlcontext::MLGraph<'context>> {
        let mut engine_bytes: Option<HostMemoryOrVec> = None;
        let mut hash_key: Option<String> = None;

        let non_refittable_constants =
            crate::converters::TrtxConverter::gather_baked_constant_operand_ids(&graph)?;
        // Dead constants (no consumer) are eliminated by the TensorRT builder and
        // have no refit prototype; they are neither marked refittable nor refitted.
        // They do not take part in the caching decision: their values cannot
        // influence the engine's outputs.
        let unused_constants =
            crate::converters::TrtxConverter::unused_constant_operand_ids(&graph);

        // no caching for non_refittable_constants for now, non_refittable_constants will end up in
        // the engine and potentially grow our cache to much.
        // We allow putting small non-refittable constants into the engine
        if self.caching_enabled
            && non_refittable_constants.iter().all(|&c| {
                graph.operands[c as usize]
                    .descriptor
                    .element_count()
                    .expect("gather_baked_constant_operand_ids fails on dynamic constants!")
                    < 128 // 128 elements were chosen arbitrarily as the threshold for "small" constants
            })
        {
            let key = graph.hash_identifier(
                &TRTX_SUFFIX_ENGINES,
                WeightsToHash::Some(&non_refittable_constants),
            );

            if let Ok(cache) = ENGINE_CACHE.as_ref()
                && let Ok(engine) = cache.get(&key)
            {
                debug!("Using cached engine of size {}", engine.len());
                engine_bytes = Some(engine.into());
            } else {
                debug!("Could not get cached engine. Rebuilding from network defintion...");
            }
            hash_key = Some(key);
        }

        if engine_bytes.is_none() {
            if self.fail_on_cache_miss && self.caching_enabled {
                return Err(TrtxError::TrtxEngineCacheMiss {
                    cache_key: hash_key,
                }
                .into());
            }
            let mut network = self
                .network
                .lock()
                .unwrap()
                .take()
                .expect("Frontend API should prevent TrtxBuilder::build to be called twice");
            crate::converters::TrtxConverter::build_network(&graph, &mut network)?;
            for constant_id in graph.constant_operand_ids_to_handles.keys() {
                if !non_refittable_constants.contains(constant_id)
                    && !unused_constants.contains(constant_id)
                {
                    network.mark_weights_refittable(&format!("{constant_id}"))?;
                }
            }

            let host_mem = self
                .builder
                .lock()
                .unwrap()
                .build_serialized_network(&mut network, &mut self.config.lock().unwrap())
                .map_err(|e| crate::error::Error::GraphBuildError { source: e.into() })?;
            if let Ok(cache) = ENGINE_CACHE.as_ref()
                && let Some(key) = hash_key
                && let Err(error) = cache.set(&key, &host_mem)
            {
                warn!("Failed to write engine to cache: {error}");
            }
            engine_bytes = Some(host_mem.into());
        }

        let engine_bytes =
            engine_bytes.expect("already got cached engine or tried building engine");

        self.cuda_context.bind_to_thread()?;
        let mut engine = self
            .runtime
            .lock()
            .unwrap()
            .deserialize_cuda_engine(&engine_bytes)
            .map_err(|e| crate::error::Error::GraphBuildError { source: e.into() })?;

        if let Ok(dump_dir) = std::env::var(TRTX_JSON_DUMP_PATH_ENV_VAR) {
            let mut key = graph.hash_identifier(
                &format!(
                    "{}_{:x}",
                    TRTX_SUFFIX_ENGINES.as_str(),
                    self.config.lock().unwrap().flags()
                ),
                WeightsToHash::Some(&non_refittable_constants),
            );
            key.push_str(".json");
            let inspector = engine.create_engine_inspector()?;
            let engine_layer_info_json =
                inspector.engine_information(trtx::LayerInformationFormat::kJSON)?;
            let path = std::path::PathBuf::from(dump_dir).join(key);
            if let Err(err) = std::fs::write(&path, engine_layer_info_json) {
                warn!("Failed to create file {path:?} for engine dump: {err}");
            } else {
                info!("Wrote trtx engine dump: {path:?}");
            }
        }

        // TODO: wrap_err, when this fails usually the engine was built without kREFIT flag
        let mut refitter = Refitter::new(&engine, &LOGGER)?;

        for (id, constant) in graph.constant_operand_ids_to_handles.iter() {
            if non_refittable_constants.contains(id) || unused_constants.contains(id) {
                continue;
            }
            let operand = graph.operands.get(*id as usize);
            if let Some(operand) = operand.as_ref() {
                let trt_type = TrtxConverter::webnn_to_trt_dtype(operand.descriptor.data_type)?;
                let element_count = operand.descriptor.element_count().ok_or_else(|| {
                    std::convert::Into::<crate::error::Error>::into(
                        GraphBuilderError::InconsistentGraphInfo {
                            message: format!(
                                "Constant with dynamic size: id={id} operand={operand:#?}"
                            ),
                        },
                    )
                })?;
                let expected_bytes = element_count * trt_type.size_bits() / 8;
                if constant.data.len() != expected_bytes {
                    return Err(GraphBuilderError::InconsistentGraphInfo {
                        message: format!(
                            "Weight size mismatch: expected {expected_bytes} bytes, got {} bytes",
                            constant.data.len()
                        ),
                    }
                    .into());
                }
                let weight_name = format!("{id}");
                trace!("Trying to refit weight {weight_name}");
                unsafe {
                    refitter.set_named_weights_with_location(
                        &weight_name, // TODO: add API to name weights to trtx
                        trtx::trtx_sys::Weights {
                            type_: trt_type.into(),
                            values: constant.data.as_ptr() as *const std::ffi::c_void,
                            count: element_count as i64,
                        },
                        // TODO: register and upload during build, refit with device location
                        trtx::trtx_sys::nvinfer1::TensorLocation::kHOST,
                    )
                }
                .map_err(|source| {
                    let consumers: Vec<String> = graph
                        .operations
                        .iter()
                        .filter(|op| op.all_input_operands().contains(id))
                        .map(|op| op.op_type().to_string())
                        .collect();
                    TrtxError::ConstantRefitFailed {
                        operand_id: *id,
                        operand: (*operand).clone(),
                        consumers,
                        source,
                    }
                })?;
            } else {
                return Err(GraphBuilderError::InconsistentGraphInfo {
                    message: format!(
                        "Inconsistent GraphInfo: Constant operation with {id} is missing operations"
                    ),
                }
                .into());
            }
        }
        refitter.refit_cuda_engine()?;

        let runtime_config = engine
            .create_runtime_config()
            .map_err(|e| crate::error::Error::GraphBuildError { source: e.into() })?;
        #[cfg(not(feature = "trtx-enterprise"))]
        let mut runtime_config = runtime_config;
        #[cfg(not(feature = "trtx-enterprise"))]
        if self.runtime_cache_enabled {
            let runtime_cache = {
                let mut caches = TRTX_RUNTIME_CACHE.lock().unwrap();
                if let Some(cache) = caches.get(&self.device_cache_id) {
                    Arc::clone(cache)
                } else {
                    let cache = runtime_config
                        .create_runtime_cache()
                        .map_err(|e| crate::error::Error::GraphBuildError { source: e.into() })?;
                    if let Ok(disk_cache) = JIT_CACHE.as_ref()
                        && let Ok(serialized) =
                            disk_cache.get(&jit_cache_disk_key(&self.device_cache_id))
                    {
                        match cache.deserialize(&serialized) {
                            Ok(()) => debug!(
                                "Loaded TensorRT JIT cache for CUDA device {} ({} bytes)",
                                self.device_cache_id,
                                serialized.len()
                            ),
                            Err(error) => warn!(
                                "Failed to deserialize TensorRT JIT cache for CUDA device {}: {error}",
                                self.device_cache_id
                            ),
                        }
                    }
                    let cache = Arc::new(cache);
                    caches.insert(self.device_cache_id.clone(), Arc::clone(&cache));
                    cache
                }
            };
            runtime_config
                .set_runtime_cache(runtime_cache)
                .map_err(|e| crate::error::Error::GraphBuildError { source: e.into() })?;
        }
        let exec = engine
            .create_execution_context_with_config(Arc::new(runtime_config))
            .map_err(|e| crate::error::Error::GraphBuildError { source: e.into() })?;

        MLGraph::new(
            MLBackendGraph::TrtxEngine(TrtxGraph {
                _engine: engine,
                exec,
                cuda_stream: self
                    .cuda_context
                    .new_stream()
                    .map_err(|e| crate::error::Error::GraphBuildError { source: e.into() })?,
                cuda_graphs: HashMap::new(),
                input_consumed: self
                    .cuda_context
                    .new_event(None)
                    .map_err(|e| crate::error::Error::GraphBuildError { source: e.into() })?,
                notification_stream: self
                    .cuda_context
                    .new_stream()
                    .map_err(|e| crate::error::Error::GraphBuildError { source: e.into() })?,
                inference_count: 0,
            }),
            &graph,
        )
    }
}

#[allow(unused_variables)]
impl<'context> MLBackendContext<'context> for TrtxContext<'context> {
    fn host_tensors(&self) -> &crate::host_buffer::HostTensorStore {
        &self.host_tensors
    }
    fn host_tensors_mut(&mut self) -> &mut crate::host_buffer::HostTensorStore {
        &mut self.host_tensors
    }
    fn create_host_buffer(&mut self, byte_length: usize) -> crate::error::Result<usize> {
        let host = HostTensor::new(&self.cuda_ctx, byte_length).map_err(|source| {
            Error::HostBufferError {
                source: source.into(),
            }
        })?;
        Ok(self.host_tensors.insert(HostTensorStorage::Cuda(host)))
    }
    fn read_host_buffer(
        &mut self,
        tensor: &MLTensor,
        buffer: &HostBuffer,
    ) -> crate::error::Result<()> {
        self.transfer_host_tensor(tensor, buffer, true)
    }
    fn write_host_buffer(
        &mut self,
        tensor: &MLTensor,
        buffer: &HostBuffer,
    ) -> crate::error::Result<()> {
        self.transfer_host_tensor(tensor, buffer, false)
    }
    fn accelerated(&self) -> bool {
        true
    }

    fn create_builder<'builder>(
        &'_ mut self,
    ) -> crate::error::Result<
        Box<dyn crate::mlcontext::MLBackendBuilder<'context, 'builder> + 'builder>,
    >
    where
        'context: 'builder,
    {
        let network = Some(
            self.builder
                .lock()
                .unwrap()
                .create_network(0)
                .map_err(|e| Error::BuilderCreationError {
                    source: Box::new(e),
                })?,
        )
        .into();
        //self.networks.push(network);
        Ok(Box::new(TrtxBuilder {
            network,
            builder: Arc::clone(&self.builder),
            config: Arc::clone(&self.config),
            runtime: Arc::clone(&self.runtime),
            device_cache_id: self.device_cache_id.clone(),
            cuda_context: Arc::clone(&self.cuda_ctx),
            operands: HashMap::new(),
            caching_enabled: self.options.engine_caching,
            #[cfg(not(feature = "trtx-enterprise"))]
            runtime_cache_enabled: self.options.runtime_cache,
            fail_on_cache_miss: self.options.fail_on_cache_miss,
        }))
    }

    fn create_tensor(
        &mut self,
        descriptor: &crate::mlcontext::MLTensorDescriptor,
    ) -> crate::error::Result<crate::mlcontext::MLTensor> {
        let size = descriptor.rustnn_required_bytes();

        let tensor = TrtxTensor::new(&self.cuda_ctx, size).map_err(|e| {
            crate::error::Error::TensorCreationError {
                source: e.into(),
                descriptor: descriptor.clone(),
            }
        })?;
        self.tensors.push(tensor);
        Ok(MLTensor {
            id: self.tensors.len() - 1,
            constant: false,
            descriptor: descriptor.clone(),
        })
    }

    fn create_constant_tensor(
        &mut self,
        descriptor: &crate::mlcontext::MLTensorDescriptor,
        input_data: &[u8],
    ) -> crate::error::Result<crate::mlcontext::MLTensor> {
        let mut tensor = self.create_tensor(descriptor)?;
        tensor.constant = true;
        self.write_tensor(&tensor, input_data).map_err(|e| {
            crate::error::Error::TensorCreationError {
                source: e.into(),
                descriptor: descriptor.clone(),
            }
        })?; // need to free tensor in case of error
        Ok(tensor)
    }

    fn read_tensor(
        &mut self,
        tensor: &crate::mlcontext::MLTensor,
        array: &mut [u8],
    ) -> crate::error::Result<()> {
        let cuda_tensor = &self.tensors[tensor.id];
        let stream = &cuda_tensor.stream;
        debug!(
            "Downloading tensor {cuda_tensor:?} to array (ptr={:?}, size={:?})",
            array.as_ptr(),
            array.len(),
        );
        stream.context().bind_to_thread()?;
        stream
            .memcpy_dtoh(&cuda_tensor.memory, array)
            .to_read_tensor_result(|| tensor.clone())?;
        stream
            .synchronize()
            .to_read_tensor_result(|| tensor.clone())?;
        Ok(())
    }

    fn write_tensor(
        &mut self,
        tensor: &crate::mlcontext::MLTensor,
        array: &[u8],
    ) -> crate::error::Result<()> {
        let cuda_tensor = &mut self.tensors[tensor.id];
        let stream = &cuda_tensor.stream;
        stream.context().bind_to_thread()?;
        debug!(
            "Uploading tensor {cuda_tensor:?} to array (ptr={:?}, size={:?})",
            array.as_ptr(),
            array.len(),
        );
        stream
            .memcpy_htod(array, &mut cuda_tensor.memory)
            .to_write_tensor_result(|| tensor.clone())?;
        stream
            .synchronize()
            .to_write_tensor_result(|| tensor.clone())?;
        Ok(())
    }

    fn dispatch(
        &mut self,
        graph: &mut crate::mlcontext::MLGraph,
        inputs: &MLNamedTensors,
        outputs: &MLNamedTensors,
    ) -> crate::error::Result<()> {
        self.cuda_ctx.bind_to_thread()?;

        let graph = graph
            .backend
            .as_trtx_engine_mut()
            .expect("Passed a graph that is not a Trtx engine to a TensorRT context");
        // TODO: just create a u64 device value for cudastreamwaitvalue64?
        let inference_stream = &graph.cuda_stream;

        // TODO: set shape for dynamic networks and validate shape of input/output
        // tensors with what the network expect (done automatically by setting io_shapes?)
        let cuda_graphs_enabled = self.options.cuda_graphs;
        let mut io_pointers = if cuda_graphs_enabled {
            Vec::with_capacity(inputs.len() + outputs.len())
        } else {
            Vec::new()
        };
        for (input, tensor) in inputs.iter() {
            let cuda_tensor = &mut self.tensors[tensor.id];

            let (ptr, _) = cuda_tensor.memory.device_ptr_mut(&cuda_tensor.stream);
            if cuda_graphs_enabled {
                io_pointers.push((false, (*input).to_owned(), ptr as usize));
            }
            unsafe {
                graph
                    .exec
                    .set_input_tensor_address(input, ptr as *mut c_void)
                    .to_dispatch_result()?
            };
            let event = cuda_tensor.stream.record_event(None).to_dispatch_result()?;
            inference_stream.wait(&event).to_dispatch_result()?;
            self.events.push(event);
        }
        for (output, tensor) in outputs.iter() {
            let cuda_tensor = &mut self.tensors[tensor.id];

            let (ptr, _) = cuda_tensor.memory.device_ptr_mut(&cuda_tensor.stream);
            if cuda_graphs_enabled {
                io_pointers.push((true, (*output).to_owned(), ptr as usize));
            }
            unsafe {
                graph
                    .exec
                    .set_output_tensor_address(output, ptr as *mut c_void)
                    .to_dispatch_result()?
            };
            let event = cuda_tensor.stream.record_event(None).to_dispatch_result()?;
            inference_stream.wait(&event).to_dispatch_result()?;
            self.events.push(event);
        }

        // SAFETY: The graph owns this event for the execution context's lifetime.
        // Dispatches on this context are serialized on inference_stream.
        if !unsafe {
            graph
                .exec
                .set_input_consumed_event(graph.input_consumed.cu_event().cast())
        } {
            return Err(Error::GraphDispatchError {
                source: "TensorRT rejected the input-consumed event".into(),
            });
        }

        if cuda_graphs_enabled {
            io_pointers.sort_unstable();
            if let Some(cuda_graph) = graph.cuda_graphs.get(&io_pointers) {
                cuda_graph.launch(inference_stream).to_dispatch_result()?;
            } else if graph.inference_count == 0 {
                // TensorRT-RTX performs setup and JIT work on the first enqueue. Run that
                // inference normally; the next dispatch can safely capture its enqueue.
                enqueue_inference_v3(&mut graph.exec, inference_stream)?;
            } else {
                inference_stream.synchronize().to_dispatch_result()?;
                let inputs_reusable = self.cuda_ctx.new_event(None).to_dispatch_result()?;
                inference_stream
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                    .to_dispatch_result()?;
                let capture_result = (|| {
                    enqueue_inference_v3(&mut graph.exec, inference_stream)?;
                    capture_input_notification(
                        inference_stream,
                        &graph.notification_stream,
                        &graph.input_consumed,
                        &inputs_reusable,
                    )
                    .to_dispatch_result()
                })();
                if let Err(error) = capture_result {
                    if let Ok(captured_graph) =
                        unsafe { result::stream::end_capture(inference_stream.cu_stream()) }
                        && !captured_graph.is_null()
                    {
                        let _ = unsafe { result::graph::destroy(captured_graph) };
                    }
                    return Err(error);
                }
                let cuda_graph =
                    CapturedCudaGraph::finish_capture(inference_stream, inputs_reusable)
                        .to_dispatch_result()?;
                cuda_graph.launch(inference_stream).to_dispatch_result()?;
                graph.cuda_graphs.insert(io_pointers.clone(), cuda_graph);
            }
        } else {
            enqueue_inference_v3(&mut graph.exec, inference_stream)?;
        }
        graph.inference_count = graph.inference_count.saturating_add(1);
        let inference_done = inference_stream.record_event(None).to_dispatch_result()?;
        let inputs_consumed = graph
            .cuda_graphs
            .get(&io_pointers)
            .map_or(&graph.input_consumed, |capture| &capture.inputs_reusable);
        // Uploads can reuse inputs as soon as TensorRT stops reading them.
        for tensor in inputs.values() {
            self.tensors[tensor.id]
                .stream
                .wait(inputs_consumed)
                .to_dispatch_result()?;
        }
        // Outputs (including any tensor also bound as input) need full completion.
        for tensor in outputs.values() {
            let cuda_tensor = &mut self.tensors[tensor.id];
            cuda_tensor
                .stream
                .wait(&inference_done)
                .to_dispatch_result()?;
        }
        self.events.push(inference_done);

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
        let cuda_tensor = &mut self.tensors[tensor.id];
        debug!(
            "Resizing tensor {cuda_tensor:?} old desc: {:?}, new shape {new_shape:?}, new bytes {new_bytes}",
            tensor.descriptor.shape()
        );

        if new_bytes > cuda_tensor.memory.num_bytes() {
            debug!("Need to reallocate for new size {new_bytes} bytes");
            cuda_tensor.memory = unsafe { cuda_tensor.stream.alloc(new_bytes)? }
        }
        tensor.descriptor = new_desc;
        Ok(())
    }

    fn rustnn_set_tensor_capacity(
        &mut self,
        tensor: &mut MLTensor,
        max_shape: &[u64],
    ) -> crate::error::Result<()> {
        let new_bytes = (max_shape.iter().product::<u64>() as usize
            * tensor.data_type().rustnn_element_size_bits())
            / 8;
        let required_bytes = tensor.descriptor().rustnn_required_bytes();
        if new_bytes < required_bytes {
            return Err(Error::TensorCapacityError {
                requested_shape: max_shape.to_vec(),
                current_shape: tensor.shape().to_vec(),
                requested_bytes: new_bytes as u64,
                required_bytes: required_bytes as u64,
            });
        }

        let cuda_tensor = &mut self.tensors[tensor.id];
        cuda_tensor.memory = unsafe { cuda_tensor.stream.alloc(new_bytes)? };
        Ok(())
    }
}

impl ListDevices for TrtxContext<'_> {
    fn list_devices() -> Vec<crate::backend_selection::BackendDevice> {
        Self::try_list_devices().unwrap_or_default()
    }

    fn try_list_devices() -> crate::error::Result<Vec<crate::backend_selection::BackendDevice>> {
        let failure = |message: String| crate::error::Error::ContextCreationError {
            source: message.into(),
        };
        trace!("Enumerating Trtx devices");
        // cudarc panics on a missing driver library before it can return a CUDA error.
        // SAFETY: Loads the system CUDA driver from trusted library search paths.
        if !unsafe { sys::is_culib_present() } {
            return Err(failure("CUDA driver library not found".into()));
        }
        result::init().map_err(|e| failure(format!("CUDA initialization failed: {e}")))?;
        let device_count = result::device::get_count()
            .map_err(|e| failure(format!("CUDA device enumeration failed: {e}")))?;

        let mut devices = Vec::new();
        let mut device_errors = Vec::new();
        for cuda_device_idx in 0..device_count {
            let inspect = || -> std::result::Result<_, DriverError> {
                let device = result::device::get(cuda_device_idx)?;
                // SAFETY: `device` is a valid handle returned by CUDA.
                let major = unsafe {
                    result::device::get_attribute(
                        device,
                        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    )?
                };
                Ok(major)
            };
            match inspect() {
                Ok(major) if major >= 8 => {
                    devices.push(crate::backend_selection::BackendDevice::Trtx {
                        cuda_device_idx: cuda_device_idx as u32,
                    });
                }
                Ok(major) => device_errors.push(format!(
                    "CUDA device {cuda_device_idx}: compute capability {major}.x requires >= 8.0"
                )),
                Err(error) => device_errors.push(format!(
                    "CUDA device {cuda_device_idx}: discovery failed: {error}"
                )),
            }
        }
        if devices.is_empty() && !device_errors.is_empty() {
            return Err(failure(device_errors.join("; ")));
        }

        info!("Found Trtx devices {devices:?} from {device_count} CUDA devices");
        Ok(devices)
    }
}

#[cfg(test)]
#[cfg(feature = "trtx-runtime")]
mod tests {
    use crate::mlcontext::{MLBackendContext, MLTensorDescriptor};
    use crate::{backends::trtx::TrtxContext, mlcontext::ListDevices};

    type TestGate = (std::sync::Mutex<bool>, std::sync::Condvar);

    fn isolated_transfer_context(ordinal: u32) -> TrtxContext<'static> {
        use cudarc::driver::{CudaContext, result, sys};
        let device = result::device::get(ordinal as i32).unwrap();
        let mut raw = std::ptr::null_mut();
        // SAFETY: Create an independent context so a deliberately blocked test
        // stream cannot stall memory registration in other tests' primary context.
        unsafe { sys::cuCtxCreate_v4(&mut raw, std::ptr::null_mut(), 0, device) }
            .result()
            .unwrap();
        // SAFETY: `raw` is a newly created context for `device`; ownership is
        // transferred exactly once to cudarc, which destroys it on final drop.
        let cuda = unsafe { CudaContext::from_raw_context(ordinal as usize, device, raw) }.unwrap();
        let mut context = TrtxContext::from_cuda_context(cuda, None).unwrap();
        // These copy-only tests do not use or save the primary context's JIT cache.
        context.device_cache_id.push_str("_isolated_transfer_test");
        context
    }

    fn block_stream(stream: &cudarc::driver::CudaStream) -> std::sync::Arc<TestGate> {
        use cudarc::driver::sys;
        use std::sync::{Arc, Condvar, Mutex};
        unsafe extern "C" fn wait_for_release(data: *mut std::ffi::c_void) {
            // SAFETY: Exactly one CUDA callback owns this Box. It performs no
            // CUDA calls and only waits for the test thread to release its gate.
            let gate = unsafe { Box::from_raw(data.cast::<Arc<TestGate>>()) };
            let released = gate.0.lock().unwrap_or_else(|e| e.into_inner());
            drop(
                gate.1
                    .wait_while(released, |released| !*released)
                    .unwrap_or_else(|e| e.into_inner()),
            );
        }
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let callback = Box::into_raw(Box::new(gate.clone()));
        // SAFETY: The callback owns its Box until invocation and each test
        // releases the gate even when a transfer unexpectedly blocks.
        let status = unsafe {
            sys::cuLaunchHostFunc(stream.cu_stream(), Some(wait_for_release), callback.cast())
        };
        if status != sys::CUresult::CUDA_SUCCESS {
            // SAFETY: CUDA did not take ownership on submission failure.
            drop(unsafe { Box::from_raw(callback) });
            panic!("Could not enqueue test gate: {status:?}");
        }
        gate
    }

    #[test]
    fn captured_input_notification_precedes_inference_completion() {
        use super::{CapturedCudaGraph, capture_input_notification};
        use cudarc::driver::sys;
        use std::{sync::mpsc, time::Duration};

        let Some(device) = TrtxContext::list_devices().first().copied() else {
            return;
        };
        let context = isolated_transfer_context(*device.as_trtx_device().unwrap());
        let cuda = &context.cuda_ctx;
        let inference = cuda.new_stream().unwrap();
        let notification = cuda.new_stream().unwrap();
        let input = cuda.new_stream().unwrap();
        let consumed = cuda.new_event(None).unwrap();
        let reusable = cuda.new_event(None).unwrap();
        inference
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .unwrap();
        // Stand in for TensorRT recording the event before its final kernels.
        consumed.record(&inference).unwrap();
        let gate = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        unsafe extern "C" fn wait_for_replay_release(data: *mut std::ffi::c_void) {
            // SAFETY: The test retains the gate until the graph and its launches
            // are destroyed. Replay borrows it instead of consuming a Box.
            let gate = unsafe { &*data.cast::<TestGate>() };
            drop(gate.1.wait_while(gate.0.lock().unwrap(), |v| !*v).unwrap());
        }
        // SAFETY: The captured callback borrows gate, which outlives the graph.
        unsafe {
            sys::cuLaunchHostFunc(
                inference.cu_stream(),
                Some(wait_for_replay_release),
                std::sync::Arc::as_ptr(&gate).cast_mut().cast(),
            )
        }
        .result()
        .unwrap();
        capture_input_notification(&inference, &notification, &consumed, &reusable).unwrap();
        let capture = CapturedCudaGraph::finish_capture(&inference, reusable).unwrap();

        // Exercise replay as well as the first launch, reusing the captured event.
        for _ in 0..2 {
            *gate.0.lock().unwrap() = false;
            capture.launch(&inference).unwrap();
            let done = inference.record_event(None).unwrap();
            input.wait(&capture.inputs_reusable).unwrap();
            let (sender, receiver) = mpsc::channel();
            let input = input.clone();
            let worker = std::thread::spawn(move || {
                sender.send(input.synchronize()).unwrap();
            });
            let returned = receiver.recv_timeout(Duration::from_secs(10));
            let inference_finished = done.try_is_complete().unwrap();
            // Always release the GPU callback, even if early notification failed.
            *gate.0.lock().unwrap() = true;
            gate.1.notify_all();
            worker.join().unwrap();
            inference.synchronize().unwrap();
            returned
                .expect("input reuse waited for inference completion")
                .unwrap();
            assert!(!inference_finished);
        }
    }

    #[test]
    fn host_tensor_timeline_queues_conflicting_copies_without_host_wait() {
        use crate::host_buffer::HostBuffer;
        use std::{
            sync::{Arc, mpsc},
            time::Duration,
        };
        let Some(device) = TrtxContext::list_devices().first().copied() else {
            return;
        };
        let mut context = isolated_transfer_context(*device.as_trtx_device().unwrap());
        let descriptor =
            MLTensorDescriptor::new(crate::operator_enums::MLOperandDataType::Uint8, vec![16])
                .to_readable()
                .to_writable();
        let mut tensors = Vec::new();
        for value in [3, 0, 9, 0] {
            let tensor = context.create_tensor(&descriptor).unwrap();
            context.write_tensor(&tensor, &[value; 16]).unwrap();
            tensors.push(tensor);
        }
        let id = context.create_host_buffer(16).unwrap();
        let buffer = HostBuffer::new(id, Arc::new(()), 16);
        context
            .host_tensors
            .get_mut(id)
            .unwrap()
            .write()
            .unwrap()
            .fill(7);
        let stream = context.host_tensors.cuda_mut(id).unwrap().stream.clone();
        let gate = block_stream(&stream);
        let (sender, receiver) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let result = (|| {
                context.read_host_buffer(&tensors[0], &buffer)?;
                context.write_host_buffer(&tensors[1], &buffer)?;
                context.write_host_buffer(&tensors[3], &buffer)?;
                context.read_host_buffer(&tensors[2], &buffer)?;
                context.read_host_buffer(&tensors[1], &buffer)
            })();
            // Handles do not own storage, so dropping the last handle cannot
            // release pinned memory or wait for the still-blocked timeline.
            drop(buffer);
            sender.send((context, tensors, id, result)).unwrap();
        });
        let returned = receiver.recv_timeout(Duration::from_secs(10));
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        worker.join().unwrap();
        let (mut context, tensors, id, result) =
            returned.expect("host tensor timeline waited on CPU");
        result.unwrap();
        assert_eq!(
            context.host_tensors.get_mut(id).unwrap().write().unwrap(),
            &[3; 16]
        );
        for index in [1, 3] {
            let mut output = [0; 16];
            context.read_tensor(&tensors[index], &mut output).unwrap();
            assert_eq!(output, [3; 16]);
        }
    }

    #[test]
    fn test_context_creation() {
        crate::instrumentation::test_support::init_subscriber();
        use crate::{backends::trtx::TrtxContext, mlcontext::ListDevices};
        let devices = TrtxContext::list_devices();
        let context = if let [first, ..] = devices.as_slice() {
            TrtxContext::new(*first.as_trtx_device().unwrap(), None).unwrap()
        } else {
            return;
        };

        assert!(context.accelerated());
    }

    #[test]
    fn test_builder() {
        crate::instrumentation::test_support::init_subscriber();
        let devices = TrtxContext::list_devices();
        let mut context = if let [first, ..] = devices.as_slice() {
            TrtxContext::new(*first.as_trtx_device().unwrap(), None).unwrap()
        } else {
            return;
        };

        let _builder = context.create_builder().unwrap();
    }

    #[test]
    fn test_create_tensors() {
        crate::instrumentation::test_support::init_subscriber();
        let devices = TrtxContext::list_devices();
        let mut context = if let [first, ..] = devices.as_slice() {
            TrtxContext::new(*first.as_trtx_device().unwrap(), None).unwrap()
        } else {
            return;
        };

        let mut desc = MLTensorDescriptor::new(
            crate::operator_enums::MLOperandDataType::Float32,
            [2, 2].to_vec(),
        );
        desc.set_readable(true);
        desc.set_writable(true);
        let tensor = context.create_tensor(&desc).unwrap();

        let upload = vec![1.0f32, 2., 3., 4.];
        let mut download = vec![0.0f32; 4];
        context
            .write_tensor(&tensor, bytemuck::cast_slice(&upload))
            .unwrap();
        context
            .read_tensor(&tensor, bytemuck::cast_slice_mut(&mut download))
            .unwrap();
        assert_eq!(&upload, &download);
    }

    #[test]
    #[should_panic = "assertion failed: dst.len() >= src.len()"]
    fn test_write_too_large_tensor() {
        crate::instrumentation::test_support::init_subscriber();
        let devices = TrtxContext::list_devices();
        let mut context = if let [first, ..] = devices.as_slice() {
            TrtxContext::new(*first.as_trtx_device().unwrap(), None).unwrap()
        } else {
            return;
        };
        let too_big = vec![0.0f32; 8];
        let mut desc = MLTensorDescriptor::new(
            crate::operator_enums::MLOperandDataType::Float32,
            [2, 2].to_vec(),
        );
        desc.set_readable(true);
        desc.set_writable(true);
        let tensor = context.create_tensor(&desc).unwrap();
        context
            .write_tensor(&tensor, bytemuck::cast_slice(&too_big))
            .unwrap_err();
    }
}
