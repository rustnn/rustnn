// SPDX-FileCopyrightText: 2026 Nvidia
//
// SPDX-License-Identifier: Apache-2

//! Options and backend diagnostics for [`crate::mlcontext::MLContext`].
//!
//! [`MLContextOptions`] carries the two WebNN hints (`powerPreference`, `accelerated`) plus
//! rustnn extensions: a backend or device hint that overrides automatic selection, and
//! [`RustNNOptions`] with per-backend tuning such as [`TrtxOptions`].
//! [`MLContextOptions::with_rustnn_bypass_allowed_data_types_checks`] permits
//! backend type extensions while recording, with a warning for every bypassed operation.
//! [`MLContextOptions::with_rustnn_allow_int4_uint4`] permits packed integer
//! extensions while retaining all other type validation.
//! [`BackendStatistics`] holds optional, backend-specific diagnostic snapshots.

use crate::mlcontext::{Backend, BackendDevice};

/// WebNN power preference hint. <https://www.w3.org/TR/webnn/#enumdef-mlpowerpreference>
#[derive(Debug, Default, PartialEq, Eq, Copy, Clone)]
pub enum MLPowerPreference {
    /// No preference; GPU-class devices are tried first when `accelerated` is set.
    #[default]
    Default,
    /// Prefer the fastest device (GPU before NPU).
    HighPerformance,
    /// Prefer the most efficient device (NPU before GPU).
    LowPower,
}

/// <https://www.w3.org/TR/webnn/#dictdef-mlcontextoptions>
/// <https://www.w3.org/TR/webnn/#api-ml>
///
/// From specs: Note: MLContextOptions is under active development, and the design is expected to change,
#[derive(Debug, Eq, PartialEq, Clone)]
pub struct MLContextOptions {
    // WebNN options
    pub(crate) power_preference: MLPowerPreference,
    pub(crate) accelerated: bool,

    // RustNN specific options
    pub(crate) device_hint: Option<BackendDevice>,
    pub(crate) backend_hint: Option<Backend>,
    pub(crate) rustnn_options: RustNNOptions,
    pub(crate) bypass_allowed_data_types_checks: bool,
    pub(crate) allow_int4_uint4: bool,
}

impl MLContextOptions {
    /// Options with the WebNN hints only; backend selection is automatic.
    pub fn new(power_preference: MLPowerPreference, accelerated: bool) -> Self {
        Self {
            power_preference,
            accelerated,
            device_hint: None,
            backend_hint: None,
            rustnn_options: RustNNOptions::default(),
            bypass_allowed_data_types_checks: false,
            allow_int4_uint4: false,
        }
    }

    /// The `powerPreference` hint.
    pub fn power_preference(&self) -> MLPowerPreference {
        self.power_preference
    }

    /// Set the `powerPreference` hint.
    pub fn set_power_preference(&mut self, power_preference: MLPowerPreference) {
        self.power_preference = power_preference;
    }

    /// The `accelerated` hint: request a GPU or NPU instead of the CPU.
    pub fn accelerated(&self) -> bool {
        self.accelerated
    }

    /// Set the `accelerated` hint.
    pub fn set_accelerated(&mut self, accelerated: bool) {
        self.accelerated = accelerated;
    }

    /// Restrict selection to one backend; creation fails with
    /// [`crate::error::Error::NoBackendAvailableForBackendHint`] if it cannot serve the hints.
    pub fn with_rustnn_backend_hint(mut self, backend: Backend) -> Self {
        self.backend_hint = Some(backend);
        self
    }

    /// Use exactly this device, skipping selection (no availability check, no fallback).
    pub fn with_rustnn_device_hint(mut self, device: BackendDevice) -> Self {
        self.device_hint = Some(device);
        self
    }

    /// Attach backend-specific tuning options.
    pub fn with_rustnn_options(mut self, options: RustNNOptions) -> Self {
        self.rustnn_options = options;
        self
    }

    /// Bypass specification operand data type checks while recording operations.
    ///
    /// Defaults to `false`. When enabled, each checked operation emits a warning.
    /// Shape, rank, operand-reference, and backend constraints still apply.
    pub fn with_rustnn_bypass_allowed_data_types_checks(mut self, bypass: bool) -> Self {
        self.bypass_allowed_data_types_checks = bypass;
        self
    }

    /// Allow packed int4/uint4 where the spec permits int8/uint8, respectively.
    ///
    /// Defaults to `false`. This enables packed integer backend extensions without
    /// bypassing other data type checks, `SameAs` equality, or shape validation.
    /// Unrestricted spec operands already accept every rustnn data type.
    ///
    /// This option will be removed in a future version of RustNN when
    /// uint4/int4 are a regular part of the WebNN spec.
    pub fn with_rustnn_allow_int4_uint4(mut self, allow: bool) -> Self {
        self.allow_int4_uint4 = allow;
        self
    }
}

/// Backend-specific tuning options (rustnn extension, subject to change).
///
/// The structs are `#[non_exhaustive]`: start from [`RustNNOptions::default`] and set fields.
#[derive(PartialEq, Eq, Clone, Debug, Default)]
#[non_exhaustive]
pub struct RustNNOptions {
    /// CoreML tensor storage and prediction options.
    pub coreml: CoremlOptions,
    /// LiteRT backend options (none yet).
    pub litert: LiteRtOptions,
    /// ONNX Runtime backend options (none yet).
    pub ort: OrtOptions,
    /// TensorRT-RTX backend options.
    pub trtx: TrtxOptions,
    /// MIGraphX backend options.
    pub migraphx: MigraphxOptions,
}

/// Tuning of the MIGraphX backend; see `docs/integration/migraphx.md`.
#[derive(PartialEq, Eq, Clone, Debug, Default)]
#[non_exhaustive]
pub struct MigraphxOptions {
    /// Keep compiled programs in the on-disk cache (`<cache dir>/rustnn/migraphx`) and load
    /// them from there on the next build of the same graph. Defaults to false: a compiled
    /// program contains the graph's constants, so an entry is about as large as the model.
    pub program_caching: bool,
}

/// Tuning of the TensorRT-RTX backend; see `docs/integration/tensorrt.md`.
#[derive(PartialEq, Eq, Clone, Debug)]
#[non_exhaustive]
pub struct TrtxOptions {
    /// Caches built engines from GraphInfos to skip compilation for already built engines
    pub engine_caching: bool,
    /// Uses a global runtime cache to speed up engine loading
    pub runtime_cache: bool,
    /// Create a MLContext that does not build TRT engines and only uses already pre-built
    /// AOT engines from cache or user provided. Useful for debugging cache or for AOT only
    /// workflows
    pub fail_on_cache_miss: bool,
    /// Lower CPU overhead using CUDA graphs
    pub cuda_graphs: bool,
}

#[allow(clippy::derivable_impls)]
impl Default for TrtxOptions {
    fn default() -> Self {
        Self {
            engine_caching: true,
            runtime_cache: true,
            cuda_graphs: true,
            fail_on_cache_miss: false,
        }
    }
}

/// LiteRT backend options; no fields yet.
#[derive(PartialEq, Eq, Clone, Debug)]
#[non_exhaustive]
pub struct LiteRtOptions {}

#[allow(clippy::derivable_impls)]
impl Default for LiteRtOptions {
    fn default() -> Self {
        Self {}
    }
}

/// How far ONNX Runtime may rewrite a graph before running it (rustnn extension).
///
/// The levels are ONNX Runtime's own; each includes the ones before it.
#[derive(PartialEq, Eq, Clone, Copy, Debug, Default)]
pub enum OrtGraphOptimization {
    /// Run the converted graph node for node. This is what the WPT baselines are recorded
    /// with, and the default.
    #[default]
    Disabled,
    /// Constant folding and removal of redundant nodes. Subgraphs that depend only on
    /// constants, such as a weight dequantization chain, are computed once when the graph is
    /// built instead of on every dispatch.
    Basic,
    /// Also node fusions that are specific to an execution provider.
    Extended,
    /// Also layout changes such as NCHWc for the CPU execution provider.
    All,
}

/// ONNX Runtime backend options.
#[derive(PartialEq, Eq, Clone, Debug, Default)]
#[non_exhaustive]
pub struct OrtOptions {
    /// Graph rewrites applied when a graph is built. Defaults to
    /// [`OrtGraphOptimization::Disabled`]. Rewrites may change results within ONNX Runtime's
    /// own tolerances, for example by fusing operations.
    pub graph_optimization: OrtGraphOptimization,
}

/// How the CoreML converter lowers float16 arithmetic (rustnn extension).
///
/// WebNN does not yet fix the intermediate precision of a float16 operation: without an
/// explicit request, an implementation may accumulate in float16 or wider
/// (<https://github.com/webmachinelearning/webnn/issues/948>), and whether represented
/// subnormals must survive is open
/// (<https://github.com/webmachinelearning/webnn/issues/967>). The CoreML integration guide
/// lists the measured differences per compute unit and device.
#[derive(PartialEq, Eq, Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub enum CoremlFloat16Precision {
    /// Native float16 MIL kernels: one MIL program, no added operations, eligible for the
    /// Neural Engine. Core ML chooses the accumulation precision, so results can differ
    /// between compute units and devices.
    #[default]
    Native,
    /// Float16 storage with float32 evaluation of float16 arithmetic, activations,
    /// normalization and data movement, rounded once at each WebNN float16 result. Explicit
    /// float16 rounding boundaries that Core ML would otherwise fuse away become native
    /// Pipeline children, and the model compiles from a URL (the CoreML integration guide
    /// lists the input-free programs that load in memory instead). This keeps CPU, GPU and
    /// Neural Engine requests within WebNN's bounds on the devices measured, at the cost
    /// of more operations and longer builds. Float32 work is not eligible for the Neural
    /// Engine, so under a Neural Engine request the values come from running it elsewhere.
    Exact,
}

/// How the CoreML backend turns the lowered MLProgram into a loadable model (rustnn extension).
///
/// This selects the compile step only; the converter, the numerical lowering and the
/// compute-unit policy are unchanged. The successful route is reported as
/// `CoremlLoadRoute` in the graph's load diagnostics. See the "Compile routes" section of
/// the CoreML integration guide.
#[derive(PartialEq, Eq, Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub enum CoremlCompileRoute {
    /// [`Native`](Self::Native) where Apple's compiler exists, otherwise
    /// [`RustExport`](Self::RustExport). On watchOS the public `MLModel.compileModel`
    /// API does not exist, so `Auto` selects `RustExport` there; the build then needs the
    /// `coreml-export` feature. With that feature enabled on any other Apple target, `Auto`
    /// also retries through `RustExport` when the native compile step fails, and records the
    /// native failure in the load diagnostics.
    #[default]
    Auto,
    /// Compile with Apple's `MLModel` (in memory through `MLModelAsset`, or from a temporary
    /// `.mlmodel`/`.mlpackage` URL). This is the only route without the `coreml-export`
    /// feature.
    Native,
    /// Write the `.mlmodelc` bundle in this process with the pure-Rust `mlmodelc-export`
    /// crate and load it with `MLModel(contentsOf:)`. Requires the `coreml-export` feature;
    /// without it, `build` fails. The bundle contains source MIL, which Core ML compiles for
    /// the device at load time. This is the route for watchOS and other targets where
    /// `MLModel.compileModel` is unavailable.
    ///
    /// The bundle is always loaded from disk, so the values are those of the native URL
    /// route, not those of the in-memory asset that [`Native`](Self::Native) uses for most
    /// graphs. Float16 graphs can differ between the two under
    /// [`CoremlFloat16Precision::Native`] (WPT's float16 NHWC `l2Pool2d` trial, and on some
    /// hosts its float16 `gru` and `lstm` trials, fail from a URL); use
    /// [`CoremlFloat16Precision::Exact`] for float16 graphs on this route.
    ///
    /// An input-free program whose outputs are all copies of constants is not loaded from
    /// the bundle, because Core ML can crash on it from a URL. It is loaded as an in-memory
    /// asset instead, and on watchOS, which has no such loader, `build` fails.
    RustExport,
}

/// CoreML tensor storage and lowering options; see the CoreML integration guide.
#[derive(PartialEq, Eq, Clone, Debug)]
#[non_exhaustive]
pub struct CoremlOptions {
    /// Keep compatible tensors in persistent native storage between dispatches.
    /// Defaults to false. Enable to evaluate the experimental native storage path;
    /// otherwise the byte-buffer reference implementation remains in use.
    pub reuse_tensor_storage: bool,
    /// Propose persistent destination arrays as CoreML output backings.
    /// Defaults to true. Flexible output features are excluded. CoreML may decline
    /// compatible backings; the backend then copies into its owned storage.
    pub output_backings: bool,
    /// Float16 lowering. Defaults to [`CoremlFloat16Precision::Native`].
    pub float16_precision: CoremlFloat16Precision,
    /// Compile step. Defaults to [`CoremlCompileRoute::Auto`], which keeps the native
    /// compiler wherever it exists.
    pub compile_route: CoremlCompileRoute,

    // Compiled-bundle cache (see "Compiled-bundle cache" in the CoreML integration guide).
    /// Directory of the compiled-bundle cache; `None` (the default) disables it.
    ///
    /// When set, `MLGraphBuilder::build` keeps the compiled `.mlmodelc` of every graph under
    /// `<dir>/<key>/` and loads it from there on the next build of the same graph instead of
    /// compiling again, which is the slow step on small devices. The key covers the graph
    /// (operands, operations and every constant's bytes, through
    /// `GraphInfo::hash_identifier`), the emitted weights blob and program size, the
    /// compute-unit policy, `float16_precision`, the compile route, the crate version, a hash
    /// of the CoreML converter sources and the OS build, so a converter, crate or OS change
    /// never serves a stale bundle. Operand names and ids are part of the graph, so the same
    /// WebNN graph built in another order or with other names is a different key.
    ///
    /// Only the URL route yields a bundle, so with the cache enabled a graph that would load
    /// in memory compiles from a URL instead (`CoremlLoadRoute::CompiledUrl`). Two classes
    /// keep the route they have without the cache, and report the cache as disabled when
    /// that route is the in-memory one: input-free programs, and float16 graphs under
    /// [`CoremlFloat16Precision::Native`], where URL compilation is known to return other
    /// values. Use [`CoremlFloat16Precision::Exact`] to cache float16 graphs. Under
    /// [`CoremlCompileRoute::RustExport`] the exported bundle is what is kept, under a key
    /// of its own, for every graph that route loads from a URL. A cache failure never fails a
    /// build: the graph compiles as without the cache and the outcome is reported in
    /// `CoremlLoadDiagnostics::cache` (a `CacheOutcome`), reachable through
    /// `MLGraph::rustnn_load_diagnostics`.
    /// The directory grows by about the weights size per graph and is never evicted by rustnn;
    /// deleting it is always safe. On iOS and watchOS use a `Library/Caches` location.
    pub compiled_bundle_cache: Option<std::path::PathBuf>,
    /// Graph `(input, output)` name pairs whose value is carried between dispatches inside the
    /// compiled model as a CoreML `MLState` instead of crossing the host boundary. Mirrors the
    /// `kvCachePairs` of the WebNN stateful-model explainer. Both operands must have the same
    /// `float16` or `float32` data type and static shape; CoreML stores the state as `float16`.
    /// The paired names leave the graph's dispatch bindings; states start as zeros and are
    /// cleared with `MLGraph::rustnn_reset_state`. Defaults to empty. See
    /// `rustnn::converters::coreml_state` and `docs/integration/coreml.md`.
    pub carried_state_pairs: Vec<(String, String)>,
    /// Also pair inputs and outputs by naming convention (`X`/`next_X`, `past_X`/`present_X`,
    /// `X_in`/`X_out`) when they have matching data types and static shapes
    /// (`rustnn::converters::coreml_state::candidate_output_names`). Defaults to `false`, which
    /// keeps every existing graph lowered exactly as before; accepted pairs are logged at `info`.
    pub carry_state_automatically: bool,
}

#[allow(clippy::derivable_impls)]
impl Default for CoremlOptions {
    fn default() -> Self {
        Self {
            reuse_tensor_storage: false,
            output_backings: true,
            float16_precision: CoremlFloat16Precision::Native,
            compile_route: CoremlCompileRoute::Auto,
            compiled_bundle_cache: None,
            carried_state_pairs: Vec::new(),
            carry_state_automatically: false,
        }
    }
}

/// A snapshot of the selected backend's diagnostics (rustnn extension).
///
/// Backends opt into reporting statistics; an unsupported capability is returned as `None`
/// by [`crate::mlcontext::MLContext::rustnn_backend_statistics`]. Each variant retains its
/// backend's counter definitions rather than implying comparable measurements across backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BackendStatistics {
    /// Cumulative CoreML tensor I/O counters.
    Coreml(CoremlTensorStatistics),
}

/// Cumulative CoreML tensor I/O counters for a context (rustnn extension).
///
/// These count work in rustnn, not copies or allocations inside CoreML or a driver.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoremlTensorStatistics {
    /// Compute units used by the last dispatched model, including load fallback.
    /// Empty until the first dispatch. This is permission, not measured placement.
    pub last_compute_units: &'static str,
    /// Native tensor buffer allocations, including capacity growth.
    pub native_allocations: u64,
    /// Bytes explicitly read into user-provided host buffers.
    pub host_read_bytes: u64,
    /// Bytes explicitly written from user-provided host buffers.
    pub host_write_bytes: u64,
    /// Inputs supplied from persistent arrays without host materialization.
    pub native_input_bindings: u64,
    /// Input bytes copied or converted to temporary native arrays during dispatch.
    pub input_copy_bytes: u64,
    /// Compatible destination arrays proposed to CoreML.
    pub output_backings_requested: u64,
    /// Returned outputs that are the requested backing object.
    pub output_backings_accepted: u64,
    /// Logical output bytes copied into owned native or host tensor storage.
    pub output_copy_bytes: u64,
    /// Logical outputs fulfilled from graph-proven input or constant copies in
    /// successful dispatches, rather than CoreML's returned features. These are
    /// included in `output_copy_bytes`; this is not a hardware execution counter.
    pub proven_copy_outputs: u64,
}
