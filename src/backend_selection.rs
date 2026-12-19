//! Backend and device selection for [`crate::mlcontext::MLContext::create`].
//!
//! Selection follows the
//! [WebNN device selection explainer](https://github.com/webmachinelearning/webnn/blob/main/device-selection-explainer.md):
//! the caller passes hints and the implementation picks the device. rustnn resolves the hints
//! in this order, skipping backends that are not compiled in or report no device:
//!
//! 1. An explicit device hint ([`crate::mlcontext::MLContextOptions::with_rustnn_device_hint`])
//!    is used as is.
//! 2. `accelerated` with `Default` or `HighPerformance` power preference: TensorRT-RTX (first
//!    CUDA device), then MIGraphX (ROCm GPU), then CoreML (GPU), then LiteRT (GPU), then ONNX
//!    Runtime (GPU, then NPU).
//! 3. `accelerated` with `LowPower`: CoreML (Neural Engine), then LiteRT (NPU), then ONNX
//!    Runtime (NPU).
//! 4. Not accelerated: CoreML (CPU), then LiteRT (CPU), then ONNX Runtime (CPU).
//! 5. ONNX Runtime (CPU) is also tried for accelerated requests, followed by Burn CPU as
//!    the lowest-priority fallback for all power preferences. Burn CPU is enabled by default
//!    through `burn-cpu-runtime` and runs on the host even for accelerated hints.
//! 6. CANN is only selected when requested with a backend or device hint.
//!
//! Explicit backend hints restrict selection to that backend. When nothing
//! matches, creation fails with [`crate::error::Error::NoBackendAvailable`] (or the
//! `ForBackendHint` variant), which lists the wanted and compiled backends.
//!
//! [`Backend::compilable`] lists every known backend; [`Backend::compiled`] lists those enabled
//! for this build and target. Neither loads native runtimes or probes devices.
//! Failed selection retains runtime-loading and device-discovery details in the error's reason;
//! automatic selection can still fall back to another usable backend.
//! ONNX Runtime discovery runs only when selection reaches an ONNX Runtime candidate.

use crate::{
    error::{Error, Result},
    mlcontext::{GpuDevice, MLContextOptions, MLPowerPreference},
};
use strum::{AsRefStr, EnumString, IntoStaticStr, VariantArray};

#[cfg(any(feature = "cann-runtime", feature = "cann-runtime-mock"))]
use crate::backends::cann::CannContext;
#[cfg(feature = "litert-runtime")]
use crate::backends::litert::LiteRtContext;
#[cfg(feature = "onnx-runtime")]
use crate::backends::ort::OrtContext;
#[cfg(feature = "trtx-runtime")]
use crate::backends::trtx::TrtxContext;

#[allow(unused_imports)]
use crate::mlcontext::ListDevices;

/// Device class of a [`BackendDevice`].
// this is a concept of pywebnn
#[derive(Debug, Eq, PartialEq, Copy, Clone)]
pub enum DeviceType {
    /// Host CPU.
    Cpu,
    /// Graphics processor.
    Gpu,
    /// Neural processing unit (Neural Engine, Kirin NPU, ONNX Runtime NPU providers).
    Npu,
}

/// Execution backend. Each variant is compiled in by the matching Cargo feature
/// (`onnx-runtime`, `trtx-runtime`, `migraphx-runtime`, `coreml-runtime`, `litert-runtime`, `cann-runtime`,
/// `burn-cpu-runtime`). Burn CPU is enabled by default.
#[derive(Debug, Eq, PartialEq, Copy, Clone, EnumString, AsRefStr, IntoStaticStr, VariantArray)]
#[strum(serialize_all = "kebab-case")]
pub enum Backend {
    /// ONNX Runtime (`onnx-runtime`).
    Onnx,
    /// NVIDIA TensorRT-RTX (`trtx-runtime`).
    Trtx,
    /// AMD MIGraphX on a ROCm GPU (`migraphx-runtime`).
    Migraphx,
    /// Apple CoreML (`coreml-runtime` on Apple targets; watchOS also needs `coreml-export`).
    Coreml,
    /// LiteRT (`litert-runtime`).
    Litert,
    /// Huawei CANN on OpenHarmony (`cann-runtime`).
    Cann,
    /// Burn NdArray CPU (`burn-cpu-runtime`).
    BurnCpu,
}

impl Backend {
    /// Every known backend, derived from the enum regardless of enabled features or target.
    /// This does not load native runtimes or probe devices.
    pub const fn compilable() -> &'static [Self] {
        Self::VARIANTS
    }

    /// Internal runtimes compiled into this build and supported on its target.
    ///
    /// This does not load native libraries or probe hardware. Use
    /// [`crate::mlcontext::MLContext::create`] to check whether a runtime can serve
    /// the requested power and acceleration hints. The CANN mock counts as a
    /// compiled backend, although it cannot execute a graph.
    pub fn compiled() -> Vec<Self> {
        vec![
            #[cfg(feature = "onnx-runtime")]
            Self::Onnx,
            #[cfg(feature = "trtx-runtime")]
            Self::Trtx,
            #[cfg(feature = "migraphx-runtime")]
            Self::Migraphx,
            #[cfg(all(
                feature = "coreml-runtime",
                target_vendor = "apple",
                any(not(target_os = "watchos"), feature = "coreml-export")
            ))]
            Self::Coreml,
            #[cfg(feature = "litert-runtime")]
            Self::Litert,
            #[cfg(any(feature = "cann-runtime", feature = "cann-runtime-mock"))]
            Self::Cann,
            #[cfg(feature = "burn-cpu-runtime")]
            Self::BurnCpu,
        ]
    }
}

/// A concrete device of a [`Backend`], as returned by
/// [`crate::mlcontext::MLContext::rustnn_device`] or passed as a device hint.
///
/// Only internal backends are represented; registering external backends (as the converter
/// registry allows) may come later.
#[derive(Debug, Eq, PartialEq, Copy, Clone)]
pub enum BackendDevice {
    /// An ONNX Runtime execution-provider device.
    Onnx {
        /// Index in the device list reported by ONNX Runtime.
        ep_device_idx: usize,
        /// Device class of that execution provider.
        device_type: DeviceType,
    },
    /// A CUDA device used by TensorRT-RTX.
    Trtx {
        /// CUDA device ordinal.
        cuda_device_idx: u32,
    },
    /// The ROCm GPU MIGraphX selects.
    Migraphx,
    /// CoreML with the compute units matching `device_type`.
    Coreml {
        //device_idx: u64,
        /// CPU, GPU or Neural Engine (NPU).
        device_type: DeviceType,
    },
    /// LiteRT with the accelerator matching `device_type`.
    LiteRt {
        /// CPU, GPU or NPU accelerator.
        device_type: DeviceType,
    },
    /// A CANN NPU.
    Cann {
        /// Always `Npu`.
        device_type: DeviceType,
    },
    /// Burn NdArray on the host CPU.
    BurnCpu,
    //WebNN {
    //options: MLContextOptions,
    //},
    //ExternalBackend,
}

impl BackendDevice {
    /// The backend this device belongs to.
    pub fn backend(&self) -> Backend {
        match self {
            BackendDevice::Onnx { .. } => Backend::Onnx,
            BackendDevice::Trtx { .. } => Backend::Trtx,
            BackendDevice::Migraphx => Backend::Migraphx,
            BackendDevice::Coreml { .. } => Backend::Coreml,
            BackendDevice::LiteRt { .. } => Backend::Litert,
            BackendDevice::Cann { .. } => Backend::Cann,
            BackendDevice::BurnCpu => Backend::BurnCpu,
        }
    }

    /// Device class; TensorRT and MIGraphX devices are always GPUs.
    pub fn device_type(&self) -> DeviceType {
        match self {
            BackendDevice::Trtx { .. } | BackendDevice::Migraphx => DeviceType::Gpu,
            BackendDevice::BurnCpu => DeviceType::Cpu,
            BackendDevice::Onnx { device_type, .. }
            | BackendDevice::Coreml { device_type }
            | BackendDevice::LiteRt { device_type }
            | BackendDevice::Cann { device_type } => *device_type,
        }
    }

    /// `true` for NPU devices.
    pub fn is_npu(&self) -> bool {
        self.device_type() == DeviceType::Npu
    }

    /// `true` for GPU devices.
    pub fn is_gpu(&self) -> bool {
        self.device_type() == DeviceType::Gpu
    }

    /// `true` for CPU devices.
    pub fn is_cpu(&self) -> bool {
        self.device_type() == DeviceType::Cpu
    }

    #[cfg(feature = "trtx-runtime")]
    #[allow(dead_code)]
    pub(crate) fn as_trtx_device(&self) -> Option<&u32> {
        if let Self::Trtx { cuda_device_idx } = self {
            Some(cuda_device_idx)
        } else {
            None
        }
    }
}

// Keep selection failures without preventing another backend from satisfying the hints.
#[cfg(any(
    feature = "onnx-runtime",
    feature = "trtx-runtime",
    feature = "migraphx-runtime",
    feature = "litert-runtime"
))]
fn discover_devices(
    backend: Backend,
    result: Result<Vec<BackendDevice>>,
    failures: &mut Vec<(Backend, Error)>,
) -> Vec<BackendDevice> {
    match result {
        Ok(devices) => {
            if devices.is_empty() {
                failures.push((backend, Error::NoDeviceAvailable));
            }
            devices
        }
        Err(error) => {
            failures.push((backend, error));
            Vec::new()
        }
    }
}

/// Why `backend` is not in [`Backend::compiled`], naming the Cargo feature to enable. CoreML
/// also needs an Apple target, and on watchOS, which has no Core ML model compiler, the
/// `coreml-export` feature as well.
fn compile_time_disabled_reason(backend: Backend, apple: bool, watchos: bool) -> String {
    let name = backend.as_ref();
    let feature = match backend {
        Backend::Onnx => "onnx-runtime",
        Backend::Trtx => "trtx-runtime",
        Backend::Migraphx => "migraphx-runtime",
        Backend::Coreml if !apple => {
            return format!("{name} is compile-time disabled: it needs an Apple target");
        }
        Backend::Coreml if watchos && cfg!(feature = "coreml-runtime") => {
            return format!(
                "{name} is compile-time disabled on watchOS without the `coreml-export` feature: \
                 watchOS has no Core ML model compiler, so graphs are written by the pure-Rust \
                 exporter"
            );
        }
        Backend::Coreml if watchos => {
            return format!(
                "{name} is compile-time disabled on this target; enable the `coreml-runtime` \
                 and `coreml-export` features"
            );
        }
        Backend::Coreml => "coreml-runtime",
        Backend::Litert => "litert-runtime",
        Backend::Cann => "cann-runtime",
        Backend::BurnCpu => "burn-cpu-runtime",
    };
    format!("{name} is compile-time disabled on this target; enable the `{feature}` feature")
}

fn selection_failure_reason(
    options: &MLContextOptions,
    mut failures: Vec<(Backend, Error)>,
) -> Box<dyn std::error::Error + Send + Sync> {
    if let Some(backend) = options.backend_hint
        && !Backend::compiled().contains(&backend)
    {
        return compile_time_disabled_reason(
            backend,
            cfg!(target_vendor = "apple"),
            cfg!(target_os = "watchos"),
        )
        .into();
    }
    if failures.len() == 1 {
        return failures.pop().unwrap().1.into();
    }
    if failures.is_empty() {
        return "no device matches the requested power and acceleration hints".into();
    }
    // Independent attempts are siblings, not a single causal chain.
    failures
        .into_iter()
        .map(|(backend, error)| {
            format!(
                "{}:\n  {}",
                backend.as_ref(),
                crate::error::format_error_chain(&error).replace('\n', "\n  ")
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
        .into()
}

pub(crate) fn select_backend(options: &MLContextOptions) -> Result<BackendDevice> {
    if let Some(device_hint) = options.device_hint {
        return Ok(device_hint);
    }
    #[allow(unused_mut)]
    let mut failures = Vec::new();
    let have_trtx = cfg!(feature = "trtx-runtime");
    let want_trtx = options.backend_hint.is_none() || options.backend_hint == Some(Backend::Trtx);
    #[cfg(feature = "trtx-runtime")]
    let trtx_devices = if want_trtx
        && options.accelerated
        && options.power_preference != MLPowerPreference::LowPower
    {
        discover_devices(
            Backend::Trtx,
            TrtxContext::try_list_devices(),
            &mut failures,
        )
    } else {
        Vec::new()
    };

    // MIGraphX serves the same hints as TensorRT, on ROCm GPUs.
    #[cfg(feature = "migraphx-runtime")]
    let migraphx_devices = if (options.backend_hint.is_none()
        || options.backend_hint == Some(Backend::Migraphx))
        && options.accelerated
        && options.power_preference != MLPowerPreference::LowPower
    {
        discover_devices(
            Backend::Migraphx,
            crate::backends::migraphx::MigraphxContext::try_list_devices(),
            &mut failures,
        )
    } else {
        Vec::new()
    };

    #[cfg(any(feature = "cann-runtime", feature = "cann-runtime-mock"))]
    let have_cann = cfg!(any(feature = "cann-runtime", feature = "cann-runtime-mock"));
    #[cfg(not(any(feature = "cann-runtime", feature = "cann-runtime-mock")))]
    let have_cann = false;
    let want_cann = options.backend_hint == Some(Backend::Cann);
    #[cfg(any(feature = "cann-runtime", feature = "cann-runtime-mock"))]
    let cann_devices = CannContext::list_devices();

    let have_onnx = cfg!(feature = "onnx-runtime");
    let want_onnx = options.backend_hint.is_none() || options.backend_hint == Some(Backend::Onnx);

    // watchOS has no public model compiler, so CoreML there needs the Rust exporter.
    let have_coreml = cfg!(all(
        target_vendor = "apple",
        feature = "coreml-runtime",
        any(not(target_os = "watchos"), feature = "coreml-export")
    ));
    let want_coreml =
        options.backend_hint.is_none() || options.backend_hint == Some(Backend::Coreml);

    let have_litert = cfg!(feature = "litert-runtime");
    let want_litert =
        options.backend_hint.is_none() || options.backend_hint == Some(Backend::Litert);
    #[cfg(feature = "litert-runtime")]
    let litert_devices = if want_litert {
        discover_devices(
            Backend::Litert,
            LiteRtContext::try_list_devices(),
            &mut failures,
        )
    } else {
        Vec::new()
    };
    #[cfg(feature = "onnx-runtime")]
    let onnx_devices = std::cell::OnceCell::new();
    #[cfg(feature = "trtx-runtime")]
    let trtx_loaded = if !trtx_devices.is_empty() {
        match trtx::dynamically_load_tensorrt(None::<String>) {
            Ok(_) => true,
            Err(error) => {
                failures.push((
                    Backend::Trtx,
                    Error::ContextCreationError {
                        source: error.into(),
                    },
                ));
                false
            }
        }
    } else {
        false
    };

    Ok(match (options.power_preference, options.accelerated) {
        // Trtx
        #[cfg(feature = "trtx-runtime")]
        (MLPowerPreference::Default | MLPowerPreference::HighPerformance, true)
            if have_trtx
                && want_trtx
                && let [first, ..] = trtx_devices.as_slice()
                && trtx_loaded =>
        {
            *first
        }

        // MIGraphX
        #[cfg(feature = "migraphx-runtime")]
        (MLPowerPreference::Default | MLPowerPreference::HighPerformance, true)
            if let [first, ..] = migraphx_devices.as_slice() =>
        {
            *first
        }

        // CANN (Huawei Ascend NPU)
        #[cfg(any(feature = "cann-runtime", feature = "cann-runtime-mock"))]
        (_, _)
            if have_cann
                && want_cann
                && let [first, ..] = cann_devices.as_slice() =>
        {
            *first
        }

        // CoreML
        (MLPowerPreference::Default | MLPowerPreference::HighPerformance, true)
            if have_coreml && want_coreml =>
        {
            BackendDevice::Coreml {
                device_type: DeviceType::Gpu,
            }
        }
        (MLPowerPreference::LowPower, true) if have_coreml && want_coreml => {
            BackendDevice::Coreml {
                device_type: DeviceType::Npu,
            }
        }
        (_, false) if have_coreml && want_coreml => BackendDevice::Coreml {
            device_type: DeviceType::Cpu,
        },
        // LiteRT
        #[cfg(feature = "litert-runtime")]
        (MLPowerPreference::Default | MLPowerPreference::HighPerformance, true)
            if have_litert
                && want_litert
                && let Some(first) = litert_devices.iter().find(|device| device.is_gpu()) =>
        {
            *first
        }
        #[cfg(feature = "litert-runtime")]
        (MLPowerPreference::LowPower, true)
            if have_litert
                && want_litert
                && let Some(first) = litert_devices.iter().find(|device| device.is_npu()) =>
        {
            *first
        }
        #[cfg(feature = "litert-runtime")]
        (_, false)
            if have_litert
                && want_litert
                && let Some(first) = litert_devices.iter().find(|device| device.is_cpu()) =>
        {
            *first
        }
        // ORT
        #[cfg(feature = "onnx-runtime")]
        (MLPowerPreference::Default | MLPowerPreference::HighPerformance, true)
            if have_onnx
                && want_onnx
                && let Ok(devices) = onnx_devices.get_or_init(OrtContext::try_list_devices)
                && let Some(first) = devices.iter().find(|d| d.is_gpu()) =>
        {
            *first
        }
        #[cfg(feature = "onnx-runtime")]
        (MLPowerPreference::Default | MLPowerPreference::LowPower, true)
            if have_onnx
                && want_onnx
                && let Ok(devices) = onnx_devices.get_or_init(OrtContext::try_list_devices)
                && let Some(first) = devices.iter().find(|d| d.is_npu()) =>
        {
            *first
        }
        // TODO: confirm whether we are allowed to return CPU, if user wanted accelerated (IRC
        // chrome did have this behavior in browser)
        #[cfg(feature = "onnx-runtime")]
        (_, _)
            if have_onnx
                && want_onnx
                && let Ok(devices) = onnx_devices.get_or_init(OrtContext::try_list_devices)
                && let Some(first) = devices.iter().find(|d| d.is_cpu()) =>
        {
            *first
        }
        // Lowest-priority fallback for every power preference, including accelerated requests.
        // An explicit hint for another backend must never silently select Burn CPU.
        #[cfg(feature = "burn-cpu-runtime")]
        (_, _)
            if options.backend_hint.is_none() || options.backend_hint == Some(Backend::BurnCpu) =>
        {
            BackendDevice::BurnCpu
        }
        _ => {
            #[cfg(feature = "onnx-runtime")]
            if let Some(result) = onnx_devices.into_inner() {
                let _ = discover_devices(Backend::Onnx, result, &mut failures);
            }
            let reason = selection_failure_reason(options, failures);
            if let Some(backend_hint) = options.backend_hint {
                return Err(crate::error::Error::NoBackendAvailableForBackendHint {
                    reason,
                    backend_hint,
                    want_trtx,
                    have_trtx,
                    want_onnx,
                    have_onnx,
                    want_coreml,
                    have_coreml,
                    want_litert,
                    have_litert,
                    want_cann,
                    have_cann,
                });
            } else {
                return Err(crate::error::Error::NoBackendAvailable {
                    reason,
                    want_trtx,
                    have_trtx,
                    want_onnx,
                    have_onnx,
                    want_coreml,
                    have_coreml,
                    want_litert,
                    have_litert,
                    want_cann,
                    have_cann,
                });
            }
        }
    })
}

pub(crate) fn select_backend_by_gpu(_gpu_device: &GpuDevice) -> Result<BackendDevice> {
    todo!()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_compiled_out_backend_names_its_feature() {
        for (backend, feature) in [
            (Backend::Onnx, "`onnx-runtime`"),
            (Backend::Trtx, "`trtx-runtime`"),
            (Backend::Migraphx, "`migraphx-runtime`"),
            (Backend::Coreml, "`coreml-runtime`"),
            (Backend::Litert, "`litert-runtime`"),
            (Backend::Cann, "`cann-runtime`"),
            (Backend::BurnCpu, "`burn-cpu-runtime`"),
        ] {
            let reason = compile_time_disabled_reason(backend, true, false);
            assert!(reason.starts_with(backend.as_ref()), "{reason}");
            assert!(reason.contains("compile-time disabled"), "{reason}");
            assert!(reason.contains(feature), "{reason}");
        }
    }

    #[test]
    fn coreml_names_the_apple_target_and_the_watchos_export_feature() {
        let reason = compile_time_disabled_reason(Backend::Coreml, false, false);
        assert!(reason.contains("Apple target"), "{reason}");
        let reason = compile_time_disabled_reason(Backend::Coreml, true, true);
        assert!(reason.contains("`coreml-export`"), "{reason}");
    }
}
