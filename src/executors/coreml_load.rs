//! Load-policy diagnostics, independent of Objective-C and prediction.

use crate::backend_selection::DeviceType;
use crate::error::GraphError;
use crate::mlcontextoptions::CoremlCompileRoute;

/// The CoreML loading route, not an execution device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoremlLoadRoute {
    /// Load an in-memory `MLModelAsset`.
    InMemoryAsset,
    /// Compile a source URL and load the resulting `.mlmodelc`.
    CompiledUrl,
    /// Write the `.mlmodelc` in this process with `mlmodelc-export` (the `coreml-export`
    /// feature) and load it from that URL.
    RustExport,
}

/// A compile route with [`CoremlCompileRoute::Auto`] resolved for this build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResolvedCompileRoute {
    /// Apple's compiler only.
    Native,
    /// Apple's compiler first; on a native failure, the Rust exporter.
    NativeThenRustExport,
    /// The Rust exporter only.
    RustExport,
}

impl ResolvedCompileRoute {
    /// The route whose bundle the compiled-bundle cache keeps under this policy, with its
    /// name in the cache key, or `None` when the first attempt loads in memory and leaves
    /// no bundle. The arguments are those of [`LoadTrace::compile_routes`].
    ///
    /// Bundles from Apple's compiler are keyed `native` under either native policy, and
    /// only the exporter-only policy keys `rust-export`: a bundle the exporter wrote as the
    /// fallback of a failed native compile is never stored under the native name.
    pub(super) fn cached_route(
        self,
        use_memory: bool,
        url_crashes: bool,
    ) -> Option<(CoremlLoadRoute, &'static str)> {
        match self {
            Self::Native | Self::NativeThenRustExport => {
                (!use_memory).then_some((CoremlLoadRoute::CompiledUrl, "native"))
            }
            Self::RustExport => {
                (!url_crashes).then_some((CoremlLoadRoute::RustExport, "rust-export"))
            }
        }
    }
}

/// Decide the compile route from the option, the compiled features and the target.
///
/// `Auto` keeps today's native behavior wherever Apple's compiler exists and only adds the
/// exporter as a fallback when it is compiled in; on watchOS the native compiler does not
/// exist, so `Auto` goes straight to the exporter. An explicit `RustExport` without the
/// feature is an error rather than a silent native build.
pub(super) fn resolve_compile_route(
    route: CoremlCompileRoute,
    exporter_available: bool,
    native_compiler_available: bool,
) -> Result<ResolvedCompileRoute, GraphError> {
    match route {
        CoremlCompileRoute::Native => Ok(ResolvedCompileRoute::Native),
        CoremlCompileRoute::RustExport if exporter_available => {
            Ok(ResolvedCompileRoute::RustExport)
        }
        CoremlCompileRoute::RustExport => Err(GraphError::CoremlRuntimeFailed {
            reason: "CoremlCompileRoute::RustExport requires the `coreml-export` Cargo feature"
                .to_string(),
        }),
        CoremlCompileRoute::Auto => Ok(match (exporter_available, native_compiler_available) {
            (false, _) => ResolvedCompileRoute::Native,
            (true, false) => ResolvedCompileRoute::RustExport,
            (true, true) => ResolvedCompileRoute::NativeThenRustExport,
        }),
    }
}

/// The compile route for this build: the exporter is compiled in with `coreml-export`,
/// and the public `MLModel.compileModel` API exists on every Apple target except watchOS.
pub(super) fn resolve_compile_route_for_target(
    route: CoremlCompileRoute,
) -> Result<ResolvedCompileRoute, GraphError> {
    resolve_compile_route(
        route,
        cfg!(feature = "coreml-export"),
        !cfg!(target_os = "watchos"),
    )
}

/// Whether `MLModelAsset` can be created from specification data on this target; the
/// initializers are `API_UNAVAILABLE(watchos)`.
pub(super) fn in_memory_asset_available_for_target() -> bool {
    !cfg!(target_os = "watchos")
}

/// An unsuccessful attempt preceding a successful model load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoremlLoadFailure {
    /// Route on which the failure occurred.
    pub route: CoremlLoadRoute,
    /// Requested policy for this attempt, or `None` if route preparation failed.
    pub compute_units: Option<&'static str>,
    /// Original CoreML or preparation error; no tensor contents are retained.
    pub reason: String,
}

/// What the compiled-bundle cache did for one load (rustnn extension).
///
/// Enabled with `CoremlOptions::compiled_bundle_cache`. The cache never decides whether a
/// build succeeds: on `Error` the graph was compiled as without the cache.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CacheOutcome {
    /// No cache directory was configured, or the graph loaded in memory, where no bundle
    /// exists to keep (input-free programs, and float16 graphs under the native lowering
    /// unless the compile route is the Rust exporter).
    Disabled,
    /// A complete entry for the key was loaded; `MLModel.compileModel` did not run.
    Hit,
    /// No complete entry existed; the graph was compiled and the bundle was published.
    Miss,
    /// The cache was enabled but could not serve or store the entry (an unreadable or
    /// unloadable entry, a key collision, a failed copy or publish). The message names the
    /// step; the graph was compiled as without the cache, and a stale entry was removed.
    Error(String),
}

/// Why and how a graph was successfully loaded by CoreML.
///
/// Compute units are permissions, not measured CPU/GPU/Neural Engine placement.
/// An accelerator-enabled load can still schedule every operation on the CPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoremlLoadDiagnostics {
    /// Policy selected for the requested backend device before any fallback.
    pub requested_compute_units: &'static str,
    /// Policy of the successful load.
    pub loaded_compute_units: &'static str,
    /// Route of the successful load.
    pub route: CoremlLoadRoute,
    /// Earlier failures in attempt order, including successful CPU/URL fallback.
    pub failures: Vec<CoremlLoadFailure>,
    /// What the compiled-bundle cache did; `Disabled` unless the option is set.
    pub cache: CacheOutcome,
    /// Graph `(input, output)` name pairs kept inside the model as CoreML states
    /// (`CoremlOptions::carried_state_pairs` and `carry_state_automatically`); empty for a
    /// stateless model. These pairs are not dispatch bindings.
    pub carried_state_pairs: Vec<(String, String)>,
}

pub(super) fn compute_unit_for_device(device: DeviceType) -> (i64, &'static str) {
    match device {
        DeviceType::Npu => (3, "CPU_AND_NE"),
        DeviceType::Gpu => (1, "CPU_AND_GPU"),
        DeviceType::Cpu => (0, "CPU_ONLY"),
    }
}

/// Whether programs loaded from a URL must run on the CPU on this target.
///
/// On Intel Macs (macOS 15.7.9, Iris Plus 655) a program Core ML loads from a `.mlmodelc`
/// URL with GPU compute units can abort the process while it compiles (float16 reductions,
/// rank-5 batchNormalization, quantized gathers) or return wrong values (constant weights
/// with a zero point). Apple's own compiler output fails the same way, and the in-memory
/// asset of the same program is correct. These are aborts, not errors, so the CPU fallback
/// in [`LoadTrace::policies`] cannot catch them; URL loads skip the accelerator instead.
pub(super) const URL_LOADS_CPU_ONLY: bool = cfg!(all(target_os = "macos", target_arch = "x86_64"));

pub(super) struct LoadTrace {
    preferred: (i64, &'static str),
    failures: Vec<CoremlLoadFailure>,
    url_loads_cpu_only: bool,
}

impl LoadTrace {
    pub(super) fn new(device: DeviceType) -> Self {
        Self::with_url_policy(device, URL_LOADS_CPU_ONLY)
    }

    pub(super) fn with_url_policy(device: DeviceType, url_loads_cpu_only: bool) -> Self {
        Self {
            preferred: compute_unit_for_device(device),
            failures: Vec::new(),
            url_loads_cpu_only,
        }
    }

    pub(super) fn prepare<T>(
        &mut self,
        route: CoremlLoadRoute,
        prepare: impl FnOnce() -> Result<T, GraphError>,
    ) -> Result<T, GraphError> {
        prepare().inspect_err(|error| {
            self.failures.push(CoremlLoadFailure {
                route,
                compute_units: None,
                reason: error.to_string(),
            });
        })
    }

    pub(super) fn policies<T>(
        &mut self,
        route: CoremlLoadRoute,
        mut load: impl FnMut(i64) -> Result<T, String>,
    ) -> Result<(T, &'static str), GraphError> {
        let candidates = [self.preferred, (0, "CPU_ONLY")];
        let count = if self.preferred.0 == 0 { 1 } else { 2 };
        // An accelerator load from a URL is skipped where it can abort the process; the
        // diagnostics then show the requested policy beside `CPU_ONLY`.
        let first = usize::from(
            self.url_loads_cpu_only && count == 2 && route != CoremlLoadRoute::InMemoryAsset,
        );
        let mut last_error = String::from("MLModel load failed");
        for &(code, name) in &candidates[first..count] {
            match load(code) {
                Ok(value) => return Ok((value, name)),
                Err(reason) => {
                    self.failures.push(CoremlLoadFailure {
                        route,
                        compute_units: Some(name),
                        reason: reason.clone(),
                    });
                    last_error = reason;
                }
            }
        }
        Err(GraphError::CoremlRuntimeFailed { reason: last_error })
    }

    pub(super) fn routes<T>(
        &mut self,
        use_memory: bool,
        mut load: impl FnMut(&mut Self, CoremlLoadRoute) -> Result<T, GraphError>,
    ) -> Result<T, GraphError> {
        if !use_memory {
            return load(self, CoremlLoadRoute::CompiledUrl);
        }
        load(self, CoremlLoadRoute::InMemoryAsset).or_else(|memory_error| {
            load(self, CoremlLoadRoute::CompiledUrl).map_err(|url_error| {
                GraphError::CoremlRuntimeFailed {
                    reason: format!(
                        "in-memory model load failed ({memory_error}); URL fallback failed ({url_error})"
                    ),
                }
            })
        })
    }

    /// Run the attempts of a resolved compile route in order.
    ///
    /// `Native` is [`Self::routes`]. `RustExport` loads the exported bundle, and
    /// `NativeThenRustExport` tries it after every native attempt has failed.
    ///
    /// An exported bundle is loaded from a URL. `url_crashes` marks the input-free
    /// constant-copy programs on which BNNS crashes through any URL load, so the exporter
    /// never loads them: `RustExport` sends them to the in-memory asset, or fails where
    /// `in_memory_available` is false (watchOS has no in-memory specification loader),
    /// and `NativeThenRustExport` does not add the export attempt.
    pub(super) fn compile_routes<T>(
        &mut self,
        resolved: ResolvedCompileRoute,
        use_memory: bool,
        url_crashes: bool,
        in_memory_available: bool,
        mut load: impl FnMut(&mut Self, CoremlLoadRoute) -> Result<T, GraphError>,
    ) -> Result<T, GraphError> {
        match resolved {
            ResolvedCompileRoute::Native => self.routes(use_memory, load),
            ResolvedCompileRoute::RustExport if !url_crashes => {
                load(self, CoremlLoadRoute::RustExport)
            }
            ResolvedCompileRoute::RustExport if in_memory_available => {
                load(self, CoremlLoadRoute::InMemoryAsset)
            }
            ResolvedCompileRoute::RustExport => self.prepare(CoremlLoadRoute::RustExport, || {
                Err(GraphError::CoremlRuntimeFailed {
                    reason: "CoremlCompileRoute::RustExport cannot load an input-free program \
                             of constant copies: Core ML crashes on it from a URL, and this \
                             target has no in-memory model loader"
                        .to_string(),
                })
            }),
            ResolvedCompileRoute::NativeThenRustExport => {
                let native_error = match self.routes(use_memory, &mut load) {
                    Ok(value) => return Ok(value),
                    Err(error) => error,
                };
                if url_crashes {
                    return Err(native_error);
                }
                load(self, CoremlLoadRoute::RustExport).map_err(|export_error| {
                    GraphError::CoremlRuntimeFailed {
                        reason: format!(
                            "native CoreML compile failed ({native_error}); Rust export fallback failed ({export_error})"
                        ),
                    }
                })
            }
        }
    }

    pub(super) fn finish(
        &self,
        route: CoremlLoadRoute,
        loaded_compute_units: &'static str,
    ) -> CoremlLoadDiagnostics {
        let diagnostics = CoremlLoadDiagnostics {
            requested_compute_units: self.preferred.1,
            loaded_compute_units,
            route,
            failures: self.failures.clone(),
            cache: CacheOutcome::Disabled,
            carried_state_pairs: Vec::new(),
        };
        log::debug!("CoreML model load: {diagnostics:?}");
        diagnostics
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cache_keeps_the_bundle_of_the_first_url_attempt() {
        use CoremlLoadRoute::{CompiledUrl, RustExport};
        for native in [
            ResolvedCompileRoute::Native,
            ResolvedCompileRoute::NativeThenRustExport,
        ] {
            for url_crashes in [false, true] {
                assert_eq!(
                    native.cached_route(false, url_crashes),
                    Some((CompiledUrl, "native")),
                    "{native:?}"
                );
                assert_eq!(native.cached_route(true, url_crashes), None, "{native:?}");
            }
        }
        // The exporter ignores the in-memory preference; only the constant-copy programs
        // leave it for the in-memory asset.
        for use_memory in [false, true] {
            assert_eq!(
                ResolvedCompileRoute::RustExport.cached_route(use_memory, false),
                Some((RustExport, "rust-export"))
            );
            assert_eq!(
                ResolvedCompileRoute::RustExport.cached_route(use_memory, true),
                None
            );
        }
    }

    #[test]
    fn native_route_is_native_regardless_of_the_exporter() {
        for exporter in [false, true] {
            for native in [false, true] {
                assert_eq!(
                    resolve_compile_route(CoremlCompileRoute::Native, exporter, native).unwrap(),
                    ResolvedCompileRoute::Native
                );
            }
        }
    }

    #[test]
    fn auto_without_the_exporter_keeps_the_native_compiler() {
        for native in [false, true] {
            assert_eq!(
                resolve_compile_route(CoremlCompileRoute::Auto, false, native).unwrap(),
                ResolvedCompileRoute::Native
            );
        }
    }

    #[test]
    fn auto_with_the_exporter_prefers_native_and_falls_back() {
        assert_eq!(
            resolve_compile_route(CoremlCompileRoute::Auto, true, true).unwrap(),
            ResolvedCompileRoute::NativeThenRustExport
        );
        // watchOS: no public compiler, so the exporter is the only route.
        assert_eq!(
            resolve_compile_route(CoremlCompileRoute::Auto, true, false).unwrap(),
            ResolvedCompileRoute::RustExport
        );
    }

    #[test]
    fn explicit_rust_export_needs_the_feature() {
        assert_eq!(
            resolve_compile_route(CoremlCompileRoute::RustExport, true, true).unwrap(),
            ResolvedCompileRoute::RustExport
        );
        let error = resolve_compile_route(CoremlCompileRoute::RustExport, false, true).unwrap_err();
        assert!(error.to_string().contains("coreml-export"), "{error}");
    }

    #[test]
    fn default_route_resolves_for_this_build() {
        let expected = match (cfg!(feature = "coreml-export"), cfg!(target_os = "watchos")) {
            (false, _) => ResolvedCompileRoute::Native,
            (true, false) => ResolvedCompileRoute::NativeThenRustExport,
            (true, true) => ResolvedCompileRoute::RustExport,
        };
        assert_eq!(
            resolve_compile_route_for_target(CoremlCompileRoute::default()).unwrap(),
            expected
        );
    }

    fn simulate(
        device: DeviceType,
        memory: bool,
        successful: (CoremlLoadRoute, i64),
    ) -> (CoremlLoadDiagnostics, Vec<(CoremlLoadRoute, i64)>) {
        let mut trace = LoadTrace::with_url_policy(device, false);
        let mut attempts = Vec::new();
        let diagnostics = trace
            .routes(memory, |trace, route| {
                let (_, name) = trace.policies(route, |code| {
                    attempts.push((route, code));
                    if (route, code) == successful {
                        Ok(())
                    } else {
                        Err(format!("rejected {route:?}/{code}"))
                    }
                })?;
                Ok(trace.finish(route, name))
            })
            .unwrap();
        (diagnostics, attempts)
    }

    /// What `compile_routes` did when only `successful` loads.
    struct Simulated {
        result: Result<CoremlLoadDiagnostics, GraphError>,
        attempts: Vec<(CoremlLoadRoute, i64)>,
        failures: Vec<CoremlLoadFailure>,
    }

    fn simulate_compile(
        resolved: ResolvedCompileRoute,
        memory: bool,
        url_crashes: bool,
        in_memory_available: bool,
        successful: Option<(CoremlLoadRoute, i64)>,
    ) -> Simulated {
        let mut trace = LoadTrace::with_url_policy(DeviceType::Gpu, false);
        let mut attempts = Vec::new();
        let result = trace.compile_routes(
            resolved,
            memory,
            url_crashes,
            in_memory_available,
            |trace, route| {
                let (_, name) = trace.policies(route, |code| {
                    attempts.push((route, code));
                    if Some((route, code)) == successful {
                        Ok(())
                    } else {
                        Err(format!("rejected {route:?}/{code}"))
                    }
                })?;
                Ok(trace.finish(route, name))
            },
        );
        Simulated {
            result,
            attempts,
            failures: trace.failures,
        }
    }

    const MEMORY: CoremlLoadRoute = CoremlLoadRoute::InMemoryAsset;
    const URL: CoremlLoadRoute = CoremlLoadRoute::CompiledUrl;
    const EXPORT: CoremlLoadRoute = CoremlLoadRoute::RustExport;

    #[test]
    fn native_compile_route_never_attempts_the_exporter() {
        let Simulated {
            result, attempts, ..
        } = simulate_compile(ResolvedCompileRoute::Native, true, false, true, None);
        assert_eq!(attempts, [(MEMORY, 1), (MEMORY, 0), (URL, 1), (URL, 0)]);
        assert!(result.is_err());
    }

    #[test]
    fn export_follows_every_failed_native_attempt_and_keeps_their_failures() {
        let Simulated {
            result, attempts, ..
        } = simulate_compile(
            ResolvedCompileRoute::NativeThenRustExport,
            true,
            false,
            true,
            Some((EXPORT, 1)),
        );
        assert_eq!(
            attempts,
            [(MEMORY, 1), (MEMORY, 0), (URL, 1), (URL, 0), (EXPORT, 1)]
        );
        let result = result.unwrap();
        assert_eq!(result.route, EXPORT);
        assert_eq!(result.loaded_compute_units, "CPU_AND_GPU");
        let failed: Vec<_> = result.failures.iter().map(|f| f.route).collect();
        assert_eq!(failed, [MEMORY, MEMORY, URL, URL]);

        // Without the in-memory attempt the order is URL, then the exporter.
        let Simulated {
            result, attempts, ..
        } = simulate_compile(
            ResolvedCompileRoute::NativeThenRustExport,
            false,
            false,
            true,
            Some((EXPORT, 0)),
        );
        assert_eq!(attempts, [(URL, 1), (URL, 0), (EXPORT, 1), (EXPORT, 0)]);
        assert_eq!(result.unwrap().loaded_compute_units, "CPU_ONLY");
    }

    #[test]
    fn native_success_does_not_reach_the_exporter() {
        for successful in [(MEMORY, 1), (URL, 0)] {
            let Simulated {
                result, attempts, ..
            } = simulate_compile(
                ResolvedCompileRoute::NativeThenRustExport,
                true,
                false,
                true,
                Some(successful),
            );
            assert_eq!(result.unwrap().route, successful.0);
            assert!(attempts.iter().all(|&(route, _)| route != EXPORT));
        }
    }

    #[test]
    fn failed_export_fallback_reports_both_errors() {
        let Simulated {
            result, failures, ..
        } = simulate_compile(
            ResolvedCompileRoute::NativeThenRustExport,
            false,
            false,
            true,
            None,
        );
        let error = result.unwrap_err().to_string();
        assert!(error.contains("rejected CompiledUrl/0"), "{error}");
        assert!(error.contains("rejected RustExport/0"), "{error}");
        assert_eq!(failures.len(), 4);
    }

    #[test]
    fn explicit_export_attempts_only_the_exported_bundle() {
        let Simulated {
            result, attempts, ..
        } = simulate_compile(
            ResolvedCompileRoute::RustExport,
            true,
            false,
            true,
            Some((EXPORT, 0)),
        );
        assert_eq!(attempts, [(EXPORT, 1), (EXPORT, 0)]);
        assert_eq!(result.unwrap().route, EXPORT);
    }

    #[test]
    fn url_crashing_programs_never_reach_the_exported_bundle() {
        // Explicit export: in memory where that loader exists.
        let Simulated {
            result, attempts, ..
        } = simulate_compile(
            ResolvedCompileRoute::RustExport,
            false,
            true,
            true,
            Some((MEMORY, 1)),
        );
        assert_eq!(attempts, [(MEMORY, 1)]);
        assert_eq!(result.unwrap().route, MEMORY);

        // watchOS: an error before any load, recorded as a preparation failure.
        let Simulated {
            result,
            attempts,
            failures,
            ..
        } = simulate_compile(ResolvedCompileRoute::RustExport, false, true, false, None);
        assert!(attempts.is_empty());
        let error = result.unwrap_err().to_string();
        assert!(error.contains("no in-memory model loader"), "{error}");
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].route, EXPORT);
        assert_eq!(failures[0].compute_units, None);

        // Fallback: the native error is returned without an export attempt.
        let Simulated {
            result, attempts, ..
        } = simulate_compile(
            ResolvedCompileRoute::NativeThenRustExport,
            true,
            true,
            true,
            None,
        );
        assert!(attempts.iter().all(|&(route, _)| route != EXPORT));
        assert!(!result.unwrap_err().to_string().contains("Rust export"));
    }

    #[test]
    fn url_loads_skip_the_accelerator_under_the_cpu_only_policy() {
        for route in [CoremlLoadRoute::CompiledUrl, CoremlLoadRoute::RustExport] {
            let mut trace = LoadTrace::with_url_policy(DeviceType::Gpu, true);
            let mut attempts = Vec::new();
            let (_, name) = trace
                .policies(route, |code| {
                    attempts.push(code);
                    Ok::<_, String>(())
                })
                .unwrap();
            let diagnostics = trace.finish(route, name);
            assert_eq!(attempts, [0]);
            assert_eq!(diagnostics.requested_compute_units, "CPU_AND_GPU");
            assert_eq!(diagnostics.loaded_compute_units, "CPU_ONLY");
            assert!(diagnostics.failures.is_empty());
        }
        let mut trace = LoadTrace::with_url_policy(DeviceType::Gpu, true);
        let mut attempts = Vec::new();
        trace
            .policies(CoremlLoadRoute::InMemoryAsset, |code| {
                attempts.push(code);
                Ok::<_, String>(())
            })
            .unwrap();
        assert_eq!(attempts, [1]);
    }

    #[test]
    fn cpu_fallback_retains_original_policy_and_error() {
        for device in [DeviceType::Gpu, DeviceType::Npu] {
            let route = CoremlLoadRoute::InMemoryAsset;
            let (result, attempts) = simulate(device, true, (route, 0));
            let (code, name) = compute_unit_for_device(device);
            assert_eq!(attempts, [(route, code), (route, 0)]);
            assert_eq!(result.requested_compute_units, name);
            assert_eq!(result.loaded_compute_units, "CPU_ONLY");
            assert_eq!(result.failures.len(), 1);
            assert_eq!(result.failures[0].compute_units, Some(name));
            assert_eq!(
                result.failures[0].reason,
                format!("rejected {route:?}/{code}")
            );
        }
    }

    #[test]
    fn url_success_retains_both_memory_failures_in_order() {
        let memory = CoremlLoadRoute::InMemoryAsset;
        let url = CoremlLoadRoute::CompiledUrl;
        let (result, attempts) = simulate(DeviceType::Gpu, true, (url, 1));
        assert_eq!(attempts, [(memory, 1), (memory, 0), (url, 1)]);
        assert_eq!(result.route, url);
        assert_eq!(result.loaded_compute_units, "CPU_AND_GPU");
        assert_eq!(result.failures.len(), 2);
        assert_eq!(result.failures[0].compute_units, Some("CPU_AND_GPU"));
        assert_eq!(result.failures[1].compute_units, Some("CPU_ONLY"));
        assert!(
            result
                .failures
                .iter()
                .all(|failure| failure.route == memory)
        );
    }

    #[test]
    fn url_cpu_success_retains_all_three_earlier_failures() {
        let url = CoremlLoadRoute::CompiledUrl;
        let (result, attempts) = simulate(DeviceType::Gpu, true, (url, 0));
        assert_eq!(attempts.len(), 4);
        assert_eq!(result.failures.len(), 3);
        assert_eq!(result.failures[2].route, url);
        assert_eq!(result.loaded_compute_units, "CPU_ONLY");
    }

    #[test]
    fn direct_success_and_explicit_url_policy_do_not_invent_fallback() {
        for device in [DeviceType::Cpu, DeviceType::Gpu, DeviceType::Npu] {
            for memory in [false, true] {
                let route = if memory {
                    CoremlLoadRoute::InMemoryAsset
                } else {
                    CoremlLoadRoute::CompiledUrl
                };
                let (code, name) = compute_unit_for_device(device);
                let (result, attempts) = simulate(device, memory, (route, code));
                assert_eq!(attempts, [(route, code)]);
                assert_eq!(result.requested_compute_units, name);
                assert_eq!(result.loaded_compute_units, name);
                assert!(result.failures.is_empty());
            }
        }
    }

    #[test]
    fn preparation_error_survives_successful_url_load() {
        let mut trace = LoadTrace::new(DeviceType::Cpu);
        let result = trace
            .routes(true, |trace, route| {
                trace.prepare(route, || {
                    if route == CoremlLoadRoute::InMemoryAsset {
                        Err(GraphError::CoremlRuntimeFailed {
                            reason: "asset unavailable".into(),
                        })
                    } else {
                        Ok(())
                    }
                })?;
                let (_, name) = trace.policies(route, |_| Ok(()))?;
                Ok(trace.finish(route, name))
            })
            .unwrap();
        assert_eq!(result.failures.len(), 1);
        assert_eq!(result.failures[0].compute_units, None);
        assert!(result.failures[0].reason.contains("asset unavailable"));
    }

    #[test]
    fn all_failed_routes_remain_errors_without_duplicate_cpu_attempts() {
        let mut trace = LoadTrace::new(DeviceType::Cpu);
        let mut attempts = Vec::new();
        let error = trace
            .routes(true, |trace, route| {
                trace.policies::<()>(route, |code| {
                    attempts.push((route, code));
                    Err(format!("failed {route:?}"))
                })
            })
            .unwrap_err();
        assert_eq!(attempts.len(), 2);
        assert_eq!(trace.failures.len(), 2);
        assert!(error.to_string().contains("failed InMemoryAsset"));
        assert!(error.to_string().contains("failed CompiledUrl"));
    }
}
