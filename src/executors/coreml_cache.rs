//! Compiled-bundle cache of the `MLGraphBuilder::build` path.
//!
//! `MLModel.compileModel` is the slow step of a CoreML build on small devices (tens of seconds
//! for a language model on an A12 or A13). With `CoremlOptions::compiled_bundle_cache` set,
//! the `.mlmodelc` it produces is copied into `<dir>/<key>/bundle.mlmodelc` next to a
//! `manifest.json`, and the next build of the same graph loads that bundle with
//! `MLModel(contentsOf:configuration:)` instead of compiling. Under the Rust export compile
//! route the bundle kept is the exported one, under its own key. The directory entries come from
//! [`crate::backends::coreml_bundle_cache::BundleCacheEntry`]; this module computes the key,
//! loads a hit and publishes a miss.
//!
//! The cache is advisory: whatever goes wrong with it is logged at warn level and recorded in
//! [`CacheOutcome`], and the graph is compiled as without a cache.

use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use super::objc_bridge::{AnyObject, autoreleasepool, class, msg_send};

use super::load::{
    CacheOutcome, CoremlLoadRoute, compute_unit_for_device, resolve_compile_route_for_target,
};
use super::{
    CompiledCoremlModel, CoremlModelBacking, CoremlWeightStorage, LoadTrace, ReleaseOnDrop,
    compile_model, copy_dir_recursively, has_single_program_output_scope, model_aliases,
    nsurl_from_path, rustnn_coreml_load, shim_error_to_string,
};
use crate::backend_selection::DeviceType;
use crate::backends::coreml_bundle_cache::{BundleCacheEntry, BundleManifest};
use crate::error::GraphError;
use crate::mlcontextoptions::{CoremlCompileRoute, CoremlFloat16Precision};

/// SeaHash of the CoreML converter sources and the compile shim, written by `build.rs`.
const CONVERTER_SOURCE_HASH: &str =
    include_str!(concat!(env!("OUT_DIR"), "/coreml_source_hash.txt"));

/// Name of the bundle directory inside an entry; CoreML loads only `.mlmodelc` paths.
const BUNDLE_NAME: &str = "bundle.mlmodelc";

/// What the builder asks of the cache for one graph.
#[derive(Debug, Clone)]
pub(crate) struct BundleCacheRequest<'a> {
    /// The cache directory from `CoremlOptions::compiled_bundle_cache`.
    pub(crate) directory: &'a Path,
    /// `GraphInfo::hash_identifier` over operands, operations and every constant's bytes.
    /// The emitted MIL protobuf cannot serve as the key input: its map fields encode from
    /// `HashMap`s, so two conversions of one graph differ in byte order.
    pub(crate) graph_hash: String,
    /// The float16 lowering the program was emitted with, part of the key.
    pub(crate) float16_precision: CoremlFloat16Precision,
    /// The `(input, output)` pairs kept inside the model as states, part of the key: the
    /// same graph with other pairs is another program.
    pub(crate) carried_state: &'a [(String, String)],
}

/// The inputs of a cache key, named so the manifest can record them and a hit can verify
/// them (a 64-bit key alone would make a collision load another graph's bundle).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CacheKeyInputs {
    graph_hash: String,
    program_len: usize,
    weights_hash: Option<u64>,
    weights_len: usize,
    compute_units: &'static str,
    float16_precision: String,
    carried_state: String,
    route: String,
    crate_version: &'static str,
    converter_source_hash: &'static str,
    os_build: String,
}

/// The route as the key records it. An exported bundle is what the exporter wrote, so its
/// route carries the `mlmodelc-export` version; a dependency update then misses instead of
/// loading a bundle from the previous exporter.
fn keyed_route(route: &str) -> String {
    #[cfg(feature = "coreml-export")]
    if route == "rust-export" {
        return format!("{route} {}", mlmodelc_export::VERSION);
    }
    route.to_owned()
}

impl CacheKeyInputs {
    pub(crate) fn new(
        model_bytes: &[u8],
        weights_data: Option<&[u8]>,
        device_type: DeviceType,
        request: &BundleCacheRequest<'_>,
        route: &str,
    ) -> Self {
        Self::with_environment(
            model_bytes,
            weights_data,
            device_type,
            request,
            &keyed_route(route),
            env!("CARGO_PKG_VERSION"),
            CONVERTER_SOURCE_HASH,
            os_build_string(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_environment(
        model_bytes: &[u8],
        weights_data: Option<&[u8]>,
        device_type: DeviceType,
        request: &BundleCacheRequest<'_>,
        route: &str,
        crate_version: &'static str,
        converter_source_hash: &'static str,
        os_build: String,
    ) -> Self {
        Self {
            graph_hash: request.graph_hash.clone(),
            program_len: model_bytes.len(),
            weights_hash: weights_data.map(seahash::hash),
            weights_len: weights_data.map_or(0, <[u8]>::len),
            compute_units: compute_unit_for_device(device_type).1,
            float16_precision: format!("{:?}", request.float16_precision),
            carried_state: format!("{:?}", request.carried_state),
            route: route.to_owned(),
            crate_version,
            converter_source_hash,
            os_build,
        }
    }

    /// The inputs as `(name, value)` pairs, in hashing order; stored in the manifest.
    pub(crate) fn named(&self) -> Vec<(String, String)> {
        let text = |value: &dyn std::fmt::Display| value.to_string();
        vec![
            ("graph_hash".into(), self.graph_hash.clone()),
            ("program_len".into(), text(&self.program_len)),
            (
                "weights_hash".into(),
                self.weights_hash
                    .map_or_else(|| "none".to_owned(), |hash| format!("{hash:016x}")),
            ),
            ("weights_len".into(), text(&self.weights_len)),
            ("compute_units".into(), self.compute_units.to_owned()),
            ("float16_precision".into(), self.float16_precision.clone()),
            ("carried_state".into(), self.carried_state.clone()),
            ("route".into(), self.route.clone()),
            ("crate_version".into(), self.crate_version.to_owned()),
            (
                "converter_source_hash".into(),
                self.converter_source_hash.to_owned(),
            ),
            ("os_build".into(), self.os_build.clone()),
        ]
    }

    /// The entry key: SeaHash over the named inputs, as 16 hex digits.
    pub(crate) fn key(&self) -> String {
        use std::hash::Hasher;
        let mut hasher = seahash::SeaHasher::new();
        for (name, value) in self.named() {
            hasher.write(name.as_bytes());
            hasher.write_u8(b'=');
            hasher.write(value.as_bytes());
            hasher.write_u8(b'\n');
        }
        format!("{:016x}", hasher.finish())
    }

    fn manifest(&self) -> BundleManifest {
        BundleManifest {
            key_inputs: self.named(),
            crate_version: self.crate_version.to_owned(),
            created_unix_seconds: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_secs()),
            os_build: self.os_build.clone(),
            bundle_bytes: 0,
        }
    }
}

/// The operating system version and build from the kernel, for example `27.2 (25C56)`.
///
/// Both come from `sysctl` (`kern.osproductversion`, `kern.osversion`) rather than
/// `NSProcessInfo.operatingSystemVersionString`, which is a display string in the user's
/// language: a language change must not re-key every entry.
fn os_build_string() -> String {
    let version = sysctl_string(c"kern.osproductversion");
    let build = sysctl_string(c"kern.osversion");
    match (version, build) {
        (Some(version), Some(build)) => format!("{version} ({build})"),
        (Some(only), None) | (None, Some(only)) => only,
        (None, None) => std::env::consts::OS.to_owned(),
    }
}

/// A string-valued `sysctl` by name; `None` when the name is unknown or the value is empty.
fn sysctl_string(name: &std::ffi::CStr) -> Option<String> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }
    let mut buffer = [0u8; 64];
    let mut len = buffer.len();
    let status = unsafe {
        sysctlbyname(
            name.as_ptr(),
            buffer.as_mut_ptr().cast(),
            &mut len,
            ptr::null_mut(),
            0,
        )
    };
    if status != 0 {
        return None;
    }
    let value = std::ffi::CStr::from_bytes_until_nul(&buffer[..len.min(buffer.len())])
        .ok()?
        .to_str()
        .ok()?;
    (!value.is_empty()).then(|| value.to_owned())
}

/// [`compile_model`] with the compiled-bundle cache in front of the URL route.
///
/// Without a request, or for an in-memory load (which produces no bundle), this is
/// `compile_model` and the diagnostics report [`CacheOutcome::Disabled`]. Otherwise a
/// complete entry for the key is loaded (`Hit`); a missing or partial entry is compiled as
/// usual and its bundle published (`Miss`); an entry that cannot be read, fails to load or
/// belongs to another key is removed and rebuilt once, and a failed publish is reported, in
/// both cases as `Error` with the model compiled as without the cache.
///
/// The compile route names the key (`ResolvedCompileRoute::cached_route`): `native` for
/// Apple's compiler and `rust-export` for the exporter-only route, whose hits report
/// [`CoremlLoadRoute::RustExport`]. Under `Auto` a bundle the exporter wrote after a failed
/// native compile is not published (`Error`), so the native key never holds one.
pub(crate) fn compile_model_cached(
    model_bytes: Vec<u8>,
    weights_data: Option<Vec<u8>>,
    device_type: DeviceType,
    use_in_memory_asset: bool,
    constant_copy_program: bool,
    compile_route: CoremlCompileRoute,
    cache: Option<BundleCacheRequest<'_>>,
) -> Result<CompiledCoremlModel, GraphError> {
    let compile = |model_bytes, weights_data| {
        compile_model(
            model_bytes,
            weights_data,
            device_type,
            use_in_memory_asset,
            constant_copy_program,
            compile_route,
        )
    };
    let Some(request) = cache else {
        return compile(model_bytes, weights_data);
    };
    let Some((route, route_name)) = resolve_compile_route_for_target(compile_route)?
        .cached_route(use_in_memory_asset, constant_copy_program)
    else {
        return compile(model_bytes, weights_data);
    };
    let inputs = CacheKeyInputs::new(
        &model_bytes,
        weights_data.as_deref(),
        device_type,
        &request,
        route_name,
    );
    let key = inputs.key();
    let entry = match BundleCacheEntry::new(request.directory, &key, BUNDLE_NAME) {
        Ok(entry) => entry,
        Err(error) => {
            log::warn!("CoreML compiled-bundle cache is unusable: {error}");
            let mut model = compile(model_bytes, weights_data)?;
            model.diagnostics.cache = CacheOutcome::Error(format!("cache unusable: {error}"));
            return Ok(model);
        }
    };
    let weights_data = weights_data.map(Arc::new);
    let mut outcome = CacheOutcome::Miss;
    if entry.is_complete() {
        match load_entry(
            &entry,
            &inputs,
            &model_bytes,
            weights_data.as_ref(),
            device_type,
            route,
        ) {
            Ok(mut model) => {
                log::debug!(
                    "CoreML compiled-bundle cache hit: {}",
                    entry.dir().display()
                );
                model.diagnostics.cache = CacheOutcome::Hit;
                return Ok(model);
            }
            Err(error) => {
                log::warn!(
                    "cached CoreML bundle {} is unusable and is rebuilt: {error}",
                    entry.dir().display()
                );
                if let Err(remove_error) = entry.remove() {
                    log::warn!(
                        "could not remove cached CoreML bundle {}: {remove_error}",
                        entry.dir().display()
                    );
                }
                outcome = CacheOutcome::Error(format!("cached bundle rebuilt: {error}"));
            }
        }
    } else {
        log::debug!(
            "CoreML compiled-bundle cache miss: {}",
            entry.dir().display()
        );
    }
    // After a failed load the model that borrowed the weights is gone, so the Arc is unique.
    let weights_data = weights_data.map(|weights| {
        Arc::try_unwrap(weights).unwrap_or_else(|shared| shared.as_slice().to_vec())
    });
    let mut model = compile(model_bytes, weights_data)?;
    match &model.backing {
        CoremlModelBacking::OnDisk { .. } if model.diagnostics.route != route => {
            outcome = CacheOutcome::Error(format!(
                "the bundle came from the {:?} fallback and is not kept under the \
                 {route_name} key",
                model.diagnostics.route
            ));
        }
        CoremlModelBacking::OnDisk { compiled_dir, .. } => {
            let published = entry.publish(inputs.manifest(), |staged| {
                copy_dir_recursively(compiled_dir, staged)
            });
            if let Err(error) = published {
                log::warn!(
                    "could not publish CoreML compiled bundle to {}: {error}",
                    entry.dir().display()
                );
                outcome = CacheOutcome::Error(format!("publish failed: {error}"));
            }
        }
        _ => {
            outcome = CacheOutcome::Error("compiled model has no on-disk bundle".into());
        }
    }
    model.diagnostics.cache = outcome;
    Ok(model)
}

/// Load the bundle of a complete entry after checking that its manifest was written for the
/// same key inputs. The entry outlives the returned model. `route` is the route that wrote
/// the bundle, reported in the diagnostics.
fn load_entry(
    entry: &BundleCacheEntry,
    inputs: &CacheKeyInputs,
    model_bytes: &[u8],
    weights_data: Option<&Arc<Vec<u8>>>,
    device_type: DeviceType,
    route: CoremlLoadRoute,
) -> Result<CompiledCoremlModel, GraphError> {
    let manifest = entry
        .manifest()
        .map_err(|error| GraphError::CoremlRuntimeFailed {
            reason: format!("unreadable cache manifest: {error}"),
        })?;
    if manifest.key_inputs != inputs.named() {
        return Err(GraphError::CoremlRuntimeFailed {
            reason: "cache key collision: the manifest records other key inputs".into(),
        });
    }
    let bundle = entry.bundle();
    let mut trace = LoadTrace::new(device_type);
    autoreleasepool(|_| unsafe {
        // `fileURLWithPath:` returns an autoreleased URL; the pool releases it.
        let compiled_url = trace.prepare(route, || nsurl_from_path(&bundle))?;
        let (model, name) = trace.policies(route, |code| load_compiled_url(compiled_url, code))?;
        let weights = weights_data.map(|bytes| CoremlWeightStorage::Shared(Arc::clone(bytes)));
        let mut aliases = match model_aliases(model, weights.as_ref()) {
            Ok(aliases) => aliases,
            Err(error) => {
                let _: () = msg_send![model, release];
                return Err(error);
            }
        };
        aliases.compact_constant_storage();
        Ok(CompiledCoremlModel {
            model,
            compute_unit: name,
            diagnostics: trace.finish(route, name),
            aliases: Box::new(aliases),
            has_single_program_output_scope: has_single_program_output_scope(model_bytes),
            backing: CoremlModelBacking::Persistent,
        })
    })
}

/// `MLModel(contentsOf:configuration:)` through the exception shim; the returned model is
/// owned (+1) by the caller.
unsafe fn load_compiled_url(
    compiled_url: *mut AnyObject,
    code: i64,
) -> Result<*mut AnyObject, String> {
    let config: *mut AnyObject = unsafe { msg_send![class!(MLModelConfiguration), new] };
    let _config_guard = ReleaseOnDrop(config);
    let () = unsafe { msg_send![config, setComputeUnits: code as isize] };
    let mut model: *mut AnyObject = ptr::null_mut();
    let mut error = [0u8; 1024];
    let status = unsafe {
        rustnn_coreml_load(
            compiled_url,
            config,
            &mut model,
            error.as_mut_ptr().cast(),
            error.len(),
        )
    };
    if status != 0 || model.is_null() {
        return Err(format!(
            "MLModel load failed: {}",
            shim_error_to_string(&error)
        ));
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request and the route name of its key.
    type Keyed<'a> = (BundleCacheRequest<'a>, &'a str);

    fn request<'a>(directory: &'a Path, route: &'a str) -> Keyed<'a> {
        let request = BundleCacheRequest {
            directory,
            graph_hash: "graph-1".to_owned(),
            float16_precision: CoremlFloat16Precision::Native,
            carried_state: &[],
        };
        (request, route)
    }

    fn inputs(
        program: &[u8],
        weights: Option<&[u8]>,
        device: DeviceType,
        (request, route): &Keyed<'_>,
        crate_version: &'static str,
        converter_hash: &'static str,
        os_build: &str,
    ) -> CacheKeyInputs {
        CacheKeyInputs::with_environment(
            program,
            weights,
            device,
            request,
            route,
            crate_version,
            converter_hash,
            os_build.to_owned(),
        )
    }

    #[test]
    fn the_same_inputs_give_the_same_key() {
        let dir = Path::new("/cache");
        let a = inputs(
            b"program",
            Some(b"weights"),
            DeviceType::Cpu,
            &request(dir, "native"),
            "1.0.0",
            "abc",
            "Build 1",
        );
        let b = inputs(
            b"program",
            Some(b"weights"),
            DeviceType::Cpu,
            &request(Path::new("/elsewhere"), "native"),
            "1.0.0",
            "abc",
            "Build 1",
        );
        assert_eq!(a, b, "the directory is not part of the key");
        assert_eq!(a.key(), b.key());
        assert_eq!(a.key().len(), 16);
        crate::backends::coreml_bundle_cache::validate_cache_key(&a.key()).unwrap();
        assert_eq!(a.named(), a.manifest().key_inputs);
    }

    #[test]
    fn exported_bundles_are_keyed_by_the_exporter_version() {
        assert_eq!(keyed_route("native"), "native");
        let exported = keyed_route("rust-export");
        #[cfg(feature = "coreml-export")]
        assert_eq!(
            exported,
            format!("rust-export {}", mlmodelc_export::VERSION)
        );
        #[cfg(not(feature = "coreml-export"))]
        assert_eq!(exported, "rust-export");
    }

    #[test]
    fn every_input_changes_the_key() {
        let dir = Path::new("/cache");
        let baseline = inputs(
            b"program",
            Some(b"weights"),
            DeviceType::Cpu,
            &request(dir, "native"),
            "1.0.0",
            "abc",
            "Build 1",
        );
        let mut exact = request(dir, "native");
        exact.0.float16_precision = CoremlFloat16Precision::Exact;
        let mut other_graph = request(dir, "native");
        other_graph.0.graph_hash = "graph-2".to_owned();
        let pairs = [("state_0".to_owned(), "next_state_0".to_owned())];
        let mut stateful = request(dir, "native");
        stateful.0.carried_state = &pairs;
        let variants = [
            (
                "carried state",
                inputs(
                    b"program",
                    Some(b"weights"),
                    DeviceType::Cpu,
                    &stateful,
                    "1.0.0",
                    "abc",
                    "Build 1",
                ),
            ),
            (
                "graph hash",
                inputs(
                    b"program",
                    Some(b"weights"),
                    DeviceType::Cpu,
                    &other_graph,
                    "1.0.0",
                    "abc",
                    "Build 1",
                ),
            ),
            (
                "program length",
                inputs(
                    b"programs",
                    Some(b"weights"),
                    DeviceType::Cpu,
                    &request(dir, "native"),
                    "1.0.0",
                    "abc",
                    "Build 1",
                ),
            ),
            (
                "weights bytes",
                inputs(
                    b"program",
                    Some(b"weightz"),
                    DeviceType::Cpu,
                    &request(dir, "native"),
                    "1.0.0",
                    "abc",
                    "Build 1",
                ),
            ),
            (
                "no weights",
                inputs(
                    b"program",
                    None,
                    DeviceType::Cpu,
                    &request(dir, "native"),
                    "1.0.0",
                    "abc",
                    "Build 1",
                ),
            ),
            (
                "compute units",
                inputs(
                    b"program",
                    Some(b"weights"),
                    DeviceType::Gpu,
                    &request(dir, "native"),
                    "1.0.0",
                    "abc",
                    "Build 1",
                ),
            ),
            (
                "float16 precision",
                inputs(
                    b"program",
                    Some(b"weights"),
                    DeviceType::Cpu,
                    &exact,
                    "1.0.0",
                    "abc",
                    "Build 1",
                ),
            ),
            (
                "route",
                inputs(
                    b"program",
                    Some(b"weights"),
                    DeviceType::Cpu,
                    &request(dir, "rust-export"),
                    "1.0.0",
                    "abc",
                    "Build 1",
                ),
            ),
            (
                "crate version",
                inputs(
                    b"program",
                    Some(b"weights"),
                    DeviceType::Cpu,
                    &request(dir, "native"),
                    "1.0.1",
                    "abc",
                    "Build 1",
                ),
            ),
            (
                "converter source hash",
                inputs(
                    b"program",
                    Some(b"weights"),
                    DeviceType::Cpu,
                    &request(dir, "native"),
                    "1.0.0",
                    "abd",
                    "Build 1",
                ),
            ),
            (
                "OS build",
                inputs(
                    b"program",
                    Some(b"weights"),
                    DeviceType::Cpu,
                    &request(dir, "native"),
                    "1.0.0",
                    "abc",
                    "Build 2",
                ),
            ),
        ];
        let mut keys = vec![baseline.key()];
        for (what, variant) in &variants {
            let key = variant.key();
            assert_ne!(key, baseline.key(), "{what} must change the key");
            assert_ne!(
                variant.named(),
                baseline.named(),
                "{what} is in the manifest"
            );
            keys.push(key);
        }
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), variants.len() + 1, "all variants are distinct");
    }

    #[test]
    fn the_embedded_environment_is_present() {
        assert_eq!(CONVERTER_SOURCE_HASH.len(), 16, "{CONVERTER_SOURCE_HASH:?}");
        // `27.2 (25C56)`: a numeric version and the build, neither a localized string.
        let os_build = os_build_string();
        let (version, build) = os_build.split_once(" (").expect(&os_build);
        assert!(
            version.split('.').all(|part| part.parse::<u32>().is_ok()),
            "{os_build}"
        );
        assert!(
            build.ends_with(')') && build.len() > 1 && build.is_ascii(),
            "{os_build}"
        );
        let inputs = CacheKeyInputs::new(
            b"program",
            None,
            DeviceType::Cpu,
            &request(Path::new("/cache"), "native").0,
            "native",
        );
        assert_eq!(inputs.crate_version, env!("CARGO_PKG_VERSION"));
        assert_eq!(inputs.converter_source_hash, CONVERTER_SOURCE_HASH);
    }
}
