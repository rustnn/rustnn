//! AMD MIGraphX backend (`migraphx-runtime`): the ONNX the [`OnnxConverter`] emits, compiled by
//! MIGraphX for a ROCm GPU.
//!
//! MIGraphX is reached through its C API (`libmigraphx_c.so`) and GPU memory through HIP
//! (`libamdhip64.so`). Both are loaded when the first context is created, so building rustnn
//! needs neither MIGraphX nor ROCm. `MIGRAPHX_DYLIB_PATH` names the MIGraphX library; without
//! it, and for HIP, the loader's search path is used.
//!
//! Tensors live in GPU memory and are bound to the program in place, so `dispatch` copies
//! nothing. Only `write_tensor` and `read_tensor` cross between host and device.
//!
//! With `MigraphxOptions::program_caching`, compiled programs are kept in the on-disk
//! [`ArtifactCache`] and a later build of the same graph loads one instead of compiling.

use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt;
use std::sync::{LazyLock, OnceLock};

use prost::Message;

use crate::GraphInfo;
use crate::ONNX_EXTERNAL_WEIGHTS_FILENAME;
use crate::backend_selection::{Backend, BackendDevice};
use crate::backends::caching::{ArtifactCache, CacheResult, PersistentCache};
use crate::backends::tensors::{TensorBuffer, Tensors, tensor_byte_len};
use crate::converters::{GraphConverter, OnnxConverter};
use crate::error::{Error, Result};
use crate::graph::WeightsToHash;
use crate::mlcontext::{
    ListDevices, MLBackendBuilder, MLBackendContext, MLBackendGraph, MLGraph, MLNamedTensors,
    MLTensor, MLTensorDescriptor, MigraphxOptions,
};

/// Path of `libmigraphx_c.so`; without it the loader's search path is used.
pub const MIGRAPHX_DYLIB_PATH_ENV_VAR: &str = "MIGRAPHX_DYLIB_PATH";

/// Opaque handles of the MIGraphX C API.
type Handle = *mut c_void;

/// `migraphx_status` and `hipError_t`; zero is success.
type Status = i32;

type Failure = Box<dyn std::error::Error + Send + Sync>;

/// Declares a struct of C functions and loads them from the first library that opens.
macro_rules! dynamic_api {
    (
        $(#[$doc:meta])*
        $api:ident, $prefix:literal, $libraries:expr;
        $($name:ident: fn($($argument:ty),*);)*
    ) => {
        $(#[$doc])*
        #[allow(non_snake_case)]
        struct $api {
            $($name: unsafe extern "C" fn($($argument),*) -> Status,)*
            // Keeps the function pointers valid.
            _library: libloading::Library,
        }

        impl $api {
            fn load() -> std::result::Result<Self, String> {
                let libraries: Vec<std::ffi::OsString> = $libraries;
                let mut failures = Vec::new();
                for path in &libraries {
                    match unsafe { libloading::Library::new(path) } {
                        Ok(library) => {
                            return Ok(Self {
                                $($name: unsafe {
                                    *library
                                        .get(concat!($prefix, stringify!($name), "\0").as_bytes())
                                        .map_err(|e| format!("{}: {e}", path.display()))?
                                },)*
                                _library: library,
                            });
                        }
                        Err(error) => failures.push(format!("{}: {error}", path.display())),
                    }
                }
                Err(failures.join("; "))
            }

            /// The loaded library, or why it could not be loaded.
            fn get() -> std::result::Result<&'static Self, String> {
                static API: OnceLock<std::result::Result<$api, String>> = OnceLock::new();
                API.get_or_init(Self::load).as_ref().map_err(String::clone)
            }
        }
    };
}

dynamic_api! {
    /// The functions of `migraphx/migraphx.h` this backend calls.
    Migraphx, "migraphx_",
    vec![std::env::var_os(MIGRAPHX_DYLIB_PATH_ENV_VAR).unwrap_or_else(|| "libmigraphx_c.so".into())];
    shape_bytes: fn(*mut usize, Handle);
    argument_create: fn(*mut Handle, Handle, *mut c_void);
    argument_destroy: fn(Handle);
    argument_buffer: fn(*mut *mut c_char, Handle);
    target_create: fn(*mut Handle, *const c_char);
    target_destroy: fn(Handle);
    program_parameter_shapes_destroy: fn(Handle);
    program_parameter_shapes_size: fn(*mut usize, Handle);
    program_parameter_shapes_get: fn(*mut Handle, Handle, *const c_char);
    program_parameter_shapes_names: fn(*mut *const c_char, Handle);
    program_parameters_create: fn(*mut Handle);
    program_parameters_add: fn(Handle, *const c_char, Handle);
    program_parameters_destroy: fn(Handle);
    arguments_size: fn(*mut usize, Handle);
    arguments_get: fn(*mut Handle, Handle, usize);
    arguments_destroy: fn(Handle);
    program_destroy: fn(Handle);
    program_compile: fn(Handle, Handle, Handle);
    program_get_parameter_shapes: fn(*mut Handle, Handle);
    program_run: fn(*mut Handle, Handle, Handle);
    onnx_options_create: fn(*mut Handle);
    onnx_options_set_external_data_path: fn(Handle, *const c_char);
    onnx_options_destroy: fn(Handle);
    compile_options_create: fn(*mut Handle);
    compile_options_set_offload_copy: fn(Handle, bool);
    compile_options_destroy: fn(Handle);
    parse_onnx_buffer: fn(*mut Handle, *const c_void, usize, Handle);
    file_options_create: fn(*mut Handle);
    file_options_destroy: fn(Handle);
    save: fn(Handle, *const c_char, Handle);
    load: fn(*mut Handle, *const c_char, Handle);
}

dynamic_api! {
    /// The HIP functions for device memory. MIGraphX has already loaded this library.
    Hip, "hip",
    vec!["libamdhip64.so".into(), "libamdhip64.so.7".into(), "libamdhip64.so.6".into()];
    Malloc: fn(*mut *mut c_void, usize);
    Free: fn(*mut c_void);
    Memcpy: fn(*mut c_void, *const c_void, usize, i32);
    Memset: fn(*mut c_void, i32, usize);
    DeviceSynchronize: fn();
}

const HIP_HOST_TO_DEVICE: i32 = 1;
const HIP_DEVICE_TO_HOST: i32 = 2;
/// `hipMemcpyDefault`: the runtime works out where each side lives.
const HIP_ANY_TO_ANY: i32 = 4;

fn hip(what: &str, status: Status) -> std::result::Result<(), Failure> {
    match status {
        0 => Ok(()),
        _ => Err(format!("{what}: HIP error {status}").into()),
    }
}

/// A block of GPU memory.
#[derive(Debug)]
struct DeviceBuffer {
    pointer: *mut c_void,
    bytes: usize,
}

// The pointer is a device address, valid from any thread.
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if let Ok(api) = Hip::get() {
            unsafe { (api.Free)(self.pointer) };
        }
    }
}

impl TensorBuffer for DeviceBuffer {
    fn zeroed(bytes: usize) -> std::result::Result<Self, Failure> {
        let api = Hip::get()?;
        let mut pointer = std::ptr::null_mut();
        hip("hipMalloc", unsafe { (api.Malloc)(&mut pointer, bytes) })?;
        let buffer = Self { pointer, bytes };
        hip("hipMemset", unsafe { (api.Memset)(pointer, 0, bytes) })?;
        // `hipMemset` only queues the fill, on HIP's default stream. MIGraphX runs its
        // kernels on a stream of its own, so without this wait the fill could land after a
        // program had written the tensor and leave zeros in a fresh output.
        hip("hipDeviceSynchronize", unsafe { (api.DeviceSynchronize)() })?;
        Ok(buffer)
    }

    fn len(&self) -> usize {
        self.bytes
    }

    fn grow(&mut self, bytes: usize) -> std::result::Result<(), Failure> {
        let grown = Self::zeroed(bytes)?;
        hip("hipMemcpy", unsafe {
            (Hip::get()?.Memcpy)(grown.pointer, self.pointer, self.bytes, HIP_ANY_TO_ANY)
        })?;
        *self = grown;
        Ok(())
    }

    fn read(&self, out: &mut [u8]) -> std::result::Result<(), Failure> {
        hip("hipMemcpy", unsafe {
            (Hip::get()?.Memcpy)(
                out.as_mut_ptr().cast(),
                self.pointer,
                out.len(),
                HIP_DEVICE_TO_HOST,
            )
        })
    }

    fn write(&mut self, data: &[u8]) -> std::result::Result<(), Failure> {
        hip("hipMemcpy", unsafe {
            (Hip::get()?.Memcpy)(
                self.pointer,
                data.as_ptr().cast(),
                data.len(),
                HIP_HOST_TO_DEVICE,
            )
        })
    }
}

/// A MIGraphX object that is destroyed when dropped.
struct Owned {
    handle: Handle,
    destroy: unsafe extern "C" fn(Handle) -> Status,
}

impl Owned {
    /// Runs `create`, which stores a new object in its argument.
    fn new(
        what: &str,
        destroy: unsafe extern "C" fn(Handle) -> Status,
        create: impl FnOnce(*mut Handle) -> Status,
    ) -> std::result::Result<Self, Failure> {
        let mut handle = std::ptr::null_mut();
        check(what, create(&mut handle))?;
        Ok(Self { handle, destroy })
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.handle) };
    }
}

/// MIGraphX reports the cause on stderr; the status only tells the class of failure.
fn check(what: &str, status: Status) -> std::result::Result<(), Failure> {
    match status {
        0 => Ok(()),
        1 => Err(format!("{what}: MIGraphX rejected a parameter").into()),
        3 => Err(format!("{what}: MIGraphX has no such target").into()),
        _ => Err(format!("{what}: MIGraphX failed (status {status}, cause on stderr)").into()),
    }
}

/// What a program parameter is bound to.
enum Binding {
    /// The graph input of the parameter's name.
    Input,
    /// The buffer the graph output of this index is written to.
    Output(usize),
}

/// One parameter of a compiled program: its name for the C API, the program's own shape
/// object for it (owned by the parameter shapes) and that shape's size.
struct Parameter {
    name: CString,
    shape: Handle,
    bytes: usize,
    binding: Binding,
}

/// A compiled program with what `dispatch` needs to bind it.
pub(crate) struct MigraphxGraph {
    program: Owned,
    parameters: Vec<Parameter>,
    /// Graph output names in the order of the program's results.
    outputs: Vec<String>,
    // The shapes in `parameters` point into this.
    _parameter_shapes: Owned,
}

// The handles are only used through `&mut MigraphxGraph`, and MIGraphX programs are not tied
// to the thread that created them.
unsafe impl Send for MigraphxGraph {}
unsafe impl Sync for MigraphxGraph {}

impl fmt::Debug for MigraphxGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MigraphxGraph")
            .field("parameters", &self.parameters.len())
            .field("outputs", &self.outputs)
            .finish()
    }
}

/// Compiled programs by graph.
static PROGRAM_CACHE: LazyLock<CacheResult<ArtifactCache>> =
    LazyLock::new(|| ArtifactCache::new("migraphx"));

/// A change to the converter or to this file invalidates every cached program.
const SOURCE_HASH: &str = include_str!(concat!(env!("OUT_DIR"), "/migraphx_source_hash.txt"));

/// The cache key of a graph. A compiled program contains the constants, so they are all
/// part of it, and so is the MIGraphX library the program was compiled by.
fn cache_key(graph_info: &GraphInfo) -> String {
    let library = std::env::var_os(MIGRAPHX_DYLIB_PATH_ENV_VAR).map(|path| {
        let stamp = std::fs::metadata(&path)
            .ok()
            .map(|m| (m.len(), m.modified().ok()));
        format!("{}:{stamp:?}", path.display())
    });
    let mut hasher = seahash::SeaHasher::new();
    std::hash::Hash::hash(&library, &mut hasher);
    let library = std::hash::Hasher::finish(&hasher);
    graph_info.hash_identifier(
        &format!("migraphx_{SOURCE_HASH}_{library:016x}"),
        WeightsToHash::All,
    )
}

/// A cache entry: the graph output names, one per line, an empty line, then the program as
/// `migraphx_save` writes it.
fn cache_entry(outputs: &[String], program: &[u8]) -> Vec<u8> {
    let mut entry = Vec::with_capacity(program.len() + 64 * outputs.len());
    for name in outputs {
        entry.extend_from_slice(name.as_bytes());
        entry.push(b'\n');
    }
    entry.push(b'\n');
    entry.extend_from_slice(program);
    entry
}

fn split_cache_entry(entry: &[u8]) -> Option<(Vec<String>, &[u8])> {
    let mut outputs = Vec::new();
    let mut rest = entry;
    loop {
        let end = rest.iter().position(|&byte| byte == b'\n')?;
        let (name, after) = (&rest[..end], &rest[end + 1..]);
        if name.is_empty() {
            return Some((outputs, after));
        }
        outputs.push(String::from_utf8(name.to_vec()).ok()?);
        rest = after;
    }
}

impl MigraphxGraph {
    fn build(graph_info: &GraphInfo, caching: bool) -> std::result::Result<Self, Failure> {
        let cache = PROGRAM_CACHE.as_ref().ok().filter(|_| caching);
        let key = cache.map(|_| cache_key(graph_info));
        if let (Some(cache), Some(key)) = (cache, &key)
            && let Ok(entry) = cache.get(key)
        {
            // An entry MIGraphX no longer accepts is compiled again and replaced.
            match Self::load(&entry) {
                Ok(graph) => return Ok(graph),
                Err(error) => log::debug!("cached MIGraphX program {key} not used: {error}"),
            }
        }
        let (program, outputs) = Self::compile(graph_info)?;
        if let (Some(cache), Some(key)) = (cache, &key) {
            let stored = Self::save(&program)
                .and_then(|bytes| Ok(cache.set(key, &cache_entry(&outputs, &bytes))?));
            if let Err(error) = stored {
                log::warn!("MIGraphX program {key} not cached: {error}");
            }
        }
        Self::bind(program, outputs)
    }

    /// Parses the converted ONNX and compiles it for the GPU. Returns the program and the
    /// graph output names in the order of its results.
    fn compile(graph_info: &GraphInfo) -> std::result::Result<(Owned, Vec<String>), Failure> {
        let api = Migraphx::get()?;
        let converted = OnnxConverter.convert(graph_info)?;
        // The program returns its results in the order the ONNX graph declares its outputs.
        let model = crate::protos::onnx::ModelProto::decode(converted.data.as_slice())?;
        let outputs: Vec<String> = model
            .graph
            .map(|graph| graph.output.into_iter().map(|output| output.name).collect())
            .unwrap_or_default();

        // Large constants are external data, which MIGraphX reads from a directory.
        let weights_directory = tempfile::tempdir()?;
        let options = Owned::new("onnx options", api.onnx_options_destroy, |out| unsafe {
            (api.onnx_options_create)(out)
        })?;
        if let Some(weights) = &converted.weights_data {
            std::fs::write(
                weights_directory
                    .path()
                    .join(ONNX_EXTERNAL_WEIGHTS_FILENAME),
                weights,
            )?;
            let path = CString::new(weights_directory.path().as_os_str().as_encoded_bytes())?;
            check("external data path", unsafe {
                (api.onnx_options_set_external_data_path)(options.handle, path.as_ptr())
            })?;
        }
        let program = Owned::new("parse ONNX", api.program_destroy, |out| unsafe {
            (api.parse_onnx_buffer)(
                out,
                converted.data.as_ptr().cast(),
                converted.data.len(),
                options.handle,
            )
        })?;

        // Without `offload_copy` the program takes device pointers, and one parameter per
        // result to write it to.
        let target = Owned::new("gpu target", api.target_destroy, |out| unsafe {
            (api.target_create)(out, c"gpu".as_ptr())
        })?;
        let compile = Owned::new(
            "compile options",
            api.compile_options_destroy,
            |out| unsafe { (api.compile_options_create)(out) },
        )?;
        check("offload copy", unsafe {
            (api.compile_options_set_offload_copy)(compile.handle, false)
        })?;
        check("compile", unsafe {
            (api.program_compile)(program.handle, target.handle, compile.handle)
        })?;
        Ok((program, outputs))
    }

    /// The bytes `migraphx_save` writes for a compiled program.
    fn save(program: &Owned) -> std::result::Result<Vec<u8>, Failure> {
        let api = Migraphx::get()?;
        let file = tempfile::NamedTempFile::new()?;
        let path = CString::new(file.path().as_os_str().as_encoded_bytes())?;
        let options = Owned::new("file options", api.file_options_destroy, |out| unsafe {
            (api.file_options_create)(out)
        })?;
        check("save", unsafe {
            (api.save)(program.handle, path.as_ptr(), options.handle)
        })?;
        Ok(std::fs::read(file.path())?)
    }

    /// A graph from a cache entry.
    fn load(entry: &[u8]) -> std::result::Result<Self, Failure> {
        let api = Migraphx::get()?;
        let (outputs, program) = split_cache_entry(entry).ok_or("malformed cache entry")?;
        let file = tempfile::NamedTempFile::new()?;
        std::fs::write(file.path(), program)?;
        let path = CString::new(file.path().as_os_str().as_encoded_bytes())?;
        let options = Owned::new("file options", api.file_options_destroy, |out| unsafe {
            (api.file_options_create)(out)
        })?;
        let program = Owned::new("load", api.program_destroy, |out| unsafe {
            (api.load)(out, path.as_ptr(), options.handle)
        })?;
        Self::bind(program, outputs)
    }

    /// Reads the parameters of a compiled program.
    fn bind(program: Owned, outputs: Vec<String>) -> std::result::Result<Self, Failure> {
        let api = Migraphx::get()?;
        let shapes = Owned::new(
            "parameter shapes",
            api.program_parameter_shapes_destroy,
            |out| unsafe { (api.program_get_parameter_shapes)(out, program.handle) },
        )?;
        let mut count = 0;
        check("parameter count", unsafe {
            (api.program_parameter_shapes_size)(&mut count, shapes.handle)
        })?;
        let mut names = vec![std::ptr::null(); count];
        check("parameter names", unsafe {
            (api.program_parameter_shapes_names)(names.as_mut_ptr(), shapes.handle)
        })?;
        let mut parameters = Vec::with_capacity(count);
        for name in names {
            let name = unsafe { CStr::from_ptr(name) }.to_owned();
            let (mut shape, mut bytes) = (std::ptr::null_mut(), 0);
            check("parameter shape", unsafe {
                (api.program_parameter_shapes_get)(&mut shape, shapes.handle, name.as_ptr())
            })?;
            check("parameter size", unsafe {
                (api.shape_bytes)(&mut bytes, shape)
            })?;
            let binding = match output_parameter_index(&name.to_string_lossy()) {
                Some(index) if index < outputs.len() => Binding::Output(index),
                Some(index) => return Err(format!("no graph output {index}").into()),
                None => Binding::Input,
            };
            parameters.push(Parameter {
                name,
                shape,
                bytes,
                binding,
            });
        }
        Ok(Self {
            program,
            parameters,
            outputs,
            _parameter_shapes: shapes,
        })
    }

    fn run(
        &self,
        tensors: &Tensors<DeviceBuffer>,
        inputs: &MLNamedTensors,
        outputs: &MLNamedTensors,
    ) -> std::result::Result<(), Failure> {
        let api = Migraphx::get()?;
        let bound = Owned::new("parameters", api.program_parameters_destroy, |out| unsafe {
            (api.program_parameters_create)(out)
        })?;
        let mut arguments = Vec::with_capacity(self.parameters.len());
        for parameter in &self.parameters {
            // `MLContext::dispatch` has checked that every graph input and output is bound.
            let (kind, name) = match parameter.binding {
                Binding::Input => (inputs, parameter.name.to_string_lossy()),
                Binding::Output(index) => (outputs, self.outputs[index].as_str().into()),
            };
            let tensor = kind
                .get(name.as_ref())
                .ok_or_else(|| format!("no tensor is bound to '{name}'"))?;
            let logical = tensor_byte_len(tensor.descriptor())?;
            if logical != parameter.bytes {
                return Err(format!(
                    "tensor for '{name}' is {logical} bytes, the compiled program uses {}",
                    parameter.bytes
                )
                .into());
            }
            let pointer = tensors.buffer(tensor).pointer;
            let argument = Owned::new("argument", api.argument_destroy, |out| unsafe {
                (api.argument_create)(out, parameter.shape, pointer)
            })?;
            check("bind parameter", unsafe {
                (api.program_parameters_add)(bound.handle, parameter.name.as_ptr(), argument.handle)
            })?;
            arguments.push(argument);
        }

        let results = Owned::new("run", api.arguments_destroy, |out| unsafe {
            (api.program_run)(out, self.program.handle, bound.handle)
        })?;
        // The program queues its kernels; without `offload_copy` nothing waits for them.
        hip("hipDeviceSynchronize", unsafe {
            (Hip::get()?.DeviceSynchronize)()
        })?;
        let mut count = 0;
        check("result count", unsafe {
            (api.arguments_size)(&mut count, results.handle)
        })?;
        if count != self.outputs.len() {
            return Err(format!(
                "the program returned {count} results for {} graph outputs",
                self.outputs.len()
            )
            .into());
        }
        // A result that is an input or a constant is returned where it already is, not in
        // the tensor bound to it; copy those.
        for (index, name) in self.outputs.iter().enumerate() {
            let tensor = outputs
                .get(name.as_str())
                .ok_or_else(|| format!("no tensor is bound to '{name}'"))?;
            let (mut result, mut data) = (std::ptr::null_mut(), std::ptr::null_mut());
            check("result", unsafe {
                (api.arguments_get)(&mut result, results.handle, index)
            })?;
            check("result data", unsafe {
                (api.argument_buffer)(&mut data, result)
            })?;
            let destination = tensors.buffer(tensor).pointer;
            if data.cast::<c_void>() != destination {
                let bytes = tensor_byte_len(tensor.descriptor())?;
                hip("hipMemcpy", unsafe {
                    (Hip::get()?.Memcpy)(destination, data.cast(), bytes, HIP_ANY_TO_ANY)
                })?;
            }
        }
        Ok(())
    }
}

/// The result index of an output parameter: `main:#output_3` up to MIGraphX 2.14,
/// `main:#output_:00003` in 2.19.
fn output_parameter_index(name: &str) -> Option<usize> {
    let index = name.rsplit_once("#output_")?.1;
    index.trim_start_matches(':').parse().ok()
}

/// A context on the ROCm GPU MIGraphX selects.
#[derive(Debug)]
pub(crate) struct MigraphxContext {
    tensors: Tensors<DeviceBuffer>,
    options: MigraphxOptions,
}

impl MigraphxContext {
    pub(crate) fn new(options: &MigraphxOptions) -> Result<Self> {
        Migraphx::get()
            .and(Hip::get().map(|_| ()))
            .map_err(|e| Error::ContextCreationError { source: e.into() })?;
        Ok(Self {
            tensors: Tensors::default(),
            options: options.clone(),
        })
    }
}

impl ListDevices for MigraphxContext {
    /// One GPU device when the library loads and has a GPU target.
    fn list_devices() -> Vec<BackendDevice> {
        Self::try_list_devices().unwrap_or_default()
    }

    fn try_list_devices() -> Result<Vec<BackendDevice>> {
        let probe = || -> std::result::Result<Owned, Failure> {
            let api = Migraphx::get()?;
            Owned::new("gpu target", api.target_destroy, |out| unsafe {
                (api.target_create)(out, c"gpu".as_ptr())
            })
        };
        probe().map_err(|source| Error::ContextCreationError { source })?;
        Ok(vec![BackendDevice::Migraphx])
    }
}

#[derive(Debug)]
struct MigraphxBuilder {
    program_caching: bool,
}

impl<'context, 'builder> MLBackendBuilder<'context, 'builder> for MigraphxBuilder {
    fn build(&mut self, graph_info: GraphInfo) -> Result<MLGraph<'context>> {
        for operand in &graph_info.operands {
            if matches!(
                operand.descriptor.data_type,
                crate::graph::DataType::Bfloat16 | crate::graph::DataType::Float8e4m3
            ) {
                return Err(crate::GraphError::UnsupportedDataType {
                    data_type: operand.descriptor.data_type,
                    backend: Backend::Migraphx,
                }
                .into());
            }
        }
        // MIGraphX compiles for static shapes and binds an unbound symbolic dimension to 1.
        // Such a program would reject every tensor of another size at dispatch.
        if let Some(name) = graph_info.operands.iter().find_map(|operand| {
            operand
                .descriptor
                .shape
                .iter()
                .find_map(|dimension| match dimension {
                    crate::graph::Dimension::Dynamic(dynamic) => Some(dynamic.name.clone()),
                    crate::graph::Dimension::Static(_) => None,
                })
        }) {
            return Err(Error::GraphBuildError {
                source: format!(
                    "MIGraphX compiles for static shapes, and the graph has the dynamic \
                     dimension `{name}`"
                )
                .into(),
            });
        }
        let graph = MigraphxGraph::build(&graph_info, self.program_caching)
            .map_err(|source| Error::GraphBuildError { source })?;
        MLGraph::new(MLBackendGraph::MigraphxProgram(graph), &graph_info)
    }
}

impl<'context> MLBackendContext<'context> for MigraphxContext {
    fn accelerated(&self) -> bool {
        true
    }

    fn create_builder<'builder>(
        &mut self,
    ) -> Result<Box<dyn MLBackendBuilder<'context, 'builder> + 'builder>>
    where
        'context: 'builder,
    {
        Ok(Box::new(MigraphxBuilder {
            program_caching: self.options.program_caching,
        }))
    }

    fn create_tensor(&mut self, descriptor: &MLTensorDescriptor) -> Result<MLTensor> {
        self.tensors.create(descriptor)
    }

    fn create_constant_tensor(
        &mut self,
        descriptor: &MLTensorDescriptor,
        input_data: &[u8],
    ) -> Result<MLTensor> {
        self.tensors.create_constant(descriptor, input_data)
    }

    fn read_tensor(&mut self, tensor: &MLTensor, array: &mut [u8]) -> Result<()> {
        self.tensors.read(tensor, array)
    }

    fn write_tensor(&mut self, tensor: &MLTensor, array: &[u8]) -> Result<()> {
        self.tensors.write(tensor, array)
    }

    fn dispatch(
        &mut self,
        graph: &mut MLGraph,
        inputs: &MLNamedTensors,
        outputs: &MLNamedTensors,
    ) -> Result<()> {
        let MLBackendGraph::MigraphxProgram(program) = &mut graph.backend else {
            return Err(Error::GraphDispatchError {
                source: "MLGraph is not a MIGraphX program".into(),
            });
        };
        program
            .run(&self.tensors, inputs, outputs)
            .map_err(|source| Error::GraphDispatchError { source })
    }

    fn rustnn_resize_tensor(&mut self, tensor: &mut MLTensor, new_shape: &[u64]) -> Result<()> {
        self.tensors.resize(tensor, new_shape)
    }

    fn rustnn_set_tensor_capacity(
        &mut self,
        tensor: &mut MLTensor,
        max_shape: &[u64],
    ) -> Result<()> {
        self.tensors.set_capacity(tensor, max_shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_parameters_are_recognized_in_both_spellings() {
        assert_eq!(output_parameter_index("main:#output_3"), Some(3));
        assert_eq!(output_parameter_index("main:#output_:00022"), Some(22));
        assert_eq!(output_parameter_index("#output_0"), Some(0));
        assert_eq!(output_parameter_index("output_3"), None);
        assert_eq!(output_parameter_index("key_3"), None);
    }

    #[test]
    fn a_cache_entry_keeps_the_output_names_ahead_of_the_program() {
        let outputs = vec!["logits".to_owned(), "next_key_0".to_owned()];
        let entry = cache_entry(&outputs, b"\n\nprogram\n");
        assert_eq!(
            split_cache_entry(&entry),
            Some((outputs, &b"\n\nprogram\n"[..]))
        );
        assert_eq!(
            split_cache_entry(&cache_entry(&[], b"p")),
            Some((vec![], &b"p"[..]))
        );
        assert_eq!(split_cache_entry(b"no blank line"), None);
    }
}
