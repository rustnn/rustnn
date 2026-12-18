//! A SmolLM2 chat session over `MLContext`, shared by every front end of the example.
//!
//! [`Chat::open`] loads a bundle and compiles it on whichever backend the WebNN hints select;
//! [`Chat::say`] feeds one user turn and streams the reply. The session decodes one token per
//! `dispatch` and keeps the conversation in the graph's key/value window, so a later turn only
//! pays for its own tokens.
//!
//! The window travels between dispatches in one of two ways. Bound as tensors, two banks
//! alternate as input and output; this works on every backend. On Core ML the window can
//! instead live inside the model as an `MLState`, which skips the copies.

// Each front end uses a part of this module.
#![allow(dead_code)]

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use rustnn::backend_selection::Backend;
use rustnn::graph::{DataType, Dimension, OperandDescriptor};
use rustnn::mlcontext::{
    MLContext, MLContextOptions, MLGraph, MLGraphBuilder, MLNamedTensors, MLPowerPreference,
    MLTensor, MLTensorDescriptor,
};
use rustnn::mlcontextoptions::{CoremlCompileRoute, OrtGraphOptimization, RustNNOptions};
use rustnn::operator_enums::MLOperandDataType;

#[path = "author.rs"]
pub mod author;

const SYSTEM: &str = "You are a helpful AI assistant named SmolLM, trained by Hugging Face";
const END_OF_TURN: u32 = 2; // <|im_end|>

#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum Device {
    Cpu,
    Gpu,
    Npu,
}

#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum Carry {
    /// Inside the model on Core ML, as tensors elsewhere.
    Auto,
    /// Key/value window inside the model as an `MLState` (Core ML).
    State,
    /// Key/value window bound as input and output tensors.
    Tensors,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum Route {
    /// The backend's default: Apple's compiler, or the in-memory load for stateless graphs.
    Auto,
    /// Apple's `MLModel.compileModel`.
    Native,
    /// The pure-Rust `.mlmodelc` writer (`coreml-export` feature).
    Export,
}

fn backend(name: &str) -> Result<Backend, String> {
    let compiled = Backend::compiled();
    compiled
        .iter()
        .copied()
        .find(|backend| format!("{backend:?}").eq_ignore_ascii_case(name))
        .ok_or_else(|| format!("this build has {compiled:?}"))
}

/// The bundle and where it runs.
#[derive(clap::Args, Clone, Debug)]
pub struct Target {
    /// Directory with `model.webnn`, its weights and `tokenizer.json`.
    #[arg(long)]
    pub bundle: PathBuf,
    /// Restrict the choice to one backend, for example `onnx` or `coreml`. By default rustnn
    /// takes the first compiled backend that serves `--device`.
    #[arg(long, value_parser = backend)]
    pub backend: Option<Backend>,
    #[arg(long, alias = "units", value_enum, default_value = "cpu")]
    pub device: Device,
    #[arg(long, value_enum, default_value = "auto")]
    pub carry: Carry,
    /// Core ML: how the model is compiled.
    #[arg(long, value_enum, default_value = "auto")]
    pub route: Route,
    /// Core ML: directory for the compiled-bundle cache; a second run with it skips compilation.
    #[arg(long)]
    pub cache: Option<PathBuf>,
}

impl Target {
    /// WebNN context options for this target. `state` names the input/output pairs Core ML
    /// keeps inside the model. Each backend reads only its own part of `RustNNOptions`.
    pub fn context_options(&self, state: &[(String, String)]) -> MLContextOptions {
        let mut rustnn = RustNNOptions::default();
        rustnn.coreml.reuse_tensor_storage = true;
        rustnn.coreml.output_backings = true;
        rustnn.coreml.compile_route = match self.route {
            Route::Auto => CoremlCompileRoute::Auto,
            Route::Native => CoremlCompileRoute::Native,
            Route::Export => CoremlCompileRoute::RustExport,
        };
        rustnn.coreml.compiled_bundle_cache = self.cache.clone();
        rustnn.coreml.carried_state_pairs = state.to_vec();
        // ONNX Runtime: dequantize the weights once at build time, not on every token.
        rustnn.ort.graph_optimization = OrtGraphOptimization::Extended;
        // The WebNN hints: not accelerated is the CPU, accelerated is the GPU, and
        // accelerated with low power is the NPU.
        let (accelerated, power) = match self.device {
            Device::Cpu => (false, MLPowerPreference::Default),
            Device::Gpu => (true, MLPowerPreference::Default),
            Device::Npu => (true, MLPowerPreference::LowPower),
        };
        let options = MLContextOptions::new(power, accelerated).with_rustnn_options(rustnn);
        match self.backend {
            Some(backend) => options.with_rustnn_backend_hint(backend),
            None => options,
        }
    }
}

/// How a reply is decoded.
#[derive(clap::Args, Clone, Debug)]
pub struct Decoding {
    #[arg(long, default_value_t = 64)]
    pub max_new_tokens: usize,
    /// Divides positive and multiplies negative logits of tokens already in the conversation.
    /// 1.0 is plain greedy decoding, which this model tends to loop under.
    #[arg(long, default_value_t = 1.1)]
    pub repetition_penalty: f32,
    /// Keep decoding past the end-of-turn token (fixed-length timing runs).
    #[arg(long)]
    pub ignore_end_of_turn: bool,
}

/// Process memory at one moment.
#[derive(Clone, Copy, Debug, Default)]
pub struct Memory {
    /// The peak resident size so far: `ru_maxrss`, or the peak working set on Windows.
    pub peak_resident: u64,
    /// Physical footprint now and its lifetime peak, the figure iOS and watchOS hold an app
    /// to. Zero where the counters do not exist.
    pub footprint: u64,
    pub peak_footprint: u64,
}

impl Memory {
    pub fn now() -> Self {
        #[allow(unused_mut)]
        let mut memory = Memory {
            peak_resident: peak_resident(),
            ..Default::default()
        };
        #[cfg(target_vendor = "apple")]
        unsafe {
            // In libSystem on every Apple platform; the `libc` crate declares it for macOS only.
            unsafe extern "C" {
                fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
            }
            let mut info: libc::rusage_info_v4 = std::mem::zeroed();
            let buffer = (&raw mut info).cast();
            if proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, buffer) == 0 {
                memory.footprint = info.ri_phys_footprint;
                memory.peak_footprint = info.ri_lifetime_max_phys_footprint;
            }
        }
        memory
    }
}

/// `ru_maxrss` of this process, in bytes.
#[cfg(unix)]
fn peak_resident() -> u64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    // Bytes on Apple platforms, kilobytes elsewhere.
    let unit = if cfg!(target_vendor = "apple") {
        1
    } else {
        1024
    };
    usage.ru_maxrss as u64 * unit
}

/// The peak working set, which is what Windows calls the peak resident size.
#[cfg(windows)]
fn peak_resident() -> u64 {
    use std::ffi::c_void;
    /// `PROCESS_MEMORY_COUNTERS`.
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        page_faults: u32,
        peak_working_set: usize,
        rest: [usize; 7],
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut Counters, size: u32)
        -> i32;
    }
    let mut counters = Counters {
        size: size_of::<Counters>() as u32,
        ..Default::default()
    };
    let size = counters.size;
    match unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) } {
        0 => 0,
        _ => counters.peak_working_set as u64,
    }
}

#[cfg(not(any(unix, windows)))]
fn peak_resident() -> u64 {
    0
}

/// What [`Chat::open`] measured.
#[derive(Clone, Debug)]
pub struct Load {
    pub backend: Backend,
    /// Whether the key/value window lives inside the model.
    pub stateful: bool,
    pub window: usize,
    pub graph_load_seconds: f64,
    /// `MLContext::rustnn_build_graph`: conversion, compilation and load.
    pub build_seconds: f64,
    pub after_graph_load: Memory,
    pub after_build: Memory,
    pub diagnostics: String,
}

/// One decoded turn.
#[derive(Clone, Debug)]
pub struct Turn {
    pub text: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prompt_seconds: f64,
    /// Time from choosing the first generated token to the end of the turn. Choosing it
    /// includes one-time setup on some backends, so that step is left out.
    pub decode_seconds: f64,
}

impl Turn {
    /// Decode rate over the generated tokens, one dispatch per token.
    pub fn tokens_per_second(&self) -> Option<f64> {
        (self.generated_tokens > 0).then(|| self.generated_tokens as f64 / self.decode_seconds)
    }
}

fn elements(descriptor: &OperandDescriptor) -> Result<usize> {
    descriptor
        .shape
        .iter()
        .map(|d| match d {
            Dimension::Static(n) => Ok(*n as usize),
            _ => bail!("the decode graph is static"),
        })
        .product()
}

fn zeroed_tensor(context: &mut MLContext<'_>, d: &OperandDescriptor) -> Result<MLTensor> {
    let data_type = match d.data_type {
        DataType::Float32 => MLOperandDataType::Float32,
        DataType::Float16 => MLOperandDataType::Float16,
        DataType::Int32 => MLOperandDataType::Int32,
        other => bail!("unsupported binding type {other:?}"),
    };
    let count = elements(d)?;
    let shape = d
        .shape
        .iter()
        .map(|d| match d {
            Dimension::Static(n) => u64::from(*n),
            Dimension::Dynamic(d) => u64::from(d.max_size),
        })
        .collect();
    let tensor = context.create_tensor(
        &MLTensorDescriptor::new(data_type, shape)
            .to_readable()
            .to_writable(),
    )?;
    match d.data_type {
        DataType::Float16 => context.write_tensor(&tensor, &vec![0u16; count])?,
        DataType::Float32 => context.write_tensor(&tensor, &vec![0f32; count])?,
        _ => context.write_tensor(&tensor, &vec![0i32; count])?,
    }
    Ok(tensor)
}

/// Highest logit after the Hugging Face repetition penalty over the tokens seen so far.
fn select(scores: &mut [f32], seen: &[u32], penalty: f32) -> u32 {
    if penalty != 1.0 {
        let mut done = HashSet::new();
        for &token in seen {
            if done.insert(token) {
                let score = &mut scores[token as usize];
                *score = if *score > 0.0 {
                    *score / penalty
                } else {
                    *score * penalty
                };
            }
        }
    }
    let mut best = 0;
    for (index, score) in scores.iter().enumerate() {
        if *score > scores[best] {
            best = index;
        }
    }
    best as u32
}

/// Authors the bundle from a Hugging Face checkpoint directory (`model.safetensors`,
/// `tokenizer.json`). The graph is recorded on the target's backend but not compiled.
pub fn author(
    target: &Target,
    checkpoint: &Path,
    precision: author::Precision,
    window: usize,
    layers: usize,
) -> Result<()> {
    let mut context = MLContext::create(&target.context_options(&[]))?;
    let mut builder = MLGraphBuilder::new(&mut context)?;
    author::save(
        &mut builder,
        checkpoint,
        precision,
        window,
        layers,
        &target.bundle,
    )
}

pub struct Chat {
    context: MLContext<'static>,
    graph: MLGraph<'static>,
    tokenizer: tokenizers::Tokenizer,
    /// `token`, `cos`, `sin` and `mask`.
    fixed: BTreeMap<String, MLTensor>,
    /// The key/value window as two alternating banks; `None` when the model holds it.
    banks: Option<[BTreeMap<String, MLTensor>; 2]>,
    /// Each `key_N` / `value_N` input with its `next_` output.
    pairs: Vec<(String, String)>,
    logits: MLTensor,
    scores: Vec<f32>,
    /// Every token dispatched so far. Its length is the next position.
    tokens: Vec<u32>,
    pub load: Load,
}

impl Chat {
    pub fn open(target: &Target) -> Result<Self> {
        let tokenizer = tokenizers::Tokenizer::from_file(target.bundle.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;

        let started = Instant::now();
        let graph_info = rustnn::load_graph_from_path(target.bundle.join("model.webnn"))?;
        let graph_load_seconds = started.elapsed().as_secs_f64();
        let after_graph_load = Memory::now();
        let (inputs, outputs) = graph_info.io_binding_maps().context("graph I/O")?;
        let window = elements(inputs.get("mask").context("mask input")?)?;
        let mut pairs: Vec<(String, String)> = inputs
            .keys()
            .filter(|name| name.starts_with("key_") || name.starts_with("value_"))
            .map(|name| (name.clone(), format!("next_{name}")))
            .collect();
        pairs.sort();
        ensure!(
            pairs.iter().all(|(_, output)| outputs.contains_key(output)),
            "every key/value input needs its next_ output"
        );

        // Which backend serves the hints is only known once the context exists. The state
        // pairs are a Core ML option, so they are harmless to pass to the others.
        let wants_state = target.carry != Carry::Tensors;
        let state = if wants_state { &pairs[..] } else { &[] };
        let mut context = MLContext::create(&target.context_options(state))?;
        let stateful = wants_state && context.rustnn_backend() == Backend::Coreml;
        ensure!(
            stateful || target.carry != Carry::State,
            "--carry state needs Core ML; this context runs on {:?}",
            context.rustnn_backend()
        );

        let started = Instant::now();
        let graph = context.rustnn_build_graph(graph_info)?;
        let build_seconds = started.elapsed().as_secs_f64();
        let load = Load {
            backend: context.rustnn_backend(),
            stateful,
            window,
            graph_load_seconds,
            build_seconds,
            after_graph_load,
            after_build: Memory::now(),
            diagnostics: format!("{:?}", graph.rustnn_load_diagnostics()),
        };

        let mut fixed = BTreeMap::new();
        let mut banks = [BTreeMap::new(), BTreeMap::new()];
        for (name, descriptor) in &inputs {
            if !pairs.iter().any(|(input, _)| input == name) {
                fixed.insert(name.clone(), zeroed_tensor(&mut context, descriptor)?);
            } else if !stateful {
                for bank in &mut banks {
                    bank.insert(name.clone(), zeroed_tensor(&mut context, descriptor)?);
                }
            }
        }
        let logits = zeroed_tensor(&mut context, &outputs["logits"])?;
        let scores = vec![0f32; elements(&outputs["logits"])?];
        Ok(Self {
            context,
            graph,
            tokenizer,
            fixed,
            banks: (!stateful).then_some(banks),
            pairs,
            logits,
            scores,
            tokens: Vec::new(),
            load,
        })
    }

    /// Token ids of the whole conversation so far.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Starts a new conversation. Position zero masks every older window entry, so the
    /// window itself needs no clearing.
    pub fn reset(&mut self) {
        self.tokens.clear();
    }

    /// Runs the graph on one token at the next position; the logits tensor then holds the
    /// scores of the token after it.
    fn step(&mut self, token: u32) -> Result<()> {
        let position = self.tokens.len();
        let (cos, sin) = author::rotary_row(position);
        let mask = author::mask_row(position, self.load.window);
        self.context
            .write_tensor(&self.fixed["token"], &[token as i32])?;
        self.context.write_tensor(&self.fixed["cos"], &cos)?;
        self.context.write_tensor(&self.fixed["sin"], &sin)?;
        self.context.write_tensor(&self.fixed["mask"], &mask)?;
        let mut input: MLNamedTensors = self.fixed.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let mut output = MLNamedTensors::from([("logits", &self.logits)]);
        if let Some(banks) = &self.banks {
            for (key, next) in &self.pairs {
                input.insert(key.as_str(), &banks[position % 2][key]);
                output.insert(next.as_str(), &banks[(position + 1) % 2][key]);
            }
        }
        self.context.dispatch(&mut self.graph, &input, &output)?;
        self.tokens.push(token);
        Ok(())
    }

    /// Wraps `user` in the model's chat template and decodes the reply; see [`Chat::generate`].
    pub fn say(
        &mut self,
        user: &str,
        decoding: &Decoding,
        on_text: impl FnMut(&str),
    ) -> Result<Turn> {
        let turn = format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n");
        let text = if self.tokens.is_empty() {
            format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n{turn}")
        } else {
            // Close the previous reply, whether it ended by itself or at the token limit.
            format!("<|im_end|>\n{turn}")
        };
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
        self.generate(encoding.get_ids(), decoding, on_text)
    }

    /// Feeds `prompt` and decodes greedily until the end-of-turn token or the token limit.
    /// `on_text` receives the reply as it grows, in pieces that are whole characters.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        decoding: &Decoding,
        mut on_text: impl FnMut(&str),
    ) -> Result<Turn> {
        ensure!(!prompt.is_empty(), "the prompt is empty");
        let started = Instant::now();
        for &token in prompt {
            self.step(token)?;
        }
        let prompt_seconds = started.elapsed().as_secs_f64();

        let mut reply = Vec::new();
        let mut text = String::new();
        let mut decode_started = Instant::now();
        while reply.len() < decoding.max_new_tokens {
            self.context.read_tensor(&self.logits, &mut self.scores)?;
            ensure!(
                self.scores.iter().all(|s| s.is_finite()),
                "non-finite logits at position {}",
                self.tokens.len()
            );
            let next = select(&mut self.scores, &self.tokens, decoding.repetition_penalty);
            if next == END_OF_TURN && !decoding.ignore_end_of_turn {
                break;
            }
            if reply.is_empty() {
                decode_started = Instant::now();
            }
            reply.push(next);
            self.step(next)?;

            // A token can end inside a character; hold the text back until it is whole.
            let decoded = self
                .tokenizer
                .decode(&reply, true)
                .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
            if !decoded.ends_with('\u{fffd}') && decoded.len() > text.len() {
                on_text(&decoded[text.len()..]);
                text = decoded;
            }
        }
        Ok(Turn {
            text,
            prompt_tokens: prompt.len(),
            generated_tokens: reply.len(),
            prompt_seconds,
            decode_seconds: decode_started.elapsed().as_secs_f64(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_penalty_demotes_tokens_already_in_the_conversation() {
        // Token 0 leads until it has been seen; a negative score moves further down.
        assert_eq!(select(&mut [2.0, 1.9, -1.0], &[], 1.1), 0);
        assert_eq!(select(&mut [2.0, 1.9, -1.0], &[0, 0], 1.1), 1);
        let mut scores = [-1.0, -1.05, -3.0];
        assert_eq!(select(&mut scores, &[0], 1.1), 1);
        assert_eq!(scores, [-1.1, -1.05, -3.0]);
        // 1.0 is plain greedy decoding.
        assert_eq!(select(&mut [2.0, 1.9, -1.0], &[0], 1.0), 0);
    }
}
