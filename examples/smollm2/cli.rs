//! The command-line front end, also linked into the Apple device app: arguments, the turns
//! and the receipt.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use serde_json::{Value, json};

#[path = "chat.rs"]
mod chat;

use chat::{Chat, Decoding, Memory, Target, author};

#[derive(Parser, Debug, Clone)]
#[command(about = "SmolLM2-135M-Instruct through MLContext")]
struct Args {
    #[command(flatten)]
    target: Target,
    #[command(flatten)]
    decoding: Decoding,
    /// Hugging Face checkpoint directory (`model.safetensors`, `tokenizer.json`). When given,
    /// the graph is authored into `--bundle` first.
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    /// Stop after authoring the bundle.
    #[arg(long)]
    author_only: bool,
    /// Working precision of the graph (authoring only). `f16` suits Apple silicon and recent
    /// Arm processors; use `f32` on x86.
    #[arg(long, value_enum, default_value = "f16")]
    precision: author::Precision,
    /// Key/value positions kept by the graph (authoring only).
    #[arg(long, default_value_t = 512)]
    window: usize,
    /// Author only the first layers of the model (authoring only). The output is not
    /// meaningful; this is for bringing up a device that cannot hold the whole model.
    #[arg(long, default_value_t = author::LAYERS)]
    layers: usize,
    /// User message, wrapped in the model's chat template. Repeat it for a conversation:
    /// each one is a turn, answered with the earlier turns in context.
    #[arg(long, default_value = "Tell me a short story about a small robot.")]
    prompt: Vec<String>,
    /// Comma-separated token ids used as the whole prompt instead of `--prompt`.
    #[arg(long)]
    prompt_ids: Option<String>,
    /// Also write the receipt to this file.
    #[arg(long)]
    receipt: Option<PathBuf>,
}

fn run(args: &Args) -> Result<Value> {
    if let Some(checkpoint) = &args.checkpoint {
        let started = std::time::Instant::now();
        chat::author(
            &args.target,
            checkpoint,
            args.precision,
            args.window,
            args.layers,
        )?;
        eprintln!(
            "authored {} in {:.1} s",
            args.target.bundle.display(),
            started.elapsed().as_secs_f64()
        );
        if args.author_only {
            return Ok(json!({"bundle": args.target.bundle, "window": args.window}));
        }
    }

    let mut chat = Chat::open(&args.target)?;
    // Each turn with the user message it answers.
    let mut turns = Vec::new();
    if let Some(ids) = &args.prompt_ids {
        let ids: Vec<u32> = ids
            .split(',')
            .map(|id| id.trim().parse().context("--prompt-ids"))
            .collect::<Result<_>>()?;
        turns.push((None, chat.generate(&ids, &args.decoding, |_| {})?));
    } else {
        for prompt in &args.prompt {
            turns.push((Some(prompt), chat.say(prompt, &args.decoding, |_| {})?));
        }
    }

    let mut hash = 0xcbf29ce484222325u64;
    for token in chat.tokens() {
        hash = (hash ^ u64::from(*token)).wrapping_mul(0x100000001b3);
    }
    let turn_list = || turns.iter().map(|(_, turn)| turn);
    let generated: usize = turn_list().map(|turn| turn.generated_tokens).sum();
    let decode_seconds: f64 = turn_list().map(|turn| turn.decode_seconds).sum();
    let (load, now) = (&chat.load, Memory::now());
    Ok(json!({
        "target": format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        "backend": format!("{:?}", load.backend).to_lowercase(),
        "device": format!("{:?}", args.target.device).to_lowercase(),
        "carry": if load.stateful { "state" } else { "tensors" },
        "route": format!("{:?}", args.target.route).to_lowercase(),
        "window": load.window,
        "repetitionPenalty": args.decoding.repetition_penalty,
        "graphLoadSeconds": load.graph_load_seconds,
        "buildSeconds": load.build_seconds,
        "promptTokens": turn_list().map(|turn| turn.prompt_tokens).sum::<usize>(),
        "generatedTokens": generated,
        "promptSeconds": turn_list().map(|turn| turn.prompt_seconds).sum::<f64>(),
        "tokensPerSecond": (generated > 0).then(|| generated as f64 / decode_seconds),
        "peakResidentBytesAfterBuild": load.after_build.peak_resident,
        "peakResidentBytes": now.peak_resident,
        "footprintBytesAfterGraphLoad": load.after_graph_load.footprint,
        "footprintBytesAfterBuild": load.after_build.footprint,
        "peakFootprintBytesAfterBuild": load.after_build.peak_footprint,
        "footprintBytes": now.footprint,
        "peakFootprintBytes": now.peak_footprint,
        "tokenHash": format!("{hash:016x}"),
        "tokens": chat.tokens(),
        "turns": turns.iter().map(|(user, turn)| json!({
            "user": user,
            "text": turn.text,
            "promptTokens": turn.prompt_tokens,
            "generatedTokens": turn.generated_tokens,
            "promptSeconds": turn.prompt_seconds,
            "tokensPerSecond": turn.tokens_per_second(),
        })).collect::<Vec<_>>(),
        "text": turns.last().map(|(_, turn)| &turn.text),
        "diagnostics": load.diagnostics,
    }))
}

/// Parses the arguments, runs the turns and reports the receipt.
pub fn entry() {
    let mut args = Args::parse();
    let on_device = cfg!(any(
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos"
    ));
    if on_device {
        // The bundle ships inside the app; the cache and the receipt go to the app's caches.
        let app = std::env::current_exe().unwrap();
        let caches = PathBuf::from(std::env::var("HOME").unwrap()).join("Library/Caches");
        let target = &mut args.target;
        target.bundle = app.parent().unwrap().join(&target.bundle);
        target.cache = target.cache.take().map(|path| caches.join(path));
        args.receipt = args.receipt.map(|path| caches.join(path));
    }
    let result = run(&args).unwrap_or_else(|e| json!({"error": format!("{e:#}")}));
    let text = serde_json::to_string_pretty(&result).unwrap();
    println!("{text}");
    if let Some(path) = &args.receipt {
        std::fs::write(path, &text).expect("write the receipt");
    }
    if !on_device && result.get("error").is_some() {
        std::process::exit(1);
    }
}
