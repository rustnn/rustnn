//! SmolLM2-135M-Instruct through `MLContext`, from the Hugging Face checkpoint to a receipt.
//!
//! `--checkpoint DIR` authors the decode graph from `model.safetensors` and writes it to the
//! `--bundle` directory (`model.webnn`, its weights and `tokenizer.json`). Without
//! `--checkpoint` the bundle is loaded as it is, which is what a phone or a watch does. The
//! graph is then compiled on the backend the WebNN hints select (`--device`, optionally
//! `--backend`) and decoded one token per dispatch. Each `--prompt` is one turn of a
//! conversation.
//!
//! The example is three small modules, meant to be copied:
//!
//! - `smollm2/author.rs` builds the graph with `MLGraphBuilder` and quantizes the weights;
//! - `smollm2/chat.rs` is the session: context options, tensors, the decode loop;
//! - `smollm2/cli.rs` is this front end. `smollm2_tui.rs` is another, an interactive chat.
//!
//! The receipt records build time, decode rate, peak memory and a hash of the token stream,
//! so two runs can be compared exactly. `docs/user-guide/smollm2.md` has the commands for
//! each platform.

#[path = "smollm2/cli.rs"]
mod cli;

fn main() {
    // Graph conversion recurses deeply; give it more than the main thread's stack.
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(cli::entry)
        .unwrap()
        .join()
        .unwrap();
}
