//! A terminal chat with SmolLM2-135M-Instruct, on any backend.
//!
//! This is `examples/smollm2/chat.rs` behind a Ratatui interface: the model runs on its own
//! thread and streams text to the screen over a channel. Author a bundle with the `smollm2`
//! example first, then:
//!
//! ```text
//! cargo run --release --features native-examples,onnx-runtime --example smollm2_tui -- \
//!   --bundle smollm2-bundle-f32
//! ```
//!
//! Enter sends the message, `/new` starts a new conversation, Esc quits.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use anyhow::Result;
use clap::Parser;
use ratatui::Frame;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

#[path = "smollm2/chat.rs"]
mod chat;

use chat::{Chat, Decoding, Load, Target, Turn};

#[derive(Parser, Debug, Clone)]
#[command(about = "Terminal chat with SmolLM2-135M-Instruct through MLContext")]
struct Args {
    #[command(flatten)]
    target: Target,
    #[command(flatten)]
    decoding: Decoding,
}

/// What the screen asks of the model thread.
enum Request {
    Say(String),
    NewConversation,
}

/// What the model thread reports back.
enum Update {
    Ready(Load),
    Text(String),
    Done(Turn),
    Failed(String),
}

/// Owns the session: opens it, then answers requests until the screen goes away.
fn model(args: Args, requests: Receiver<Request>, updates: Sender<Update>) {
    let run = || -> Result<()> {
        let mut chat = Chat::open(&args.target)?;
        updates.send(Update::Ready(chat.load.clone()))?;
        for request in requests {
            match request {
                Request::NewConversation => chat.reset(),
                Request::Say(message) => {
                    let turn = chat.say(&message, &args.decoding, |text| {
                        let _ = updates.send(Update::Text(text.to_owned()));
                    })?;
                    updates.send(Update::Done(turn))?;
                }
            }
        }
        Ok(())
    };
    if let Err(error) = run() {
        let _ = updates.send(Update::Failed(format!("{error:#}")));
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Speaker {
    User,
    Model,
    Notice,
}

#[derive(Default)]
struct Screen {
    /// Backend and window size, once the model is loaded.
    model: Option<(String, usize)>,
    messages: Vec<(Speaker, String)>,
    input: String,
    status: String,
    /// When the reply being streamed started; `None` while waiting for the user.
    replying_since: Option<Instant>,
    /// Window positions the conversation has used.
    positions: usize,
}

impl Screen {
    fn notice(&mut self, text: impl Into<String>) {
        self.messages.push((Speaker::Notice, text.into()));
    }

    fn apply(&mut self, update: Update) {
        match update {
            Update::Ready(load) => {
                self.status = format!("ready in {:.1} s", load.build_seconds);
                let backend = format!("{:?}", load.backend).to_lowercase();
                self.model = Some((backend, load.window));
            }
            Update::Text(text) => match self.messages.last_mut() {
                Some((Speaker::Model, reply)) => reply.push_str(&text),
                _ => self.messages.push((Speaker::Model, text)),
            },
            Update::Done(turn) => {
                self.replying_since = None;
                self.positions += turn.prompt_tokens + turn.generated_tokens;
                self.status = match turn.tokens_per_second() {
                    Some(rate) => format!("{} tokens, {rate:.0} tok/s", turn.generated_tokens),
                    None => "no reply".to_owned(),
                };
            }
            Update::Failed(error) => {
                self.replying_since = None;
                self.status = "stopped".to_owned();
                self.notice(format!("error: {error}"));
            }
        }
    }

    /// Enter: sends the input to the model, or runs a `/` command.
    fn submit(&mut self, requests: &Sender<Request>) {
        let message = std::mem::take(&mut self.input).trim().to_owned();
        if message.is_empty() || self.model.is_none() || self.replying_since.is_some() {
            self.input = message;
        } else if message == "/new" {
            let _ = requests.send(Request::NewConversation);
            self.messages.clear();
            self.positions = 0;
            self.status = "new conversation".to_owned();
        } else if message.starts_with('/') {
            self.notice(format!(
                "unknown command {message}; /new starts a new conversation"
            ));
        } else {
            let _ = requests.send(Request::Say(message.clone()));
            self.messages.push((Speaker::User, message));
            self.messages.push((Speaker::Model, String::new()));
            self.replying_since = Some(Instant::now());
        }
    }

    fn draw(&self, frame: &mut Frame) {
        let dim = Style::new().fg(Color::DarkGray);
        let [header, transcript, input, footer] = Layout::vertical([
            Constraint::Length(2),
            Constraint::Min(1),
            Constraint::Length(2),
            Constraint::Length(1),
        ])
        .areas(frame.area());

        let title = match &self.model {
            Some((backend, window)) => format!(
                "SmolLM2-135M on {backend}   window {}/{window}",
                self.positions.min(*window)
            ),
            None => "SmolLM2-135M   loading the model...".to_owned(),
        };
        frame.render_widget(Paragraph::new(title).style(dim), header);

        // Wrap by hand so the newest lines stay in view.
        let width = usize::from(transcript.width).max(8);
        let mut lines = Vec::new();
        for (speaker, text) in &self.messages {
            let (marker, style) = match speaker {
                Speaker::User => ("> ", Style::new().add_modifier(Modifier::BOLD)),
                Speaker::Model => ("  ", Style::new()),
                Speaker::Notice => ("  ", dim),
            };
            for (index, row) in wrap(text, width - 2).into_iter().enumerate() {
                let marker = if index == 0 { marker } else { "  " };
                lines.push(Line::from(vec![
                    Span::styled(marker, dim),
                    Span::styled(row, style),
                ]));
            }
            lines.push(Line::default());
        }
        let hidden = lines.len().saturating_sub(usize::from(transcript.height));
        frame.render_widget(Paragraph::new(lines.split_off(hidden)), transcript);

        let prompt = Line::from(vec![
            Span::styled("> ", Style::new().fg(Color::Cyan)),
            Span::raw(self.input.as_str()),
            Span::styled("_", dim),
        ]);
        frame.render_widget(Paragraph::new(prompt), input);

        let status = match self.replying_since {
            Some(since) => format!("replying, {:.0} s", since.elapsed().as_secs_f64()),
            None => self.status.clone(),
        };
        let help = "Enter send   /new new conversation   Esc quit";
        frame.render_widget(
            Paragraph::new(format!("{status}   {help}")).style(dim),
            footer,
        );
    }
}

/// Splits `text` into rows of at most `width` characters, at spaces where it can.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut rows = Vec::new();
    for paragraph in text.split('\n') {
        let mut row = String::new();
        for word in paragraph.split(' ') {
            let mut word: Vec<char> = word.chars().collect();
            if !row.is_empty() && row.chars().count() + 1 + word.len() > width {
                rows.push(std::mem::take(&mut row));
            }
            while word.len() > width {
                rows.push(word.drain(..width).collect());
            }
            if !row.is_empty() {
                row.push(' ');
            }
            row.extend(word);
        }
        rows.push(row);
    }
    rows
}

/// Points stderr at the null device and returns a handle that restores it. Libraries report
/// progress and warnings on stderr, which would land on top of the screen.
#[cfg(unix)]
fn set_stderr_aside() -> impl FnOnce() {
    use std::os::fd::AsRawFd;
    let saved = unsafe { libc::dup(2) };
    if let Ok(null) = std::fs::File::options().write(true).open("/dev/null") {
        unsafe { libc::dup2(null.as_raw_fd(), 2) };
    }
    move || unsafe {
        libc::dup2(saved, 2);
        libc::close(saved);
    }
}

#[cfg(windows)]
fn set_stderr_aside() -> impl FnOnce() {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    const STD_ERROR_HANDLE: u32 = -12i32 as u32;
    unsafe extern "system" {
        fn GetStdHandle(which: u32) -> *mut c_void;
        fn SetStdHandle(which: u32, handle: *mut c_void) -> i32;
    }
    // Rust's stderr looks the handle up on every write, so swapping it is enough.
    let saved = unsafe { GetStdHandle(STD_ERROR_HANDLE) };
    let null = std::fs::File::options().write(true).open("NUL").ok();
    if let Some(null) = &null {
        unsafe { SetStdHandle(STD_ERROR_HANDLE, null.as_raw_handle()) };
    }
    move || {
        unsafe { SetStdHandle(STD_ERROR_HANDLE, saved) };
        drop(null);
    }
}

#[cfg(not(any(unix, windows)))]
fn set_stderr_aside() -> impl FnOnce() {
    || {}
}

fn main() -> Result<()> {
    let args = Args::parse();
    let restore_stderr = set_stderr_aside();
    let (request_sender, requests) = channel();
    let (update_sender, updates) = channel();
    // Graph conversion recurses deeply; give the model thread a large stack.
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || model(args, requests, update_sender))?;

    let mut terminal = ratatui::init();
    let mut screen = Screen::default();
    let result = loop {
        for update in updates.try_iter() {
            screen.apply(update);
        }
        if let Err(error) = terminal.draw(|frame| screen.draw(frame)) {
            break Err(error.into());
        }
        // Wake up often enough to show streamed text as it arrives.
        if !event::poll(Duration::from_millis(30))? {
            continue;
        }
        let Event::Key(key) = event::read()? else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => break Ok(()),
            KeyCode::Char('c') if control => break Ok(()),
            KeyCode::Enter => screen.submit(&request_sender),
            KeyCode::Backspace => drop(screen.input.pop()),
            KeyCode::Char(character) if !control => screen.input.push(character),
            _ => {}
        }
    };
    ratatui::restore();
    restore_stderr();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_break_at_spaces_and_split_long_words() {
        assert_eq!(wrap("one two three", 7), ["one two", "three"]);
        assert_eq!(wrap("abcdefghij k", 4), ["abcd", "efgh", "ij k"]);
        assert_eq!(wrap("a\n\nb", 4), ["a", "", "b"]);
    }

    #[test]
    fn the_screen_shows_the_conversation_and_the_newest_lines() {
        let mut screen = Screen::default();
        let (requests, sent) = channel();
        screen.input = "hello".to_owned();
        screen.submit(&requests);
        assert!(
            sent.try_recv().is_err(),
            "nothing is sent before the model is ready"
        );

        screen.model = Some(("onnx".to_owned(), 512));
        screen.submit(&requests);
        assert!(matches!(sent.try_recv(), Ok(Request::Say(message)) if message == "hello"));
        for piece in ["Hi", " there. ", &"word ".repeat(200), "The end."] {
            screen.apply(Update::Text(piece.to_owned()));
        }

        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(40, 12)).unwrap();
        terminal.draw(|frame| screen.draw(frame)).unwrap();
        let shown = format!("{}", terminal.backend());
        assert!(shown.contains("SmolLM2-135M on onnx   window 0/512"));
        assert!(
            shown.contains("The end."),
            "the newest text is in view:\n{shown}"
        );
        assert!(
            !shown.contains("Hi there."),
            "the oldest text scrolled away"
        );
        assert!(shown.contains("replying"));
    }
}
