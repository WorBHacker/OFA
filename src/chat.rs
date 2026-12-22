//! `ofa chat`: a conversation with a model that remembers what was said in it.
//!
//! The memory is the engine's context: the keys and values of everything said so far stay on
//! the card, so a message costs only the tokens it adds, however long the conversation is.
//! That holds as long as the context reads exactly as the conversation written out in one
//! piece would, and the end of an answer does not get there by itself. The token the model
//! ends an answer with is a signal to stop and is never fed, nor is the line break after it,
//! nor the last token of an answer that was cut short. The conversation owes them to the
//! engine, and they go in ahead of the next message.
//!
//! Ctrl+C stops an answer. What was said of it stays in the conversation. When nothing was, the
//! message is taken back, so that a long text sent by mistake is not read to its end.

use crate::ctrl_c;
use crate::engine::TUNE_QUICK_TOKENS;
use crate::gguf::Gguf;
use crate::gpu::Res;
use crate::model;
use crate::run::{self, CHAT_ANSWER_END, CHAT_START, Setup, Stream, chat_message};
use crate::sample::{Sampler, Sampling};
use crate::tokenizer::Tokenizer;
use std::io::IsTerminal;
use std::time::{Duration, Instant};

pub struct ChatOptions {
    pub setup: Setup,
    /// The most tokens of one answer.
    pub max_tokens: usize,
    pub sampling: Sampling,
}

/// What a line typed into the chat is.
#[derive(Debug, PartialEq)]
enum Line<'a> {
    Message(&'a str),
    New,
    Exit,
    /// Written like a command, but there is none of that name.
    Unknown(&'a str),
    Empty,
}

fn understand(line: &str) -> Line<'_> {
    // Windows PowerShell puts a byte order mark in front of the UTF-8 text it pipes to a program
    let line = line.trim_start_matches('\u{feff}').trim();
    match line {
        "" => Line::Empty,
        "/new" => Line::New,
        "/exit" => Line::Exit,
        // a slash and a single word; a path or a remark that begins with a slash is a message
        _ if line.strip_prefix('/').is_some_and(|word| word.chars().all(|c| c.is_ascii_alphabetic())) => Line::Unknown(line),
        _ => Line::Message(line),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    /// The model ended the answer itself.
    Model,
    /// The answer reached the most tokens the user allows.
    Limit,
    /// The context has no room for another token.
    Context,
    /// The user stopped it.
    Stopped,
    /// The user stopped it before its first token: the message is taken back, and the engine
    /// has to forget what it has read of it.
    Unsaid,
}

/// How an answer went.
struct Answer {
    end: End,
    /// Tokens fed before the first token of the answer.
    read: usize,
    read_time: Duration,
    written: usize,
    write_time: Duration,
}

/// A conversation in tokens: how many of them the engine holds and which it is still owed.
struct Talk {
    /// What a conversation starts with.
    start: Vec<u32>,
    /// What comes after an answer, before the next message.
    close: Vec<u32>,
    /// The tokens the model ends an answer with.
    stop: Vec<u32>,
    n_ctx: usize,
    /// Tokens in the engine's context.
    held: usize,
    /// Tokens of the conversation that are not in the context yet and go in ahead of the next message.
    owed: Vec<u32>,
}

impl Talk {
    fn new(start: Vec<u32>, close: Vec<u32>, stop: Vec<u32>, n_ctx: usize) -> Self {
        let owed = start.clone();
        Self { start, close, stop, n_ctx, held: 0, owed }
    }

    /// Back to where nothing has been said. The engine has to forget its tokens as well.
    fn restart(&mut self) {
        self.held = 0;
        self.owed.clone_from(&self.start);
    }

    /// Is there room in the context for this message and at least one token of an answer?
    fn fits(&self, message: &[u32]) -> bool {
        self.held + self.owed.len() + message.len() < self.n_ctx
    }

    /// Feeds a message that fits, `batch` tokens at a time, and takes an answer to it, at most
    /// `limit` tokens long. `feed` puts tokens into the engine's context and returns the scores
    /// for the one after them when asked, `pick` chooses it by the scores and `show` prints it.
    /// `stopped` says whether the user has had enough.
    fn answer(
        &mut self,
        message: &[u32],
        batch: usize,
        limit: usize,
        mut feed: impl FnMut(&[u32], bool) -> Res<Option<Vec<f32>>>,
        mut pick: impl FnMut(&[f32]) -> u32,
        mut show: impl FnMut(u32),
        stopped: impl Fn() -> bool,
    ) -> Res<Answer> {
        const NO_SCORES: &str = "the engine returned no scores";
        let started = Instant::now();
        let tokens = [self.owed.as_slice(), message].concat();
        let (mut read, mut scores) = (0, None);
        for part in tokens.chunks(batch) {
            read += part.len();
            scores = feed(part, read == tokens.len())?;
            if stopped() {
                let read_time = started.elapsed();
                return Ok(Answer { end: End::Unsaid, read, read_time, written: 0, write_time: Duration::ZERO });
            }
        }
        let mut scores = scores.ok_or(NO_SCORES)?;
        self.held += read;
        let read_time = started.elapsed();

        let started = Instant::now();
        let mut written = 0;
        let mut last = None; // the token picked and shown last, until it is fed
        let end = loop {
            if written == limit {
                break End::Limit;
            }
            if let Some(token) = last {
                if self.held == self.n_ctx {
                    break End::Context;
                }
                if stopped() {
                    break End::Stopped;
                }
                scores = feed(&[token], true)?.ok_or(NO_SCORES)?;
                self.held += 1;
                last = None;
            }
            let next = pick(&scores);
            if self.stop.contains(&next) {
                break End::Model;
            }
            show(next);
            written += 1;
            last = Some(next);
        };
        self.owed = last.into_iter().chain(self.close.iter().copied()).collect();
        Ok(Answer { end, read, read_time, written, write_time: started.elapsed() })
    }
}

pub fn chat(opts: &ChatOptions) -> Res<()> {
    let mut sampler = Sampler::new(opts.sampling)?;
    let gguf = Gguf::open(&opts.setup.model)?;
    let cfg = model::config(&gguf)?;
    let tokenizer = Tokenizer::load(&gguf)?;
    eprintln!("model : {}", run::describe(&cfg));
    if let Some(mark) = ["<|im_start|>", "<|im_end|>"].iter().find(|mark| tokenizer.id_of(mark).is_none()) {
        return Err(format!("this model has no token {mark}, and a chat is held together by it"));
    }
    let n_ctx = opts.setup.ctx.min(cfg.n_ctx_train);
    let (start, close) = (tokenizer.encode(CHAT_START), tokenizer.encode_more(CHAT_ANSWER_END));
    let mut talk = Talk::new(start, close, run::stop_tokens(&tokenizer), n_ctx);
    if !talk.fits(&tokenizer.encode_more(&chat_message(""))) {
        return Err(format!("a context of {n_ctx} tokens has no room for a chat: give a larger --ctx"));
    }

    // The first message may be short and a later one long, and between them the batch kernels
    // cannot be looked for any more. So they are chosen now, whatever the messages will be.
    let mut engine = run::open_engine(&opts.setup, &gguf, &cfg, n_ctx, TUNE_QUICK_TOKENS)?;
    if let Some(how) = sampler.describe() {
        eprintln!("sampling: {how}");
    }
    // messages from a file or another program have nobody at the keyboard to talk on after a
    // stopped answer, so there Ctrl+C ends the program as usual
    let stops = std::io::stdin().is_terminal() && ctrl_c::take_over();
    let how_to_stop = if stops { ", Ctrl+C stops an answer" } else { "" };
    eprintln!("chat: every line is a message; /new starts over, /exit leaves{how_to_stop}");

    let mut line = String::new();
    loop {
        ctrl_c::answer_is_over();
        eprint!("\n> ");
        line.clear();
        if std::io::stdin().read_line(&mut line).map_err(|e| format!("cannot read a message: {e}"))? == 0 {
            eprintln!();
            return Ok(()); // the end of the input
        }
        let text = match understand(&line) {
            Line::Message(text) => text,
            Line::Empty => continue,
            Line::Exit => return Ok(()),
            Line::New => {
                talk.restart();
                engine.rewind(talk.held);
                eprintln!("a new conversation: the model remembers nothing of the last one");
                continue;
            }
            Line::Unknown(command) => {
                eprintln!("there is no command {command}: /new starts over, /exit leaves");
                continue;
            }
        };

        let message = tokenizer.encode_more(&chat_message(text));
        if !talk.fits(&message) {
            eprintln!(
                "there is no room for this message: it takes {} tokens, and {} of the context's {n_ctx} are free. \
                 Start over with /new, or start ofa chat with a larger --ctx",
                talk.owed.len() + message.len(),
                n_ctx - talk.held
            );
            continue;
        }
        let mut stream = Stream::default();
        ctrl_c::answer_begins();
        let answer = talk.answer(
            &message,
            engine.batch().max(1), // as the engine splits them itself, so the scores are the same
            opts.max_tokens,
            |tokens, want_scores| engine.feed(tokens, want_scores),
            |scores| sampler.pick(scores),
            |token| stream.push(&tokenizer.bytes_of(token)),
            ctrl_c::pressed,
        )?;
        if answer.end == End::Unsaid {
            engine.rewind(talk.held);
            eprintln!("stopped before the answer began: the message is taken back, as if it had not been sent");
            continue;
        }
        println!();
        eprintln!(
            "[prompt: {} tokens in {:.2} s | answer: {} tokens, {:.1} tokens/s{} | context: {} of {n_ctx}]",
            answer.read,
            answer.read_time.as_secs_f64(),
            answer.written,
            answer.written as f64 / answer.write_time.as_secs_f64().max(1e-9),
            match answer.end {
                End::Limit => ", cut short by --max-tokens",
                End::Stopped => ", stopped by Ctrl+C",
                _ => "",
            },
            talk.held
        );
        if answer.end == End::Context {
            eprintln!(
                "the context is full: the answer breaks off here, and the conversation cannot go on. \
                 Start over with /new, or start ofa chat with a larger --ctx"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::argmax;

    const IM_END: u32 = 1;

    /// A vocabulary for tests: every character is a token, and so is each of the two marks.
    fn tokens(text: &str) -> Vec<u32> {
        text.replace("<|im_end|>", "\u{1}").replace("<|im_start|>", "\u{2}").chars().map(|c| c as u32).collect()
    }

    fn talk(n_ctx: usize) -> Talk {
        Talk::new(tokens(CHAT_START), tokens(CHAT_ANSWER_END), vec![IM_END], n_ctx)
    }

    /// How many tokens of a message the engine of the tests takes at once.
    const BATCH: usize = 16;

    /// Sends a message to a model that wants to say `reply` and nothing more. `context` is the
    /// engine's. Returns what was shown of the reply and what ended it.
    fn exchange(talk: &mut Talk, context: &mut Vec<u32>, message: &str, reply: &str, limit: usize) -> (String, End) {
        exchange_until(talk, context, message, reply, limit, usize::MAX)
    }

    /// The same with a user who stops the answer once the engine has been fed `patience` times.
    fn exchange_until(
        talk: &mut Talk,
        context: &mut Vec<u32>,
        message: &str,
        reply: &str,
        limit: usize,
        patience: usize,
    ) -> (String, End) {
        let mut reply = tokens(reply).into_iter().chain([IM_END]);
        let mut shown = String::new();
        let fed = std::cell::Cell::new(0);
        let feed = |tokens: &[u32], want_scores: bool| {
            fed.set(fed.get() + 1);
            assert!((1..=BATCH).contains(&tokens.len()));
            context.extend(tokens);
            Ok(want_scores.then(|| {
                let mut scores = vec![0.0; 128];
                scores[reply.next().unwrap() as usize] = 1.0;
                scores
            }))
        };
        let show = |token| shown.push(char::from_u32(token).unwrap());
        let stopped = || fed.get() >= patience;
        let answer = talk.answer(&tokens(&chat_message(message)), BATCH, limit, feed, argmax, show, stopped).unwrap();
        assert_eq!(answer.written, shown.len());
        if answer.end == End::Unsaid {
            context.truncate(talk.held);
        }
        assert_eq!(talk.held, context.len());
        (shown, answer.end)
    }

    /// How many times the engine is fed to read this many tokens.
    fn feeds(tokens: usize) -> usize {
        tokens.div_ceil(BATCH)
    }

    #[test]
    fn the_context_reads_like_the_whole_conversation() {
        let (mut talk, mut context) = (talk(1000), Vec::new());
        assert_eq!(exchange(&mut talk, &mut context, "I am Ann.", "Hello, Ann!", 99), ("Hello, Ann!".into(), End::Model));
        // an answer cut short, in the middle and after its first token
        assert_eq!(exchange(&mut talk, &mut context, "Who am I?", "You are Ann.", 7), ("You are".into(), End::Limit));
        assert_eq!(exchange(&mut talk, &mut context, "And you?", "A model.", 1), ("A".into(), End::Limit));
        // one that ends at the limit exactly, an empty one, and one that is not wanted at all
        assert_eq!(exchange(&mut talk, &mut context, "Yes?", "Yes", 3), ("Yes".into(), End::Limit));
        assert_eq!(exchange(&mut talk, &mut context, "Say nothing", "", 99), ("".into(), End::Model));
        assert_eq!(exchange(&mut talk, &mut context, "Hush", "What?", 0), ("".into(), End::Limit));
        assert_eq!(exchange(&mut talk, &mut context, "Bye", "Bye!", 99), ("Bye!".into(), End::Model));

        let mut whole = CHAT_START.to_string();
        for (message, answer) in [
            ("I am Ann.", "Hello, Ann!"),
            ("Who am I?", "You are"),
            ("And you?", "A"),
            ("Yes?", "Yes"),
            ("Say nothing", ""),
            ("Hush", ""),
            ("Bye", "Bye!"),
        ] {
            whole += &chat_message(message);
            whole += answer;
            whole += CHAT_ANSWER_END;
        }
        context.extend(&talk.owed);
        assert_eq!(context, tokens(&whole));
    }

    #[test]
    fn a_stopped_answer_stays_in_the_conversation_as_far_as_it_was_said() {
        let (mut talk, mut context) = (talk(1000), Vec::new());
        // stopped while the start and the first message are being read
        let first = talk.owed.len() + tokens(&chat_message("I am Ann.")).len();
        assert!(feeds(first) > 2);
        for patience in [1, 2, feeds(first)] {
            let end = exchange_until(&mut talk, &mut context, "I am Ann.", "Hello!", 99, patience);
            assert_eq!(end, ("".into(), End::Unsaid));
            assert!(context.is_empty());
        }
        // sent again, and stopped with three tokens said, the last of them not fed yet
        let patience = feeds(first) + 2;
        let end = exchange_until(&mut talk, &mut context, "I am Ann.", "Hello!", 99, patience);
        assert_eq!(end, ("Hel".into(), End::Stopped));
        // a message taken back leaves what the last answer owes to the next one
        assert_eq!(exchange_until(&mut talk, &mut context, "Oops", "What?", 99, 1), ("".into(), End::Unsaid));
        assert_eq!(exchange(&mut talk, &mut context, "Go on", "lo!", 99), ("lo!".into(), End::Model));

        let whole = run::chat_prompt("I am Ann.") + "Hel" + CHAT_ANSWER_END + &chat_message("Go on") + "lo!";
        assert_eq!(context, tokens(&whole));
    }

    #[test]
    fn a_full_context_ends_the_answer_and_the_conversation() {
        let message = tokens(&chat_message("Count"));
        // room for three tokens after the message
        let (mut talk, mut context) = (talk(tokens(CHAT_START).len() + message.len() + 3), Vec::new());
        assert!(talk.fits(&message));
        // the token that has no place in the context is still shown
        assert_eq!(exchange(&mut talk, &mut context, "Count", "123456789", 99), ("1234".into(), End::Context));
        assert_eq!(context.len(), talk.n_ctx);
        assert!(!talk.fits(&tokens("?")) && !talk.fits(&[]));

        // a new conversation has all of the context, and starts the way the first one did
        talk.restart();
        context.clear();
        assert!(talk.fits(&message));
        assert_eq!(exchange(&mut talk, &mut context, "Count", "12", 99), ("12".into(), End::Model));
        assert_eq!(context, tokens(&(run::chat_prompt("Count") + "12")));
    }

    #[test]
    fn a_message_fits_when_an_answer_can_follow() {
        let message = tokens(&chat_message("Hi"));
        let all = tokens(CHAT_START).len() + message.len();
        assert!(!talk(all).fits(&message));
        assert!(talk(all + 1).fits(&message));
    }

    #[test]
    fn commands_are_told_from_messages() {
        assert_eq!(understand("Hello there\r\n"), Line::Message("Hello there"));
        assert_eq!(understand("\u{feff}Привет!\n"), Line::Message("Привет!"));
        assert_eq!(understand("/new\r\n"), Line::New);
        assert_eq!(understand(" /exit \n"), Line::Exit);
        assert_eq!(understand("\r\n"), Line::Empty);
        assert_eq!(understand("/quit\n"), Line::Unknown("/quit"));
        // not commands
        assert_eq!(understand("/etc/hosts: what is it?"), Line::Message("/etc/hosts: what is it?"));
        assert_eq!(understand("/new or used?"), Line::Message("/new or used?"));
        assert_eq!(understand("what does /new do"), Line::Message("what does /new do"));
    }
}
