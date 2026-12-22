//! Ctrl+C in a chat: it stops the answer and not the program, so the conversation is kept.
//!
//! The press reaches a program outside of what it is doing: on Windows on a thread of its own,
//! elsewhere as a signal in the middle of whatever runs. So a press only leaves a mark here,
//! and the chat looks at the mark between two tokens.

use std::sync::atomic::{AtomicU8, Ordering::SeqCst};

/// The chat waits for a message: there is nothing to stop.
const WAITING: u8 = 0;
/// An answer is being made.
const ANSWERING: u8 = 1;
/// An answer is being made and the user wants no more of it.
const STOPPING: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(WAITING);

/// What a press says to a user who has nothing to stop. They may want to leave, or their press
/// came just after the last token; ending the program would lose the conversation of the latter.
const NOTHING_TO_STOP: &str = "\nCtrl+C stops an answer, and there is none now; /exit leaves\n\n> ";

/// From here on Ctrl+C stops the answer that is being made.
pub fn answer_begins() {
    STATE.store(ANSWERING, SeqCst);
}

/// The answer is over, and the chat waits for a message.
pub fn answer_is_over() {
    STATE.store(WAITING, SeqCst);
}

/// Has the user asked to stop this answer?
pub fn pressed() -> bool {
    STATE.load(SeqCst) == STOPPING
}

/// Takes note of a press. Returns what to tell the user, if anything.
fn press() -> Option<&'static str> {
    match STATE.compare_exchange(ANSWERING, STOPPING, SeqCst, SeqCst) {
        Err(WAITING) => Some(NOTHING_TO_STOP),
        // a press more while the answer is stopping changes nothing
        _ => None,
    }
}

/// Takes Ctrl+C over from the system, which would end the program. Says whether it worked.
#[cfg(windows)]
pub fn take_over() -> bool {
    const CTRL_C_EVENT: u32 = 0;
    unsafe extern "system" fn on_event(event: u32) -> i32 {
        if event != CTRL_C_EVENT {
            return 0; // Ctrl+Break and a closed window end the program as ever
        }
        if let Some(text) = press() {
            eprint!("{text}");
        }
        1
    }
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
    }
    // The second call is for a program started by one that has switched Ctrl+C off, which is
    // inherited: without it the press would never come here.
    unsafe { SetConsoleCtrlHandler(Some(on_event), 1) != 0 && SetConsoleCtrlHandler(None, 0) != 0 }
}

/// Takes Ctrl+C over from the system, which would end the program. Says whether it worked.
#[cfg(unix)]
pub fn take_over() -> bool {
    use std::ffi::c_void;
    const SIGINT: i32 = 2;
    const SIG_ERR: usize = usize::MAX;
    const STDERR: i32 = 2;
    unsafe extern "C" {
        fn signal(number: i32, handler: extern "C" fn(i32)) -> usize;
        fn write(file: i32, bytes: *const c_void, count: usize) -> isize;
    }
    extern "C" fn on_signal(_: i32) {
        if let Some(text) = press() {
            // eprint! takes a lock, which the interrupted code may be holding
            unsafe { write(STDERR, text.as_ptr().cast(), text.len()) };
        }
    }
    unsafe { signal(SIGINT, on_signal) != SIG_ERR }
}

#[cfg(not(any(windows, unix)))]
pub fn take_over() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_press_stops_the_answer_it_falls_into_and_no_other() {
        assert!(press().is_some() && !pressed(), "there is no answer to stop yet");
        answer_begins();
        assert!(!pressed(), "a press before the answer does not stop it");
        assert!(press().is_none() && pressed());
        assert!(press().is_none() && pressed(), "a second press changes nothing");
        answer_is_over();
        assert!(!pressed() && press().is_some());
        answer_begins();
        assert!(!pressed(), "the next answer starts afresh");
        answer_is_over();
    }
}
