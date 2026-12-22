//! Byte-level BPE tokenizer (the "gpt2" tokenizer model of GGUF) with the "qwen2" pre-tokenizer.
//!
//! Text is cut into words by the pre-tokenizer, each word becomes a list of byte symbols, and
//! adjacent symbols are merged in the order the model's merge table ranks them. Special tokens
//! such as <|im_start|> are matched literally before any of that.

use crate::gguf::{Gguf, Value};
use crate::gpu::Res;
use std::collections::HashMap;

const TYPE_CONTROL: u64 = 3;
const TYPE_USER_DEFINED: u64 = 4;

pub struct Tokenizer {
    /// Token text as stored in the model: for ordinary tokens every byte is written as one
    /// printable character (GPT-2 byte mapping), for special tokens it is the literal text.
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    /// "left right" -> rank; a lower rank merges first.
    ranks: HashMap<String, u32>,
    /// Special tokens, longest text first.
    special: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
}

/// The GPT-2 mapping: printable bytes map to themselves, the rest to U+0100 and up.
fn byte_mapping() -> [char; 256] {
    let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..256u32 {
        table[b as usize] = if printable(b) {
            char::from_u32(b).unwrap()
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        };
    }
    table
}

// Character classes of the pre-tokenizer. The reference uses the Unicode general categories
// L and N; Rust's standard library offers the Alphabetic and Numeric properties, which differ
// only for a few rare characters (combining marks, letter-like numerals).
fn is_number(c: char) -> bool {
    c.is_numeric()
}
fn is_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}
fn is_space(c: char) -> bool {
    c.is_whitespace()
}
fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}
fn is_other(c: char) -> bool {
    !is_space(c) && !is_letter(c) && !is_number(c)
}

/// How many characters the next word takes, starting at `i`. Follows, alternative by alternative:
/// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
///  ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
fn word_len(chars: &[char], i: usize) -> usize {
    let n = chars.len();
    let c = chars[i];

    // English contractions
    if c == '\'' && i + 1 < n {
        let a = chars[i + 1].to_ascii_lowercase();
        if matches!(a, 's' | 't' | 'm' | 'd') {
            return 2;
        }
        if i + 2 < n {
            let b = chars[i + 2].to_ascii_lowercase();
            if matches!((a, b), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                return 3;
            }
        }
    }

    // letters, with at most one leading character that is not a letter, digit or line break
    let start = if !is_newline(c) && !is_letter(c) && !is_number(c) && i + 1 < n && is_letter(chars[i + 1]) {
        i + 1
    } else {
        i
    };
    if is_letter(chars[start]) {
        let mut end = start;
        while end < n && is_letter(chars[end]) {
            end += 1;
        }
        return end - i;
    }

    // one digit at a time
    if is_number(c) {
        return 1;
    }

    // punctuation and symbols, with an optional leading space and trailing line breaks
    let start = if c == ' ' && i + 1 < n && is_other(chars[i + 1]) { i + 1 } else { i };
    if is_other(chars[start]) {
        let mut end = start;
        while end < n && is_other(chars[end]) {
            end += 1;
        }
        while end < n && is_newline(chars[end]) {
            end += 1;
        }
        return end - i;
    }

    // whitespace
    let mut end = i;
    while end < n && is_space(chars[end]) {
        end += 1;
    }
    if end == i {
        return 1; // cannot happen: every character is a letter, a digit, whitespace or "other"
    }
    // \s*[\r\n]+ : up to and including the last line break of the run
    if let Some(last) = (i..end).rev().find(|&p| is_newline(chars[p])) {
        return last + 1 - i;
    }
    // \s+(?!\S) : the whole run at the end of the text, otherwise all but its last character
    if end == n {
        return end - i;
    }
    if end - i >= 2 {
        return end - i - 1;
    }
    1
}

impl Tokenizer {
    pub fn load(gguf: &Gguf) -> Res<Self> {
        let model = gguf.text("tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(format!("tokenizer model \"{model}\" is not supported yet (only gpt2-style BPE)"));
        }
        let pre = gguf.meta.get("tokenizer.ggml.pre").and_then(Value::as_str).unwrap_or("default");
        if pre != "qwen2" {
            return Err(format!("pre-tokenizer \"{pre}\" is not supported yet (only qwen2)"));
        }

        let list = |key: &str| -> Res<&[Value]> {
            gguf.meta.get(key).and_then(Value::as_array).ok_or_else(|| format!("the model file has no list {key}"))
        };
        let mut tokens = Vec::new();
        for item in list("tokenizer.ggml.tokens")? {
            tokens.push(item.as_str().ok_or("a token is not valid text")?.to_string());
        }
        if tokens.is_empty() || tokens.len() > u32::MAX as usize {
            return Err("the vocabulary size is invalid".into());
        }
        let types: Vec<u64> = match gguf.meta.get("tokenizer.ggml.token_type").and_then(Value::as_array) {
            Some(items) => items.iter().map(|v| v.as_u64().unwrap_or(1)).collect(),
            None => vec![1; tokens.len()],
        };
        if types.len() != tokens.len() {
            return Err("token types do not match the vocabulary".into());
        }

        let mut ids = HashMap::with_capacity(tokens.len());
        for (id, text) in tokens.iter().enumerate() {
            ids.entry(text.clone()).or_insert(id as u32);
        }
        let mut ranks = HashMap::new();
        for (rank, item) in list("tokenizer.ggml.merges")?.iter().enumerate() {
            let line = item.as_str().ok_or("a merge rule is not valid text")?;
            ranks.entry(line.to_string()).or_insert(rank as u32);
        }

        let mut special: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(id, text)| matches!(types[*id], TYPE_CONTROL | TYPE_USER_DEFINED) && !text.is_empty())
            .map(|(id, text)| (text.clone(), id as u32))
            .collect();
        special.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let byte_to_char = byte_mapping();
        let char_to_byte = byte_to_char.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        let token_id = |key: &str| {
            gguf.meta.get(key).and_then(Value::as_u64).filter(|id| (*id as usize) < tokens.len()).map(|id| id as u32)
        };
        Ok(Self {
            bos: token_id("tokenizer.ggml.bos_token_id"),
            eos: token_id("tokenizer.ggml.eos_token_id"),
            add_bos: gguf.meta.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool).unwrap_or(false),
            tokens,
            ids,
            ranks,
            special,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn id_of(&self, text: &str) -> Option<u32> {
        self.ids.get(text).copied()
    }

    /// Text to token ids. Special tokens written out in the text become their single token.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.add_bos {
            out.extend(self.bos);
        }
        out.extend(self.encode_more(text));
        out
    }

    /// The same for a text that goes on from an earlier one: without the token some models
    /// want in front of everything.
    pub fn encode_more(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // the earliest special token in the rest of the text; the longest one wins a tie
            let mut found: Option<(usize, &str, u32)> = None;
            for (special, id) in &self.special {
                if let Some(at) = rest.find(special.as_str()) {
                    if found.is_none_or(|(best, _, _)| at < best) {
                        found = Some((at, special, *id));
                    }
                }
            }
            match found {
                Some((at, special, id)) => {
                    self.encode_plain(&rest[..at], &mut out);
                    out.push(id);
                    rest = &rest[at + special.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let len = word_len(&chars, i);
            let word: String = chars[i..i + len].iter().collect();
            self.encode_word(&word, out);
            i += len;
        }
    }

    fn encode_word(&self, word: &str, out: &mut Vec<u32>) {
        let mut symbols: Vec<String> = word.bytes().map(|b| self.byte_to_char[b as usize].to_string()).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&rank) = self.ranks.get(&format!("{} {}", symbols[i], symbols[i + 1])) {
                    if best.is_none_or(|(lowest, _)| rank < lowest) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, at)) = best else { break };
            let left = symbols[at].clone();
            let right = symbols[at + 1].clone();
            let mut merged = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == left && symbols[i + 1] == right {
                    merged.push(format!("{left}{right}"));
                    i += 2;
                } else {
                    merged.push(std::mem::take(&mut symbols[i]));
                    i += 1;
                }
            }
            symbols = merged;
        }
        for symbol in symbols {
            match self.ids.get(&symbol) {
                Some(id) => out.push(*id),
                None => {
                    // no token for the merged piece: fall back to its single bytes
                    for c in symbol.chars() {
                        if let Some(id) = self.ids.get(&c.to_string()) {
                            out.push(*id);
                        }
                    }
                }
            }
        }
    }

    /// The raw bytes one token stands for. Several tokens may be needed to finish one character.
    pub fn bytes_of(&self, id: u32) -> Vec<u8> {
        let Some(text) = self.tokens.get(id as usize) else {
            return Vec::new();
        };
        if self.special.iter().any(|(_, special)| *special == id) {
            return text.as_bytes().to_vec();
        }
        let mut bytes = Vec::with_capacity(text.len());
        for c in text.chars() {
            match self.char_to_byte.get(&c) {
                Some(b) => bytes.push(*b),
                None => bytes.extend(c.to_string().as_bytes()),
            }
        }
        bytes
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|id| self.bytes_of(*id)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let len = word_len(&chars, i);
            out.push(chars[i..i + len].iter().collect());
            i += len;
        }
        out
    }

    #[test]
    fn byte_mapping_matches_gpt2() {
        let table = byte_mapping();
        assert_eq!(table[b'A' as usize], 'A');
        assert_eq!(table[b' ' as usize], '\u{120}'); // Ġ
        assert_eq!(table[b'\n' as usize], '\u{10A}'); // Ċ
        assert_eq!(table[0], '\u{100}');
        assert_eq!(table[173], '\u{143}');
        let mut seen: Vec<char> = table.to_vec();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 256);
    }

    #[test]
    fn splits_like_the_reference_pattern() {
        assert_eq!(words("Hello world"), ["Hello", " world"]);
        assert_eq!(words("don't stop"), ["don", "'t", " stop"]);
        assert_eq!(words("we'll"), ["we", "'ll"]);
        assert_eq!(words("abc 123"), ["abc", " ", "1", "2", "3"]);
        assert_eq!(words("a, b"), ["a", ",", " b"]);
        assert_eq!(words("x = y;\n"), ["x", " =", " y", ";\n"]);
        assert_eq!(words("line\n\nnext"), ["line", "\n\n", "next"]);
        assert_eq!(words("a   b"), ["a", "  ", " b"]);
        assert_eq!(words("end  "), ["end", "  "]);
        assert_eq!(words("a \n b"), ["a", " \n", " b"]);
        assert_eq!(words("Привет, мир!"), ["Привет", ",", " мир", "!"]);
        assert_eq!(words("  !"), [" ", " !"]);
    }

    #[test]
    fn every_character_is_consumed() {
        let text = "Tab\there — «кавычки» 你好 1½ 'S 'x\r\n  \u{a0}end";
        assert_eq!(words(text).concat(), text);
    }
}
