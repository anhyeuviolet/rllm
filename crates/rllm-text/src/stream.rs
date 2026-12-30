//! Turns tokens into text while they arrive: never half a character, never part of a stop string.
use crate::{Result, fail, tokenizer::Tokenizer};

pub struct TextStream {
    stop: Vec<String>,
    /// Bytes that may still become a character.
    bytes: Vec<u8>,
    /// Text that may still become a stop string.
    held: String,
    stopped: bool,
}

impl TextStream {
    pub fn new(stop: Vec<String>) -> Result<Self> {
        if stop.iter().any(String::is_empty) {
            return fail("a stop string must not be empty");
        }
        Ok(Self {
            stop,
            bytes: Vec::new(),
            held: String::new(),
            stopped: false,
        })
    }

    /// True once a stop string appeared. The text before it was returned, the rest is dropped.
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Adds one token and returns the text that is now certain.
    pub fn push(&mut self, tokenizer: &Tokenizer, id: u32) -> Result<String> {
        self.bytes.extend_from_slice(tokenizer.token_bytes(id)?);
        // Keep an unfinished character at the end. Bytes that can never be valid become U+FFFD,
        // as when the whole text is decoded at once.
        let mut complete = 0;
        while let Err(e) = std::str::from_utf8(&self.bytes[complete..]) {
            complete += e.valid_up_to();
            match e.error_len() {
                Some(bad) => complete += bad,
                None => {
                    let rest = self.bytes.split_off(complete);
                    let text = std::mem::replace(&mut self.bytes, rest);
                    return Ok(self.emit(&String::from_utf8_lossy(&text)));
                }
            }
        }
        let text = std::mem::take(&mut self.bytes);
        Ok(self.emit(&String::from_utf8_lossy(&text)))
    }

    /// Returns what was held back, after the last token.
    pub fn finish(&mut self) -> String {
        let text = std::mem::take(&mut self.bytes);
        let mut out = self.emit(&String::from_utf8_lossy(&text));
        if !self.stopped {
            out += &std::mem::take(&mut self.held);
        }
        out
    }

    fn emit(&mut self, text: &str) -> String {
        if self.stopped {
            return String::new();
        }
        self.held += text;
        if let Some(at) = self.stop.iter().filter_map(|s| self.held.find(s)).min() {
            self.stopped = true;
            self.held.truncate(at);
            return std::mem::take(&mut self.held);
        }
        let keep = self
            .held
            .char_indices()
            .map(|(at, _)| at)
            .find(|&at| self.stop.iter().any(|s| s.starts_with(&self.held[at..])));
        let rest = self.held.split_off(keep.unwrap_or(self.held.len()));
        std::mem::replace(&mut self.held, rest)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Finish {
    /// An end token or a stop string.
    Stop,
    /// The allowed number of tokens was reached.
    Length,
}

/// The answer so far, and when it ends.
pub struct Progress<'a> {
    end: &'a [u32],
    max_tokens: usize,
    text: TextStream,
    /// Every token taken, the end token included.
    pub tokens: Vec<u32>,
}

impl<'a> Progress<'a> {
    pub fn new(end: &'a [u32], max_tokens: usize, stop: Vec<String>) -> Result<Self> {
        Ok(Self {
            end,
            max_tokens,
            text: TextStream::new(stop)?,
            tokens: Vec::new(),
        })
    }

    /// Takes the next token. Returns the text that became certain and, at the end, why.
    pub fn push(&mut self, tokenizer: &Tokenizer, id: u32) -> Result<(String, Option<Finish>)> {
        self.tokens.push(id);
        if self.end.contains(&id) {
            return Ok((self.text.finish(), Some(Finish::Stop)));
        }
        let mut text = self.text.push(tokenizer, id)?;
        if self.tokens.len() < self.max_tokens || self.text.stopped() {
            return Ok((text, self.text.stopped().then_some(Finish::Stop)));
        }
        text += &self.text.finish();
        let finish = if self.text.stopped() {
            Finish::Stop
        } else {
            Finish::Length
        };
        Ok((text, Some(finish)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::tests::tiny;

    fn run(bytes: &[u8], stop: &[&str]) -> (Vec<String>, bool) {
        let t = tiny();
        let mut s = TextStream::new(stop.iter().map(|s| s.to_string()).collect()).unwrap();
        // In the tiny vocabulary every byte is its own token.
        let mut out: Vec<_> = bytes
            .iter()
            .map(|&b| s.push(&t, b.into()).unwrap())
            .collect();
        out.push(s.finish());
        (out, s.stopped())
    }

    #[test]
    fn characters_are_never_cut() {
        let text = "ệ🙂a漢";
        let (parts, _) = run(text.as_bytes(), &[]);
        assert_eq!(parts.concat(), text);
        assert!(parts.iter().all(|p| !p.contains('\u{fffd}')));
        // Broken input gives the same replacement characters as decoding it at once.
        for bad in [
            &b"a\xffb"[..],
            b"\xe1\xbb",
            b"\xf0\x9f\x99a\xe1\xbb\x87",
            b"\xc3\xc3\xa9",
        ] {
            assert_eq!(run(bad, &[]).0.concat(), String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn a_stop_string_across_tokens_is_not_shown() {
        let (parts, stopped) = run("một END hai".as_bytes(), &["END"]);
        assert_eq!((parts.concat().as_str(), stopped), ("một ", true));
        // A start that does not become the stop string is shown after all.
        let (parts, stopped) = run(b"xENxE", &["END"]);
        assert_eq!((parts.concat().as_str(), stopped), ("xENxE", false));
        assert_eq!(parts[1], "");
        // The earliest stop string wins, and overlapping starts are tried.
        assert_eq!(run(b"aabc", &["abc", "c"]).0.concat(), "a");
        assert!(TextStream::new(vec![String::new()]).is_err());
    }

    #[test]
    fn an_answer_ends_at_the_end_token_a_stop_string_or_the_limit() {
        let t = tiny();
        let run = |ids: &[u32], max, stop: &str| {
            let stop = stop.split_whitespace().map(String::from).collect();
            let mut p = Progress::new(&[262], max, stop).unwrap();
            let mut all = String::new();
            for &id in ids {
                let (text, finish) = p.push(&t, id).unwrap();
                all += &text;
                if let Some(finish) = finish {
                    return (all, Some(finish), p.tokens.len());
                }
            }
            (all, None, p.tokens.len())
        };
        // 97.. are the letters a.., 262 is the end token and 195 starts a two-byte character.
        assert_eq!(
            run(&[97, 98, 262, 99], 9, ""),
            ("ab".into(), Some(Finish::Stop), 3)
        );
        assert_eq!(
            run(&[97, 98, 99], 2, ""),
            ("ab".into(), Some(Finish::Length), 2)
        );
        assert_eq!(
            run(&[97, 98, 99, 100], 9, "bc"),
            ("a".into(), Some(Finish::Stop), 3)
        );
        // Text held back for a stop string is shown when the answer ends another way.
        assert_eq!(
            run(&[97, 98, 262], 9, "bc"),
            ("ab".into(), Some(Finish::Stop), 3)
        );
        assert_eq!(
            run(&[97, 98], 2, "bc"),
            ("ab".into(), Some(Finish::Length), 2)
        );
        assert_eq!(run(&[97, 98], 2, "b"), ("a".into(), Some(Finish::Stop), 2));
        assert_eq!(
            run(&[97, 195], 2, ""),
            ("a\u{fffd}".into(), Some(Finish::Length), 2)
        );
        assert_eq!(run(&[97], 9, ""), ("a".into(), None, 1));
    }
}
