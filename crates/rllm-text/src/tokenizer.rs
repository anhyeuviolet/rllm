//! The BPE tokenizer of `tokenization_qwen4.py`: the tiktoken algorithm over `tiktoken.model`.
//!
//! Follows code of the Qwen team, Apache-2.0: see `THIRD_PARTY_NOTICES.md`.
use crate::{Error, Result, constrain::Vocabulary, fail};
use base64::{Engine, prelude::BASE64_STANDARD};
use fancy_regex::Regex;
use serde::Deserialize;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    path::Path,
    sync::{Arc, OnceLock},
};

const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);
const SPECIAL_SLOTS: usize = 276;
pub const VOCAB: usize = 248_320;

pub struct Tokenizer {
    pattern: Regex,
    ranks: HashMap<Vec<u8>, u32>,
    /// Bytes of every token ID, special tokens included.
    bytes: Vec<Vec<u8>>,
    special: HashMap<String, u32>,
    /// What [`Self::vocabulary`] made.
    vocabulary: OnceLock<Arc<Vocabulary>>,
}

#[derive(Deserialize)]
struct Config {
    added_tokens_decoder: HashMap<String, Added>,
}
#[derive(Deserialize)]
struct Added {
    content: String,
}

impl Tokenizer {
    /// Reads `tiktoken.model` and the special token names in `tokenizer_config.json`.
    pub fn load(checkpoint: &Path) -> Result<Self> {
        let read = |name: &str| {
            let path = checkpoint.join(name);
            std::fs::read_to_string(&path).map_err(|e| Error(format!("{}: {e}", path.display())))
        };
        let config: Config = serde_json::from_str(&read("tokenizer_config.json")?)
            .map_err(|e| Error(format!("tokenizer_config.json: {e}")))?;
        let names = config
            .added_tokens_decoder
            .into_iter()
            .map(|(id, token)| match id.parse() {
                Ok(id) => Ok((id, token.content)),
                Err(_) => fail(format!("bad token ID {id:?}")),
            })
            .collect::<Result<_>>()?;
        Self::new(&read("tiktoken.model")?, &names)
    }

    fn new(model: &str, names: &HashMap<usize, String>) -> Result<Self> {
        let mut bytes = Vec::new();
        for (i, line) in model.lines().filter(|l| !l.is_empty()).enumerate() {
            let parsed = line.split_once(' ').and_then(|(token, rank)| {
                Some((
                    BASE64_STANDARD.decode(token).ok()?,
                    rank.parse::<usize>().ok()?,
                ))
            });
            match parsed {
                Some((token, rank)) if rank == i && !token.is_empty() => bytes.push(token),
                _ => return fail(format!("tiktoken.model line {}: {line:?}", i + 1)),
            }
        }
        let ranks: HashMap<_, _> = bytes.iter().cloned().zip(0..).collect();
        if ranks.len() != bytes.len() || (0..=255u8).any(|b| !ranks.contains_key(&[b][..])) {
            return fail("tiktoken.model has a duplicate token or misses a byte");
        }
        let mut special = HashMap::new();
        for id in bytes.len()..bytes.len() + SPECIAL_SLOTS {
            let name = names
                .get(&id)
                .cloned()
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            // `encode` looks for special tokens only where the text has a '<'.
            if !name.starts_with('<') {
                return fail(format!("special token {name:?} does not start with '<'"));
            }
            bytes.push(name.clone().into_bytes());
            if special.insert(name, id as u32).is_some() {
                return fail(format!("special token {id} repeats a name"));
            }
        }
        Ok(Self {
            pattern: Regex::new(PATTERN).map_err(|e| Error(e.to_string()))?,
            ranks,
            bytes,
            special,
            vocabulary: OnceLock::new(),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.bytes.len()
    }

    /// The bytes of every token but the control tokens, in the order of their IDs from 0 on.
    pub fn ordinary(&self) -> impl Iterator<Item = &[u8]> {
        self.bytes[..self.ranks.len()].iter().map(Vec::as_slice)
    }

    /// The tokens as answers with a grammar need them. Made at the first call, which takes some
    /// tenths of a second: not one for the engine thread.
    pub fn vocabulary(&self) -> &Arc<Vocabulary> {
        self.vocabulary
            .get_or_init(|| Arc::new(Vocabulary::new(self)))
    }

    /// The ID of a control token such as `<|im_end|>`.
    pub fn special(&self, name: &str) -> Option<u32> {
        self.special.get(name).copied()
    }

    /// With `allow_special` false, text that looks like a control token stays plain bytes.
    pub fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut plain = 0;
        if allow_special {
            let mut at = 0;
            while let Some(step) = text[at..].find('<') {
                at += step;
                let found = self
                    .special
                    .iter()
                    .filter(|(name, _)| text[at..].starts_with(name.as_str()))
                    .max_by_key(|(name, _)| name.len());
                if let Some((name, &id)) = found {
                    self.encode_plain(&text[plain..at], &mut ids)?;
                    ids.push(id);
                    at += name.len();
                    plain = at;
                } else {
                    at += 1;
                }
            }
        }
        self.encode_plain(&text[plain..], &mut ids)?;
        Ok(ids)
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        for piece in self.pattern.find_iter(text) {
            let piece = piece.map_err(|e| Error(e.to_string()))?.as_str().as_bytes();
            match self.ranks.get(piece) {
                Some(&id) => ids.push(id),
                None => self.merge(piece, ids),
            }
        }
        Ok(())
    }

    /// Merges the pair with the lowest rank, leftmost first, until no pair is a token. A heap
    /// keeps a long run of letters or blanks from taking quadratic time.
    fn merge(&self, piece: &[u8], ids: &mut Vec<u32>) {
        let n = piece.len();
        // end[i] is where the part that starts at i ends, 0 once it was merged to the left.
        let mut end: Vec<usize> = (1..=n).collect();
        let mut previous: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let pair = |end: &[usize], i: usize| {
            let stop = *end.get(end[i])?;
            Some((Reverse((*self.ranks.get(&piece[i..stop])?, i)), stop))
        };
        let mut heap: BinaryHeap<_> = (0..n).filter_map(|i| pair(&end, i)).collect();
        while let Some((Reverse((_, i)), stop)) = heap.pop() {
            let middle = end[i];
            // A pair is stale once either side changed.
            if middle == 0 || middle >= n || end[middle] != stop {
                continue;
            }
            end[i] = stop;
            end[middle] = 0;
            if stop < n {
                previous[stop] = i;
            }
            heap.extend(pair(&end, i));
            if previous[i] < n {
                heap.extend(pair(&end, previous[i]));
            }
        }
        let mut i = 0;
        while i < n {
            ids.push(self.ranks[&piece[i..end[i]]]);
            i = end[i];
        }
    }

    /// The bytes of one token. They may end inside a UTF-8 character.
    pub fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        match self.bytes.get(id as usize) {
            Some(bytes) => Ok(bytes),
            None => fail(format!("token ID {id} is outside the vocabulary")),
        }
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// All single bytes plus a few merges, then the special slots.
    pub(crate) fn tiny() -> Tokenizer {
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        for t in ["ab", "bc", "abc", "aa", "aaaa", " a"] {
            tokens.push(t.into());
        }
        let model: String = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{} {i}\n", BASE64_STANDARD.encode(t)))
            .collect();
        let names = [(262, "<|im_end|>".into()), (263, "<think>".into())].into();
        Tokenizer::new(&model, &names).unwrap()
    }

    #[test]
    fn merges_lowest_rank_first_and_leftmost() {
        let t = tiny();
        let plain = |s: &str| t.encode(s, false).unwrap();
        assert_eq!(plain("abc"), [258]);
        assert_eq!(plain("abcd"), [258, 100]);
        assert_eq!(plain("aaa"), [259, 97]);
        assert_eq!(plain("aaaaaa"), [260, 259]);
        assert_eq!(plain("bab"), [98, 256]);
        assert_eq!(plain(""), [0u32; 0]);
        let long = "a".repeat(100_001);
        let ids = plain(&long);
        assert_eq!(ids.len(), 25_001);
        assert_eq!(t.decode(&ids).unwrap(), long);
    }

    #[test]
    fn control_tokens_are_recognized_only_when_allowed() {
        let t = tiny();
        let text = "<ab<|im_end|><|im_en<think>";
        let ids = t.encode(text, true).unwrap();
        assert_eq!(ids.iter().filter(|&&i| i == 262 || i == 263).count(), 2);
        assert!(t.encode(text, false).unwrap().iter().all(|&i| i < 262));
        for allow in [true, false] {
            let ids = t.encode(text, allow).unwrap();
            assert_eq!(t.decode(&ids).unwrap(), text);
        }
        assert_eq!(t.special("<|reserved_token_300|>"), Some(300));
        assert!(t.decode(&[99_999]).is_err());
    }

    #[test]
    fn a_damaged_vocabulary_is_refused() {
        for model in ["", "YQ== 1\n", "YQ==\n", "*** 0\n"] {
            assert!(Tokenizer::new(model, &HashMap::new()).is_err(), "{model:?}");
        }
    }
}
