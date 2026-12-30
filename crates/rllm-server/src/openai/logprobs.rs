//! `logprobs` as vLLM `3c944dca` writes them: `_create_chat_logprobs` and
//! `_create_completion_logprobs` of its `serving.py`, and the text of each token as
//! `vllm/v1/engine/logprobs.py` finds it.
//!
//! Follows code of vLLM, Apache-2.0: see `THIRD_PARTY_NOTICES.md`.
use crate::{parser::Source, reply::Origin};
use rllm_text::{scores::Scores, tokenizer::Tokenizer};
use serde_json::{Map, Value, json};
use std::{collections::VecDeque, ops::Range, sync::Arc};

/// Tokens before one that its text may need: a character has four bytes at most.
const CONTEXT: usize = 4;
const HALF: char = '\u{FFFD}';

/// The log probabilities of one answer, slice by slice.
pub struct Logprobs {
    tokenizer: Arc<Tokenizer>,
    /// How many of the likeliest tokens the request asks for.
    top: usize,
    /// The last tokens of the answer.
    recent: Vec<u32>,
    /// Characters of the tokens so far, for `text_offset`.
    offset: usize,
}

impl Logprobs {
    pub fn new(tokenizer: Arc<Tokenizer>, top: usize) -> Self {
        Self {
            tokenizer,
            top,
            recent: Vec::new(),
            offset: 0,
        }
    }

    fn decode(&self, ids: &[u32]) -> String {
        // Fails only for a token that there is not, and those come from the logits.
        self.tokenizer.decode(ids).unwrap_or_default()
    }

    /// The text of a token after those of the answer so far. One that ends in the middle of a
    /// character has none, and the one that completes it has all of it (`_correct_decoded_token`).
    fn text(&self, id: u32) -> String {
        let alone = self.decode(&[id]);
        if !alone.ends_with(HALF) {
            return alone;
        }
        for n in 1..=self.recent.len() {
            let context = &self.recent[self.recent.len() - n..];
            let whole = self.decode(&[context, &[id]].concat());
            if whole.ends_with(HALF) {
                continue;
            }
            // The tokens right before that hold parts of a character gave no text themselves.
            let parts = context.iter().rev();
            let parts = parts.take_while(|&&t| self.decode(&[t]).ends_with(HALF));
            let before = self.decode(&context[..n - parts.count()]);
            let same = |(a, b): &(char, char)| a == b;
            let known = before.chars().zip(whole.chars()).take_while(same).count();
            return whole.chars().skip(known).collect();
        }
        String::new()
    }

    /// The drawn token first, then the likeliest without it.
    fn candidates(scores: &Scores) -> impl Iterator<Item = (u32, f32)> {
        let others = scores.top.iter().filter(|t| t.0 != scores.id);
        std::iter::once((scores.id, scores.logprob)).chain(others.copied())
    }

    fn drawn(&mut self, id: u32) {
        if self.recent.len() == CONTEXT {
            self.recent.remove(0);
        }
        self.recent.push(id);
    }

    /// `logprobs` of a choice of `/v1/chat/completions`.
    pub fn chat(&mut self, scores: Vec<Scores>) -> Value {
        let mut content = Vec::with_capacity(scores.len());
        for scores in scores {
            let entry = |(id, logprob): (u32, f32)| {
                let token = self.text(id);
                json!({"token": token, "logprob": number(logprob), "bytes": token.as_bytes()})
            };
            let top: Vec<Value> = Self::candidates(&scores)
                .take(self.top)
                .map(entry)
                .collect();
            let mut one = entry((scores.id, scores.logprob));
            one["top_logprobs"] = json!(top);
            content.push(one);
            self.drawn(scores.id);
        }
        json!({"content": content})
    }

    /// `logprobs` of a choice of `/v1/completions`.
    pub fn completion(&mut self, scores: Vec<Scores>) -> Value {
        let (mut offsets, mut logprobs) = (Vec::new(), Vec::new());
        let (mut tokens, mut tops) = (Vec::new(), Vec::new());
        for scores in scores {
            let token = self.text(scores.id);
            let mut top = Map::new();
            // The drawn one and as many as were asked for, which are one more if it is not one of
            // them. Of several with the same text the likeliest stays.
            for (id, logprob) in Self::candidates(&scores).take(self.top + 1) {
                let logprob = number(logprob);
                let known = top.entry(self.text(id)).or_insert_with(|| json!(logprob));
                if known.as_f64().is_some_and(|known| logprob > known) {
                    *known = json!(logprob);
                }
            }
            offsets.push(self.offset);
            self.offset += token.chars().count();
            logprobs.push(number(scores.logprob));
            tokens.push(token);
            tops.push(Value::Object(top));
            self.drawn(scores.id);
        }
        json!({"text_offset": offsets, "token_logprobs": logprobs, "tokens": tokens,
               "top_logprobs": tops})
    }
}

/// The log probabilities of the messages of an answer, for `/v1/responses`. Its reasoning, its
/// calls and the token that ends it are items of their own there or none, and have no place for
/// them. A stream of vLLM leaves them out so too, while a whole answer of it lists all tokens
/// (`_make_response_output_items`).
pub struct MessageLogprobs {
    all: Logprobs,
    /// Tokens whose text the parser still holds or did not get yet, and where it is.
    waiting: VecDeque<(Range<usize>, Scores)>,
    /// Bytes of content so far.
    content: usize,
}

impl MessageLogprobs {
    pub fn new(tokenizer: Arc<Tokenizer>, top: usize) -> Self {
        Self {
            all: Logprobs::new(tokenizer, top),
            waiting: VecDeque::new(),
            content: 0,
        }
    }

    /// Takes the next tokens, and where the content that came with them is from. Gives the tokens
    /// that are in that content, some of them of slices before, each with the place in all content
    /// where its text begins there.
    pub fn next(&mut self, scores: Vec<Scores>, origin: &Origin) -> Vec<(usize, Value)> {
        let spans = origin.spans.iter().cloned();
        let placed = scores.into_iter().zip(spans);
        self.waiting
            .extend(placed.filter_map(|(scores, span)| Some((span?, scores))));
        let (mut places, mut own) = (Vec::new(), Vec::new());
        for Source { len, from } in &origin.sources.all {
            while let Some((span, scores)) = pop_if(&mut self.waiting, |(s, _)| s.start < from.end)
            {
                // Without text of its own it goes with the one that completes its character.
                if span.end.max(span.start + 1) > from.start {
                    places.push(self.content + span.start.saturating_sub(from.start));
                    own.push(scores);
                }
            }
            self.content += len;
        }
        let behind = origin.sources.behind;
        let over = |(span, _): &(Range<usize>, Scores)| span.end.max(span.start + 1) <= behind;
        while pop_if(&mut self.waiting, over).is_some() {}
        match self.all.chat(own)["content"].take() {
            Value::Array(all) => places.into_iter().zip(all).collect(),
            _ => Vec::new(),
        }
    }
}

/// Takes the first of a queue if it is one of these.
pub fn pop_if<T>(queue: &mut VecDeque<T>, one: impl FnOnce(&T) -> bool) -> Option<T> {
    match queue.front().is_some_and(one) {
        true => queue.pop_front(),
        false => None,
    }
}

/// JSON has no infinity: a token that could not come has the least that OpenAI gives.
fn number(logprob: f32) -> f64 {
    f64::from(logprob).max(-9999.)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::served::tokenizer::tokenizer as bytes;

    fn scores(id: u8, logprob: f32, top: &[(u8, f32)]) -> Scores {
        Scores {
            id: id.into(),
            logprob,
            top: top.iter().map(|&(id, x)| (id.into(), x)).collect(),
        }
    }

    #[test]
    fn a_character_of_several_tokens_belongs_to_the_last() {
        let mut out = Logprobs::new(bytes(), 1);
        let text = "aộ😀b";
        let all = text
            .bytes()
            .map(|b| scores(b, -0.5, &[(b, -0.5)]))
            .collect();
        let all = out.chat(all);
        let tokens: Vec<_> = all["content"].as_array().unwrap().iter().collect();
        let texts: Vec<&str> = tokens
            .iter()
            .map(|t| t["token"].as_str().unwrap())
            .collect();
        assert_eq!(texts, ["a", "", "", "ộ", "", "", "", "😀", "b"]);
        assert_eq!(texts.concat(), text);
        assert_eq!(tokens[1]["bytes"], json!([]));
        assert_eq!(tokens[3]["bytes"], json!("ộ".as_bytes()));
        // The same in slices of any size, and a character that never ends has no text.
        for size in 1..5 {
            let mut out = Logprobs::new(bytes(), 1);
            let all: Vec<u8> = text.bytes().collect();
            let mut got = Vec::new();
            for slice in all.chunks(size) {
                let slice = slice.iter().map(|&b| scores(b, -0.5, &[])).collect();
                let slice = out.chat(slice);
                got.extend(slice["content"].as_array().unwrap().clone());
            }
            let got: Vec<&str> = got.iter().map(|t| t["token"].as_str().unwrap()).collect();
            assert_eq!(got, texts);
        }
        let half =
            Logprobs::new(bytes(), 0).chat(vec![scores(0xe1, -1., &[]), scores(b'x', -1., &[])]);
        assert_eq!(half["content"][0]["token"], "");
        assert_eq!(half["content"][1]["token"], "x");
    }

    #[test]
    fn the_drawn_token_comes_first_and_the_count_is_that_of_vllm() {
        let top = [(b'a', -0.1), (b'b', -2.), (b'c', -3.)];
        // One of the likeliest, and one that is not.
        for (id, logprob, chat, text) in [(b'b', -2., "bac", "bac"), (b'z', -9., "zab", "zabc")] {
            let of = || vec![scores(id, logprob, &top)];
            let got = Logprobs::new(bytes(), 3).chat(of());
            let one = &got["content"][0];
            let names: Vec<_> = one.as_object().unwrap().keys().collect();
            assert_eq!(names, ["token", "logprob", "bytes", "top_logprobs"]);
            assert_eq!(one["logprob"], json!(f64::from(logprob)));
            let tokens = one["top_logprobs"].as_array().unwrap().iter();
            let tokens: String = tokens.map(|t| t["token"].as_str().unwrap()).collect();
            assert_eq!(tokens, chat);
            let got = Logprobs::new(bytes(), 3).completion(of());
            let names: Vec<_> = got.as_object().unwrap().keys().collect();
            assert_eq!(
                names,
                ["text_offset", "token_logprobs", "tokens", "top_logprobs"]
            );
            let tokens = got["top_logprobs"][0].as_object().unwrap().keys();
            assert_eq!(tokens.cloned().collect::<String>(), text);
        }
        // None asked for: the drawn one alone, which chat leaves out here.
        let of = || vec![scores(b'a', -0.1, &[])];
        let chat = Logprobs::new(bytes(), 0).chat(of());
        assert_eq!(chat["content"][0]["top_logprobs"], json!([]));
        let text = Logprobs::new(bytes(), 0).completion(of());
        assert_eq!(text["top_logprobs"], json!([{"a": f64::from(-0.1f32)}]));
    }

    #[test]
    fn a_completion_counts_characters_and_keeps_the_likeliest_of_a_text() {
        let mut out = Logprobs::new(bytes(), 3);
        let first = out.completion("é".bytes().map(|b| scores(b, -1., &[])).collect());
        assert_eq!(first["tokens"], json!(["", "é"]));
        assert_eq!(first["text_offset"], json!([0, 0]));
        // Two parts of characters have no text either: one entry, the better one.
        let top = [(0xe1, -0.5), (0xf0, -0.25), (b'k', -4.)];
        let next = out.completion(vec![scores(b'k', -4., &top)]);
        assert_eq!(next["text_offset"], json!([1]));
        assert_eq!(next["top_logprobs"], json!([{"k": -4.0, "": -0.25}]));
        let never = out.completion(vec![scores(b'q', f32::NEG_INFINITY, &[])]);
        assert_eq!(never["token_logprobs"], json!([-9999.0]));
        assert_eq!(never["text_offset"], json!([2]));
        // A control token has its name.
        let end = Scores {
            id: bytes().special("<|im_end|>").unwrap(),
            logprob: -0.5,
            top: Vec::new(),
        };
        assert_eq!(out.completion(vec![end])["tokens"], json!(["<|im_end|>"]));
    }
}
