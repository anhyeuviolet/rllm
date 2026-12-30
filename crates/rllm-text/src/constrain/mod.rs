//! Answers that fit a JSON Schema, or that are calls of the tools of a request.
//!
//! A schema becomes a [`Grammar`] once, off the engine thread and within the limits below. A
//! [`Matcher`] follows one answer through it byte by byte and says which tokens may come next, as
//! a [`TokenMask`](crate::mask::TokenMask). Two things hold by construction and are tested:
//!
//! * what is written fits the schema, though not all that fits can be written: the fields of an
//!   object come in the order of the schema, and an object that lists its fields and does not say
//!   `additionalProperties` gets no others;
//! * there is always a way on to the end: whatever leads nowhere was taken out or is not entered.
//!
//! What a schema asks for that is not supported is refused with its name and its place.
mod calls;
mod crowds;
mod dfa;
mod matcher;
mod meter;
mod numbers;
mod program;
mod regex;
mod schema;
#[cfg(test)]
mod tests;
mod vocabulary;

pub use calls::{CallTokens, Calls};
pub use limits::MAX_WORK;
pub use matcher::Matcher;
pub use vocabulary::Vocabulary;

/// What a grammar may take. A schema that needs more is refused.
mod limits {
    use std::time::Duration;

    /// Values in the schemas of a request, and bytes of the texts and names in them.
    pub const MAX_PARTS: usize = 200_000;
    pub const MAX_TEXT: usize = 4 << 20;
    /// Steps to make a grammar, and the clock behind them. It is not the time of the engine
    /// thread, but of one of the few places to read a body.
    pub const MAX_BUILD: usize = 60_000_000;
    /// A debug build is many times slower, and slower still beside other tests. `constrain_build.rs`
    /// gives it 4 seconds.
    pub const MAX_TIME: Duration = Duration::from_secs(if cfg!(debug_assertions) { 3 } else { 1 });
    /// Steps to look for unions of too many ways that begin alike, beside those. A schema that
    /// would need more is taken.
    pub const MAX_CHECK: usize = 2_000_000;
    /// Bytes that it may hold on the way, as far as they are counted.
    pub const MAX_HELD: usize = 48 << 20;

    /// Parts of a grammar.
    pub const MAX_NODES: usize = 100_000;
    /// Bytes of the names of fields and other fixed texts.
    pub const MAX_BYTES: usize = 2 << 20;
    /// States and edges of its automata together, and states of one.
    pub const MAX_DFA: usize = 400_000;
    pub const MAX_STATES: usize = 50_000;
    /// Characters of a `pattern`.
    pub const MAX_PATTERN: usize = 20_000;
    /// Objects and arrays inside each other in an answer. Readers of JSON take 128 or more.
    pub const MAX_DEPTH: u16 = 64;
    /// Ways to go on at one place, such as optional fields in a row.
    pub const MAX_WIDTH: usize = 512;

    /// Ways in which one answer may fit at once. Those beyond are dropped, which only leaves out
    /// some answers: every one of them can be finished on its own.
    pub const MAX_THREADS: usize = 1024;
    /// Calls under way that an answer may wait in, some 90 bytes each. Ways that need more are
    /// dropped too.
    pub const MAX_FRAMES: usize = 20_000;
    /// Steps of threads in one step of the engine, for all its answers together. A mask that would
    /// need more lacks what is not found by then.
    pub const MAX_WORK: usize = 400_000;
    /// The same to find masks ahead of time, where the body of a request is read.
    pub const MAX_READY: usize = 10 * MAX_WORK;
    /// Following a token comes out of the same work, before the mask. Where the share of an answer
    /// does not do for all its ways, so many steps more go into those that are found one by one;
    /// and into the single bytes of a mask that lacks tokens.
    pub const MIN_PUSH: usize = 20_000;
    pub const MAX_SINGLES: usize = 20_000;
    /// Masks that an answer keeps, 31 KB each.
    pub const MAX_MASKS: usize = 64;
    /// Masks that are not whole yet, of the same size.
    pub const MAX_PARTIAL: usize = 8;
}

/// What an answer has to be.
#[derive(Debug)]
pub struct Grammar {
    program: program::Program,
}

/// Whether schemas and tools are small enough to make a grammar of all of them together: a quick
/// look, before they wait for their turn and take memory meanwhile.
pub fn small<'a>(all: impl IntoIterator<Item = &'a serde_json::Value>) -> Result<(), Refused> {
    let meter = meter::Meter::new();
    all.into_iter()
        .try_for_each(|one| meter.read(one))
        .map_err(|e| Refused::new("#", e.why()))
}

impl Grammar {
    /// Any JSON object.
    pub fn json_object() -> Self {
        let schema = serde_json::json!({"type": "object"});
        Self::json_schema(&schema).expect("a schema that is supported")
    }

    /// One JSON value that fits `schema`.
    pub fn json_schema(schema: &serde_json::Value) -> Result<Self, Refused> {
        schema::json(schema, std::rc::Rc::new(meter::Meter::new()))
    }

    /// The parts it has, for logs and tests.
    pub fn size(&self) -> usize {
        self.program.nodes.len()
    }
}

/// Why there is no grammar for a schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused {
    /// Where in the schema, as `#/properties/a`.
    pub at: String,
    pub why: String,
}

impl Refused {
    /// Both may quote the schema, so they are cut.
    fn new(at: &str, why: &str) -> Self {
        const MOST: usize = 400;
        let short = |text: &str| match text.char_indices().nth(MOST) {
            Some((end, _)) => format!("{}...", &text[..end]),
            None => text.into(),
        };
        Self {
            at: short(at),
            why: short(why),
        }
    }
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "at {}: {}", self.at, self.why)
    }
}
impl std::error::Error for Refused {}
