//! Everything between a conversation and token IDs, and between logits and text.
//!
//! The answers these modules must match come from the checkpoint's own Python files and from the
//! vLLM service rllm replaces.
pub mod chat;
pub mod constrain;
pub mod mask;
pub mod sampler;
pub mod scores;
pub mod stream;
pub mod tokenizer;

#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn fail<T>(message: impl Into<String>) -> Result<T> {
    Err(Error(message.into()))
}
