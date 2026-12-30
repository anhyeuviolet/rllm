//! Reads a Safetensors checkpoint on the CPU: what every tensor is, where its bytes lie, and
//! where a text-only run would put them. Nothing here touches CUDA or decodes weights.
//!
//! - [`safetensors`]: shard headers, validated against the file length
//! - [`qwen4`]: the tensors `config.json` calls for, with their roles
//! - [`manifest`]: the checked join of both, plus the identity of the files
//! - [`placement`]: placement A, everything but the PLE table on the primary card

pub mod fp8;
pub mod manifest;
pub mod ngram;
pub mod placement;
pub mod ple;
pub mod qwen4;
pub mod report;
pub mod safetensors;

use std::fmt;
use std::path::{Path, PathBuf};

/// A file that cannot be read, or a checkpoint that contradicts itself.
#[derive(Debug)]
pub enum CheckpointError {
    Io(PathBuf, std::io::Error),
    Invalid(String),
}

impl CheckpointError {
    pub(crate) fn io(path: &Path) -> impl FnOnce(std::io::Error) -> Self {
        move |err| Self::Io(path.to_path_buf(), err)
    }
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(path, err) => write!(f, "{}: {err}", path.display()),
            Self::Invalid(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for CheckpointError {}

pub type Result<T> = std::result::Result<T, CheckpointError>;

/// Returns early with [`CheckpointError::Invalid`].
macro_rules! bail {
    ($($arg:tt)*) => {
        return Err($crate::CheckpointError::Invalid(format!($($arg)*)))
    };
}
pub(crate) use bail;
