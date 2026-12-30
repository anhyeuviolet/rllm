//! `rllm-runtime`: Placement A weight loader, real PLE staging, and BF16/FP8 GEMM smoke runtime.

#[cfg(all(feature = "profile", feature = "profile-live"))]
compile_error!("`profile` turns off the path that `profile-live` times, so choose one");

/// Ends a labelled piece of work on the `main` or `aux` stream. Nothing without `profile-live`.
macro_rules! live {
    ($side:ident, $stream:expr, $label:literal) => {
        #[cfg(feature = "profile-live")]
        crate::profile_live::$side(&$stream, $label)?;
    };
}

pub mod attention;
pub mod decoder;
pub mod engine;
pub(crate) mod exec;
#[cfg(any(test, feature = "fake"))]
pub mod fake;
pub mod first_token;
pub mod full_load;
pub mod gemm;
pub mod generate;
pub mod governor;
pub mod kernels;
pub mod kv;
pub mod kv_format;
pub mod loader;
pub mod model;
pub mod mtp_speed;
pub mod ple;
pub mod prefix;
pub mod prefix_check;
#[cfg(feature = "profile")]
mod profile;
#[cfg(feature = "profile-live")]
mod profile_live;
pub mod prompt_image;
pub mod replay;
pub mod replay_images;
pub mod replay_rows;
pub mod steer;
pub mod step;
pub mod summary;
pub mod vision;
pub mod weights;
pub mod workspace;

use std::fmt;

use cudarc::cublaslt::result::CublasError;
use cudarc::driver::DriverError;
use rllm_checkpoint::CheckpointError;
use rllm_cuda::CudaError;
use rllm_pool::PoolError;

#[derive(Debug)]
pub enum RuntimeError {
    Pool(PoolError),
    Checkpoint(CheckpointError),
    Cuda(CudaError),
    Driver(DriverError),
    Cublas(CublasError),
    Io(std::io::Error),
    Json(serde_json::Error),
    Invalid(String),
    Verification(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pool(e) => write!(f, "pool error: {e}"),
            Self::Checkpoint(e) => write!(f, "checkpoint error: {e}"),
            Self::Cuda(e) => write!(f, "CUDA error: {e}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Cublas(e) => write!(f, "cuBLASLt error: {e:?}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Json(e) => write!(f, "JSON error: {e}"),
            Self::Invalid(msg) => f.write_str(msg),
            Self::Verification(msg) => write!(f, "verification failed: {msg}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

impl From<PoolError> for RuntimeError {
    fn from(value: PoolError) -> Self {
        Self::Pool(value)
    }
}

impl From<CheckpointError> for RuntimeError {
    fn from(value: CheckpointError) -> Self {
        Self::Checkpoint(value)
    }
}

impl From<CudaError> for RuntimeError {
    fn from(value: CudaError) -> Self {
        Self::Cuda(value)
    }
}

impl From<DriverError> for RuntimeError {
    fn from(value: DriverError) -> Self {
        Self::Driver(value)
    }
}

impl From<CublasError> for RuntimeError {
    fn from(value: CublasError) -> Self {
        Self::Cublas(value)
    }
}

impl From<std::io::Error> for RuntimeError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<serde_json::Error> for RuntimeError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

pub type Result<T> = std::result::Result<T, RuntimeError>;
