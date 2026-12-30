//! Why the program ends, as a number that whoever starts it again can tell apart: an error that may
//! be gone at the next try, or one that comes back every time.
use crate::front::Flags;
use cudarc::driver::{DriverError, sys::CUresult};
use rllm_cuda::{Card, CudaError};
use rllm_pool::PoolError;
use rllm_runtime::{
    RuntimeError,
    model::{NO_HOST_ROOM, NO_ROOM},
};
use std::{
    io::ErrorKind,
    path::Path,
    process::ExitCode,
    sync::{Arc, OnceLock},
};

/// 101 (a panic of the main thread), 125 to 127 (Docker) and 128 and more (signals) are taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Code {
    Other = 1,
    Config = 10,
    NoCard = 11,
    Memory = 12,
    Checkpoint = 13,
    SelfCheck = 14,
    PortInUse = 15,
}

pub const USAGE: &str = "Exit codes. A new try may help after: 1 anything else, also a model that broke while it served,
11 no usable card, 12 not enough memory to load, 15 port in use. It cannot help after:
10 wrong flags or settings, 13 checkpoint or manifest missing or wrong, 14 wrong answer in the
self-check. 0: stopped as asked";

impl Code {
    /// Every code, in the order of their numbers.
    pub const ALL: [Self; 7] = [
        Self::Other,
        Self::Config,
        Self::NoCard,
        Self::Memory,
        Self::Checkpoint,
        Self::SelfCheck,
        Self::PortInUse,
    ];

    /// Whether the same command may work the next time with nothing changed.
    pub fn may_pass(self) -> bool {
        match self {
            Self::Other | Self::NoCard | Self::Memory | Self::PortInUse => true,
            Self::Config | Self::Checkpoint | Self::SelfCheck => false,
        }
    }

    /// What an error while the model loads or runs stands for.
    pub fn of(error: &RuntimeError) -> Self {
        let driver = |DriverError(code): &DriverError| match code {
            CUresult::CUDA_ERROR_OUT_OF_MEMORY => Self::Memory,
            CUresult::CUDA_ERROR_NO_DEVICE
            | CUresult::CUDA_ERROR_INVALID_DEVICE
            | CUresult::CUDA_ERROR_DEVICE_UNAVAILABLE
            | CUresult::CUDA_ERROR_NOT_INITIALIZED
            | CUresult::CUDA_ERROR_SYSTEM_NOT_READY
            | CUresult::CUDA_ERROR_SYSTEM_DRIVER_MISMATCH => Self::NoCard,
            _ => Self::Other,
        };
        match error {
            RuntimeError::Driver(e) | RuntimeError::Cuda(CudaError::Driver(e)) => driver(e),
            RuntimeError::Cuda(
                CudaError::InsufficientDevices { .. } | CudaError::NoSuchCard(_),
            ) => Self::NoCard,
            RuntimeError::Pool(PoolError::OutOfMemory { .. }) => Self::Memory,
            RuntimeError::Io(e) if e.kind() == ErrorKind::OutOfMemory => Self::Memory,
            RuntimeError::Checkpoint(_)
            | RuntimeError::Io(_)
            | RuntimeError::Json(_)
            | RuntimeError::Verification(_) => Self::Checkpoint,
            other => Self::said(&other.to_string()),
        }
    }

    /// The same for an error that only its text is left of: the band of the second card loads on
    /// a thread of its own, and the pool keeps the words of the driver.
    pub fn said(why: &str) -> Self {
        let memory = [
            "CUDA_ERROR_OUT_OF_MEMORY",
            "out of pooled memory",
            NO_ROOM,
            NO_HOST_ROOM,
        ];
        match memory.iter().any(|m| why.contains(m)) {
            true => Self::Memory,
            false => Self::Other,
        }
    }

    /// Why no card was picked. `seen`: the cards here, None when the driver did not say. A card
    /// that a flag names and that is not here may be back after the next start of the machine.
    pub fn of_cards(flags: &Flags, checkpoint: &Path, seen: Option<&[Card]>) -> Self {
        let here = |uuid: &str| {
            let same = |c: &Card| c.uuid.eq_ignore_ascii_case(uuid.trim());
            seen.is_some_and(|seen| seen.iter().any(same))
        };
        let mut named = [&flags.gpu, &flags.front_gpu].into_iter().flatten();
        if seen.is_none_or(<[Card]>::is_empty) || !named.all(|uuid| here(uuid)) {
            Self::NoCard
        } else if !checkpoint.join("config.json").is_file() {
            // What the band would take is read from the checkpoint.
            Self::Checkpoint
        } else {
            Self::Config
        }
    }
}

impl From<Code> for ExitCode {
    fn from(code: Code) -> Self {
        Self::from(code as u8)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Failure {
    pub code: Code,
    pub why: String,
}

impl Failure {
    pub fn new(code: Code, why: impl Into<String>) -> Self {
        let why = why.into();
        Self { code, why }
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let next = match self.code.may_pass() {
            true => "a new try may work",
            false => "a new try cannot work before that is put right",
        };
        write!(f, "{} (exit code {}: {next})", self.why, self.code as u8)
    }
}

impl From<String> for Failure {
    fn from(why: String) -> Self {
        Self::new(Code::Other, why)
    }
}

impl From<RuntimeError> for Failure {
    fn from(error: RuntimeError) -> Self {
        Self::new(Code::of(&error), error.to_string())
    }
}

/// Brings the code of a failure out of the engine thread, whose own error is a text.
#[derive(Debug, Clone, Default)]
pub struct Kept(Arc<OnceLock<Code>>);

impl Kept {
    pub fn keep(&self, ended: Result<(), Failure>) -> Result<(), String> {
        ended.map_err(|failure| {
            let _ = self.0.set(failure.code);
            failure.why
        })
    }
    pub fn with(&self, why: String) -> Failure {
        Failure::new(self.0.get().copied().unwrap_or(Code::Other), why)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The entrypoint of the container counts on these numbers. They never change.
    #[test]
    fn the_numbers_are_those_of_the_entrypoint() {
        use Code::*;
        let pinned = [
            (Other, 1, true),
            (Config, 10, false),
            (NoCard, 11, true),
            (Memory, 12, true),
            (Checkpoint, 13, false),
            (SelfCheck, 14, false),
            (PortInUse, 15, true),
        ];
        assert_eq!(pinned.map(|p| p.0), Code::ALL);
        for (code, number, retried) in pinned {
            assert_eq!((code as u8, code.may_pass()), (number, retried), "{code:?}");
            assert_eq!(ExitCode::from(code), ExitCode::from(number), "{code:?}");
        }
    }

    #[test]
    fn every_code_is_in_the_help_and_has_one_meaning() {
        for code in Code::ALL {
            let number = (code as u8).to_string();
            let (may, cannot) = USAGE.split_once("cannot help").unwrap();
            let half = if code.may_pass() { may } else { cannot };
            let count = half.split_whitespace().filter(|w| *w == number).count();
            assert_eq!(count, 1, "{code:?}");
        }
    }

    #[test]
    fn errors_of_the_model_have_the_code_of_their_cause() {
        let driver = |code| RuntimeError::Driver(DriverError(code));
        let pool = |why: &str| RuntimeError::Pool(PoolError::BackendFailure(why.into()));
        for (error, code) in [
            (driver(CUresult::CUDA_ERROR_OUT_OF_MEMORY), Code::Memory),
            (driver(CUresult::CUDA_ERROR_NO_DEVICE), Code::NoCard),
            (driver(CUresult::CUDA_ERROR_ILLEGAL_ADDRESS), Code::Other),
            (
                RuntimeError::Cuda(CudaError::Driver(DriverError(
                    CUresult::CUDA_ERROR_INVALID_DEVICE,
                ))),
                Code::NoCard,
            ),
            (
                // The words of the driver as the pool keeps them, written out: asking the driver
                // for them needs its library, which a machine that builds without a card lacks.
                pool("DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")"),
                Code::Memory,
            ),
            (pool("CUDA_ERROR_UNKNOWN"), Code::Other),
            (
                RuntimeError::Invalid(format!("the model and 9 KV pages of 2 MiB {NO_ROOM}")),
                Code::Memory,
            ),
            (
                RuntimeError::Invalid(format!("the buffers {NO_HOST_ROOM}")),
                Code::Memory,
            ),
            (RuntimeError::Invalid("something".into()), Code::Other),
            (
                RuntimeError::Io(std::io::Error::from(ErrorKind::NotFound)),
                Code::Checkpoint,
            ),
            (
                RuntimeError::Verification("readback SHA-256 mismatch for x".into()),
                Code::Checkpoint,
            ),
        ] {
            assert_eq!(Code::of(&error), code, "{error}");
        }
    }

    /// The words that the test above writes out for a pool error are those of the driver: asking
    /// the driver for them needs its library, so this one runs where there is a card.
    #[test]
    #[ignore = "requires the CUDA driver"]
    fn gpu_the_words_of_the_driver_for_no_memory_are_those_written_out() {
        let error = DriverError(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
        for words in [error.to_string(), format!("{error:?}")] {
            assert!(words.contains("CUDA_ERROR_OUT_OF_MEMORY"), "{words}");
            assert_eq!(Code::said(&words), Code::Memory, "{words}");
        }
    }

    #[test]
    fn a_card_that_is_not_here_is_no_wrong_setting() {
        let card = Card {
            ordinal: 0,
            uuid: "GPU-a".into(),
            name: "a card".into(),
            total_bytes: 1,
        };
        let one = [card];
        let none = Path::new("no-such-checkpoint");
        let of = |gpu: Option<&str>, seen: Option<&[Card]>| {
            let flags = Flags {
                gpu: gpu.map(String::from),
                ..Flags::default()
            };
            Code::of_cards(&flags, none, seen)
        };
        assert_eq!(of(None, None), Code::NoCard);
        assert_eq!(of(None, Some(&[])), Code::NoCard);
        assert_eq!(of(Some("GPU-b"), Some(&one)), Code::NoCard);
        assert_eq!(of(Some(" gpu-A"), Some(&one)), Code::Checkpoint);
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert_eq!(
            Code::of_cards(&Flags::default(), here, Some(&one)),
            Code::Checkpoint
        );
    }

    #[test]
    fn a_failure_keeps_its_code_through_the_engine_thread() {
        let kept = Kept::default();
        assert_eq!(kept.with("x".into()).code, Code::Other);
        let ended = kept.keep(Err(Failure::new(Code::Memory, "full")));
        assert_eq!(kept.with(ended.unwrap_err()).code, Code::Memory);
        let said = Failure::new(Code::Memory, "full").to_string();
        assert_eq!(said, "full (exit code 12: a new try may work)");
    }
}
