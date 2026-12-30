//! What images may hold in RAM at once: the patches and the vectors of requests that wait or run. A
//! request takes its share before its images decode, from what their headers say, and gives it back
//! as it lets go of them: the patches once their vectors exist, the vectors when the request ends,
//! whichever way it ends ([`Hold`] gives back on drop).
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering::Relaxed},
};

/// At most `cap` bytes held at once.
#[derive(Debug)]
pub struct Budget {
    cap: u64,
    held: AtomicU64,
}

/// Why a share was not given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Short {
    /// More than the whole budget: never.
    Never,
    /// Not now: others hold too much.
    Now,
}

impl Budget {
    pub fn new(cap: u64) -> Arc<Self> {
        Arc::new(Self {
            cap,
            held: AtomicU64::new(0),
        })
    }

    pub fn cap(&self) -> u64 {
        self.cap
    }

    /// Bytes held now.
    pub fn held(&self) -> u64 {
        self.held.load(Relaxed)
    }

    /// A share of `bytes`, or why not. Never more than the cap in all.
    pub fn take(self: &Arc<Self>, bytes: u64) -> Result<Hold, Short> {
        if bytes > self.cap {
            return Err(Short::Never);
        }
        let mut held = self.held.load(Relaxed);
        loop {
            let sum = held.checked_add(bytes).filter(|&sum| sum <= self.cap);
            let Some(sum) = sum else {
                return Err(Short::Now);
            };
            match self.held.compare_exchange_weak(held, sum, Relaxed, Relaxed) {
                Ok(_) => {
                    return Ok(Hold {
                        budget: self.clone(),
                        bytes,
                    });
                }
                Err(now) => held = now,
            }
        }
    }
}

/// A share of a [`Budget`], given back when dropped.
#[derive(Debug)]
pub struct Hold {
    budget: Arc<Budget>,
    bytes: u64,
}

impl Hold {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Splits `bytes` of this share off into a share of its own, to be given back apart.
    pub fn split(&mut self, bytes: u64) -> Hold {
        let bytes = bytes.min(self.bytes);
        self.bytes -= bytes;
        Hold {
            budget: self.budget.clone(),
            bytes,
        }
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.budget.held.fetch_sub(self.bytes, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_are_given_back_however_they_end() {
        let budget = Budget::new(100);
        assert_eq!(budget.take(101).unwrap_err(), Short::Never);
        let mut a = budget.take(60).unwrap();
        assert_eq!(budget.take(41).unwrap_err(), Short::Now);
        let b = budget.take(40).unwrap();
        assert_eq!(budget.held(), 100);
        let part = a.split(25);
        assert_eq!((a.bytes(), part.bytes(), budget.held()), (35, 25, 100));
        drop(part);
        assert_eq!(budget.held(), 75);
        // A share that panics on its way is given back as it unwinds.
        let moved = std::panic::catch_unwind(move || {
            let _b = b;
            panic!("a request that fails");
        });
        assert!(moved.is_err());
        assert_eq!(budget.held(), 35);
        drop(a);
        assert_eq!(budget.held(), 0);
        assert!(budget.take(100).is_ok());
    }
}
