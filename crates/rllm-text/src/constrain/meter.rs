//! What the making of one grammar has taken so far. The body of a request sizes every loop and
//! every table of it, so each of them asks here before it goes on: for its steps, which are the
//! same on every machine, for the clock behind them, and for its memory.
use super::limits::{MAX_BUILD, MAX_CHECK, MAX_HELD, MAX_PARTS, MAX_TEXT, MAX_TIME};
use serde_json::Value;
use std::{cell::Cell, time::Instant};

/// What there is no more of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Spent {
    Time,
    Memory,
    /// The schema has too many values, or too much text in them.
    Size,
}

impl Spent {
    pub fn why(self) -> &'static str {
        match self {
            Self::Time => "it takes too long to prepare",
            Self::Memory => "it takes too much memory to prepare",
            Self::Size => "the schema is too large",
        }
    }
}

#[derive(Debug)]
pub(super) struct Meter {
    begun: Cell<Instant>,
    work: Cell<usize>,
    /// The work at which to look at the clock again.
    look: Cell<usize>,
    checked: Cell<usize>,
    held: Cell<usize>,
    parts: Cell<usize>,
    text: Cell<usize>,
}

/// Steps between two looks at the clock: some tenths of a millisecond.
const STRIDE: usize = 20_000;

impl Meter {
    pub fn new() -> Self {
        Self {
            begun: Cell::new(Instant::now()),
            work: Cell::new(0),
            look: Cell::new(0),
            checked: Cell::new(0),
            held: Cell::new(0),
            parts: Cell::new(0),
            text: Cell::new(0),
        }
    }

    /// Before `n` steps, each of which looks at no more than a few things.
    pub fn work(&self, n: usize) -> Result<(), Spent> {
        let work = self.work.get().saturating_add(n);
        self.work.set(work);
        if work > MAX_BUILD {
            return Err(Spent::Time);
        }
        if work >= self.look.get() {
            self.look.set(work + STRIDE);
            if self.begun.get().elapsed() > MAX_TIME {
                return Err(Spent::Time);
            }
        }
        Ok(())
    }

    /// The same for the steps of [`check_crowds`](super::program::Program::check_crowds), which has
    /// its own. They are all that ends it: what it says is the same on every machine.
    pub fn check(&self, n: usize) -> Result<(), Spent> {
        let checked = self.checked.get().saturating_add(n);
        self.checked.set(checked);
        match checked > MAX_CHECK {
            true => Err(Spent::Time),
            false => Ok(()),
        }
    }
    #[cfg(test)]
    pub fn checked(&self) -> usize {
        self.checked.get()
    }

    /// Does what has a limit of its own, while the clock of the build stands still.
    pub fn aside<T>(&self, what: impl FnOnce() -> T) -> T {
        let begun = Instant::now();
        let out = what();
        self.begun.set(self.begun.get() + begun.elapsed());
        out
    }

    /// Before `bytes` more are held, until they are [`given back`](Self::free).
    pub fn hold(&self, bytes: usize) -> Result<(), Spent> {
        let held = self.held.get().saturating_add(bytes);
        self.held.set(held);
        match held > MAX_HELD {
            true => Err(Spent::Memory),
            false => Ok(()),
        }
    }
    pub fn free(&self, bytes: usize) {
        self.held.set(self.held.get().saturating_sub(bytes));
    }

    /// Before anything else is done with `schema`: what a loop over all of it is worth. Those of a
    /// request count together.
    pub fn read(&self, schema: &Value) -> Result<(), Spent> {
        let mut left = vec![schema];
        while let Some(value) = left.pop() {
            let (parts, text) = match value {
                Value::String(text) => (0, text.len()),
                Value::Array(all) => (all.len(), 0),
                Value::Object(all) => (all.len(), 0),
                _ => (0, 0),
            };
            // Before they are looked at: there may be millions.
            self.size(1 + parts, text)?;
            match value {
                Value::Array(all) => left.extend(all),
                Value::Object(all) => {
                    for (name, value) in all {
                        self.size(0, name.len())?;
                        left.push(value);
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn size(&self, parts: usize, text: usize) -> Result<(), Spent> {
        self.work(parts)?;
        self.parts.set(self.parts.get() + parts);
        self.text.set(self.text.get().saturating_add(text));
        match self.parts.get() > MAX_PARTS || self.text.get() > MAX_TEXT {
            true => Err(Spent::Size),
            false => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn it_says_no_once_there_is_no_more() {
        let meter = Meter::new();
        assert_eq!(meter.work(MAX_BUILD), Ok(()));
        assert_eq!(meter.work(1), Err(Spent::Time));
        // And stays with it.
        assert_eq!(meter.work(0), Err(Spent::Time));
        assert_eq!(Meter::new().work(usize::MAX), Err(Spent::Time));

        let meter = Meter::new();
        assert_eq!(meter.hold(MAX_HELD), Ok(()));
        assert_eq!(meter.hold(1), Err(Spent::Memory));
        meter.free(MAX_HELD);
        assert_eq!(meter.hold(MAX_HELD - 1), Ok(()));

        let late = Meter {
            begun: Cell::new(Instant::now() - 2 * MAX_TIME),
            ..Meter::new()
        };
        assert_eq!(late.work(1), Err(Spent::Time));
    }

    #[test]
    fn a_schema_counts_with_its_names_and_all_together() {
        let meter = Meter::new();
        // An array and its two parts, an object and its one, with names and texts of 5 bytes.
        meter.read(&json!([{"abc": "de"}, 1])).unwrap();
        assert_eq!((meter.parts.get(), meter.text.get()), (7, 5));
        let half = json!(vec![1; MAX_PARTS / 4]);
        assert_eq!(meter.read(&half), Ok(()));
        assert_eq!(meter.read(&half), Err(Spent::Size));
        let text = json!({("a".repeat(MAX_TEXT + 1)): 1});
        assert_eq!(Meter::new().read(&text), Err(Spent::Size));
    }
}
