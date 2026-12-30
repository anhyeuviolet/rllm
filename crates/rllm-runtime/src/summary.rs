//! Per-check maxima emitted only after a successful replay.
use crate::{Result, RuntimeError, replay::DiffMetrics};
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Default, serde::Serialize)]
struct Check {
    cases: usize,
    rel_l2: f64,
    max_abs_over_max_ref: f64,
}

#[derive(Default)]
pub struct Summary {
    path: Option<PathBuf>,
    checks: BTreeMap<String, Check>,
}

impl Summary {
    pub fn arguments() -> Result<(Self, Vec<String>)> {
        let mut summary = Self::default();
        let mut rest = Vec::new();
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if arg == "--summary" {
                if summary.path.is_some() {
                    return Err(RuntimeError::Invalid("duplicate --summary".into()));
                }
                summary.path = Some(
                    args.next()
                        .filter(|s| !s.starts_with("--") && !s.is_empty())
                        .ok_or_else(|| RuntimeError::Invalid("expected --summary FILE".into()))?
                        .into(),
                );
            } else {
                rest.push(arg);
            }
        }
        Ok((summary, rest))
    }

    pub fn add(&mut self, name: &str, cases: usize, rel: f64, peak: f64) {
        let check = self.checks.entry(name.into()).or_default();
        check.cases += cases;
        check.rel_l2 = check.rel_l2.max(rel);
        check.max_abs_over_max_ref = check.max_abs_over_max_ref.max(peak);
    }

    pub fn exact(&mut self, name: &str, cases: usize) {
        self.add(name, cases, 0., 0.);
    }

    pub fn diff(&mut self, name: &str, d: &DiffMetrics) {
        self.add(name, 1, d.rel_l2, d.peak);
    }

    pub fn write(self) -> Result<()> {
        if let Some(path) = self.path {
            std::fs::write(path, serde_json::to_vec_pretty(&self.checks)?)?;
        }
        Ok(())
    }
}
