//! Microbenchmark thresholds only. A pass does not predict model throughput.
use crate::gather::{GatherResult, TARGET_ROWS};

#[derive(Debug, PartialEq, Eq)]
pub enum Decision {
    MeasurementsOnly,
    Incomplete,
    BelowTarget,
    AsyncCandidate,
    LowLatencyCandidate,
}

pub fn evaluate_decision(
    reference_run: bool,
    bounce_us: f64,
    uva_us: f64,
    results: &[GatherResult],
) -> Decision {
    if !reference_run {
        return Decision::MeasurementsOnly;
    }
    let Some(gather) = results.iter().find(|r| r.rows == TARGET_ROWS) else {
        return Decision::Incomplete;
    };
    if [
        bounce_us,
        uva_us,
        gather.cpu_ms,
        gather.gpu1_ms,
        gather.packed_ms,
    ]
    .iter()
    .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Decision::Incomplete;
    }
    // Compare the original BF16 transport to the thresholds. The packed variant is a separate
    // experiment and cannot silently replace this baseline.
    if bounce_us / uva_us <= 3.0 || gather.cpu_ms / gather.gpu1_ms <= 3.5 || uva_us > 20.0 {
        Decision::BelowTarget
    } else if uva_us < 8.0 {
        Decision::LowLatencyCandidate
    } else {
        Decision::AsyncCandidate
    }
}

impl Decision {
    pub fn summary(&self) -> &'static str {
        match self {
            Self::MeasurementsOnly => "Measurements only. Reference hardware gates skipped.",
            Self::Incomplete => "Incomplete measurements. Reference hardware gates skipped.",
            Self::BelowTarget => "One or more Step 0 targets missed. Inspect individual timings.",
            Self::AsyncCandidate => {
                "Step 0 asynchronous offload targets met. Validate with model workloads."
            }
            Self::LowLatencyCandidate => {
                "Step 0 low-latency targets met. Validate with model workloads."
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(rows: usize, cpu_ms: f64) -> GatherResult {
        GatherResult {
            rows,
            cpu_ms,
            gpu1_ms: 1.0,
            packed_ms: 0.1,
        }
    }

    #[test]
    fn rejects_false_positives() {
        let slow = [result(TARGET_ROWS, 0.16)];
        assert_eq!(
            evaluate_decision(true, 50., 7., &slow),
            Decision::BelowTarget
        );
        let fast = [result(TARGET_ROWS, 4.)];
        assert_eq!(
            evaluate_decision(false, 50., 7., &fast),
            Decision::MeasurementsOnly
        );
        assert_eq!(
            evaluate_decision(true, 21., 7., &fast),
            Decision::BelowTarget
        );
        assert_eq!(
            evaluate_decision(true, 50., 7., &[result(TARGET_ROWS, 3.5)]),
            Decision::BelowTarget
        );
    }

    #[test]
    fn requires_valid_32k_measurements() {
        for data in [
            vec![],
            vec![result(16384, 50.)],
            vec![result(TARGET_ROWS, f64::NAN)],
        ] {
            assert_eq!(
                evaluate_decision(true, 50., 7., &data),
                Decision::Incomplete
            );
        }
        let data = [result(TARGET_ROWS, 5.), result(8192, 1.)];
        assert_eq!(
            evaluate_decision(true, 50., 0., &data),
            Decision::Incomplete
        );
        assert_eq!(
            evaluate_decision(true, 50., 7.99, &data),
            Decision::LowLatencyCandidate
        );
        assert_eq!(
            evaluate_decision(true, 50., 8., &data),
            Decision::AsyncCandidate
        );
        assert_eq!(
            evaluate_decision(true, 80., 20., &data),
            Decision::AsyncCandidate
        );
        assert_eq!(
            evaluate_decision(true, 80., 20.01, &data),
            Decision::BelowTarget
        );
    }
}
