//! Summary statistics shared by the evaluation reports: mean / median /
//! min / max of a metric ([`MetricStats`]), and its tabular formatting.

/// Mean / median / min / max of a metric, computed over any slice of items
/// through an accessor closure ([`metric_stats`]).
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct MetricStats {
    /// Arithmetic mean.
    #[serde(with = "finite_f64")]
    pub mean: f64,
    /// Median (average of the two middle values for an even count).
    #[serde(with = "finite_f64")]
    pub median: f64,
    /// Smallest value.
    #[serde(with = "finite_f64")]
    pub min: f64,
    /// Largest value.
    #[serde(with = "finite_f64")]
    pub max: f64,
}

/// Serde helper (de)serializing `f64`, tolerating `NaN`/`±Infinity`.
///
/// Plain JSON has no representation for these; `serde_json`'s default `f64`
/// impl silently emits `null` for them, which then fails to parse back
/// (`null` isn't a valid `f64`). [`MetricStats`] legitimately produces `NaN`
/// for empty samples (see [`compute_stats`]), so its fields round-trip
/// through this instead of a bare `f64`.
pub(crate) mod finite_f64 {
    use serde::{Deserialize, Deserializer, Serializer};

    /// Writes a finite value as a number, any other as its string form.
    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if value.is_finite() {
            serializer.serialize_f64(*value)
        } else {
            serializer.serialize_str(&value.to_string())
        }
    }

    /// Reads a number, or the string form [`serialize`] writes.
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum NumOrStr {
            Num(f64),
            Str(String),
        }
        match NumOrStr::deserialize(deserializer)? {
            NumOrStr::Num(v) => Ok(v),
            NumOrStr::Str(s) => s.parse().map_err(serde::de::Error::custom),
        }
    }
}

/// Compute [`MetricStats`] over a slice of raw values.
///
/// Returns all-`NAN` stats for an empty slice rather than panicking, since
/// callers may legitimately hand this an empty metric series.
fn compute_stats(values: &[f64]) -> MetricStats {
    if values.is_empty() {
        return MetricStats {
            mean: f64::NAN,
            median: f64::NAN,
            min: f64::NAN,
            max: f64::NAN,
        };
    }

    let mean = values.iter().sum::<f64>() / values.len() as f64;

    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    };

    MetricStats {
        mean,
        median,
        min: sorted[0],
        max: sorted[n - 1],
    }
}

/// Apply `f` to every item and compute [`MetricStats`] over the results.
pub fn metric_stats<T>(items: &[T], f: impl Fn(&T) -> f64) -> MetricStats {
    let values: Vec<f64> = items.iter().map(f).collect();
    compute_stats(&values)
}

/// Format [`MetricStats`] as `mean (med median) [min, max]`, right-aligned
/// for tabular output.
pub fn fmt_stats(stats: &MetricStats) -> String {
    format!(
        "{:>9.4} (med {:>9.4})  [{:>9.4}, {:>9.4}]",
        stats.mean, stats.median, stats.min, stats.max
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_sample_gives_nan_stats() {
        let stats = metric_stats(&[] as &[f64], |v| *v);
        assert!(stats.mean.is_nan() && stats.median.is_nan());
        assert!(stats.min.is_nan() && stats.max.is_nan());
    }

    #[test]
    fn median_averages_the_two_middle_values_of_an_even_sample() {
        let stats = metric_stats(&[4.0, 1.0, 3.0, 2.0], |v| *v);
        assert_eq!(stats.mean, 2.5);
        assert_eq!(stats.median, 2.5);
        assert_eq!((stats.min, stats.max), (1.0, 4.0));
    }

    #[test]
    fn non_finite_values_round_trip_through_json() {
        let stats = metric_stats(&[] as &[f64], |v| *v);
        let json = serde_json::to_string(&stats).expect("serializes");
        let back: MetricStats = serde_json::from_str(&json).expect("deserializes");
        assert!(back.mean.is_nan());
    }
}
