//! Forecast metrics and significance tests.

use serde::{Deserialize, Serialize};

/// Accuracy of a set of one-day-ahead return forecasts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metrics {
    pub model: String,
    pub days: usize,
    /// Price errors in dollars and percent.
    pub mae_usd: f64,
    pub rmse_usd: f64,
    pub mape: f64,
    /// Root mean squared error of the log return, in percent.
    pub rmse_return: f64,
    /// Out-of-sample R² against the "no change" forecast, in percent. Above zero is better.
    pub r2_oos: f64,
    /// Share of days with the right direction, in percent. `None` for "no change".
    pub direction: Option<f64>,
    /// 95% interval for `direction`.
    pub direction_ci: Option<(f64, f64)>,
    /// Diebold-Mariano statistic against "no change". Negative favours the model.
    pub dm_stat: Option<f64>,
    pub dm_p: Option<f64>,
}

/// Scores forecasts. `today` is the price at the forecast origin; `actual` and `forecast`
/// are log returns to the next day.
pub fn evaluate(model: &str, today: &[f64], actual: &[f64], forecast: &[f64]) -> Metrics {
    let n = actual.len() as f64;
    let mean = |f: &dyn Fn(usize) -> f64| (0..actual.len()).map(f).sum::<f64>() / n;
    let price_error = |i: usize| today[i] * (forecast[i].exp() - actual[i].exp());
    let mse = mean(&|i| (forecast[i] - actual[i]).powi(2));
    let mse_naive = mean(&|i| actual[i].powi(2));

    let has_view = forecast.iter().any(|f| *f != 0.0);
    // Unchanged days have no direction to get right.
    let moved: Vec<usize> = (0..actual.len()).filter(|&i| actual[i] != 0.0).collect();
    let hits = moved.iter().filter(|&&i| forecast[i] * actual[i] > 0.0).count();
    let dm = has_view.then(|| {
        let loss: Vec<f64> = (0..actual.len()).map(|i| (forecast[i] - actual[i]).powi(2) - actual[i].powi(2)).collect();
        diebold_mariano(&loss)
    });

    Metrics {
        model: model.to_string(),
        days: actual.len(),
        mae_usd: mean(&|i| price_error(i).abs()),
        rmse_usd: mean(&|i| price_error(i).powi(2)).sqrt(),
        mape: 100.0 * mean(&|i| (price_error(i) / (today[i] * actual[i].exp())).abs()),
        rmse_return: 100.0 * mse.sqrt(),
        r2_oos: 100.0 * (1.0 - mse / mse_naive),
        direction: has_view.then_some(100.0 * hits as f64 / moved.len() as f64),
        direction_ci: has_view.then(|| {
            let (low, high) = wilson(hits, moved.len());
            (100.0 * low, 100.0 * high)
        }),
        dm_stat: dm.map(|d| d.0),
        dm_p: dm.map(|d| d.1),
    }
}

/// Diebold-Mariano test on a loss difference: the statistic and its two-sided p-value.
/// Uses a Newey-West variance with five lags, since volatility clusters.
pub fn diebold_mariano(diff: &[f64]) -> (f64, f64) {
    const LAGS: usize = 5;
    let n = diff.len() as f64;
    let mean = diff.iter().sum::<f64>() / n;
    let autocov = |k: usize| (k..diff.len()).map(|i| (diff[i] - mean) * (diff[i - k] - mean)).sum::<f64>() / n;
    let variance =
        autocov(0) + 2.0 * (1..=LAGS).map(|k| (1.0 - k as f64 / (LAGS as f64 + 1.0)) * autocov(k)).sum::<f64>();
    let stat = mean / (variance / n).sqrt();
    (stat, 2.0 * (1.0 - normal_cdf(stat.abs())))
}

/// 95% Wilson interval for a proportion.
pub fn wilson(hits: usize, total: usize) -> (f64, f64) {
    const Z: f64 = 1.959964;
    let (n, p) = (total as f64, hits as f64 / total as f64);
    let scale = 1.0 + Z * Z / n;
    let centre = (p + Z * Z / (2.0 * n)) / scale;
    let half = Z * (p * (1.0 - p) / n + Z * Z / (4.0 * n * n)).sqrt() / scale;
    (centre - half, centre + half)
}

/// Standard normal CDF (Abramowitz and Stegun 26.2.17, error below 7.5e-8).
pub fn normal_cdf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.231_641_9 * x.abs());
    let poly =
        t * (0.319_381_530 + t * (-0.356_563_782 + t * (1.781_477_937 + t * (-1.821_255_978 + t * 1.330_274_429))));
    let tail = (-x * x / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt() * poly;
    if x >= 0.0 { 1.0 - tail } else { tail }
}

/// Pearson correlation.
pub fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma).powi(2);
        sbb += (y - mb).powi(2);
    }
    sab / (saa * sbb).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tolerance: f64) {
        assert!((a - b).abs() < tolerance, "{a} is not close to {b}");
    }

    #[test]
    fn normal_cdf_matches_known_values() {
        close(normal_cdf(0.0), 0.5, 1e-7);
        close(normal_cdf(1.959964), 0.975, 1e-6);
        close(normal_cdf(-1.0), 0.158655, 1e-6);
    }

    #[test]
    fn wilson_matches_a_known_value() {
        let (low, high) = wilson(50, 100);
        close(low, 0.4038, 1e-4);
        close(high, 0.5962, 1e-4);
    }

    #[test]
    fn a_perfect_forecast_scores_perfectly() {
        let actual = [0.01, -0.02, 0.005, -0.001];
        let m = evaluate("perfect", &[100.0; 4], &actual, &actual);
        close(m.rmse_usd, 0.0, 1e-12);
        close(m.r2_oos, 100.0, 1e-9);
        assert_eq!(m.direction, Some(100.0));
    }

    #[test]
    fn no_change_is_the_reference() {
        let m = evaluate("naive", &[100.0; 2], &[0.01, -0.01], &[0.0, 0.0]);
        close(m.r2_oos, 0.0, 1e-12);
        assert!(m.direction.is_none() && m.dm_p.is_none());
    }

    #[test]
    fn diebold_mariano_detects_a_consistent_loss() {
        let worse: Vec<f64> = (0..500).map(|i| 1.0 + (i as f64).sin()).collect();
        let (stat, p) = diebold_mariano(&worse);
        assert!(stat > 5.0 && p < 1e-3);
    }

    #[test]
    fn correlation_of_a_line_is_one() {
        close(correlation(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]), 1.0, 1e-12);
    }
}
