//! Features, targets and time-ordered splits.

use std::path::Path;

use anyhow::{Result, ensure};
use chrono::{Datelike, NaiveDate};

use crate::market::{self, Bar, DRIVERS, GOLD};

/// Trading days of history needed before the slowest feature is defined.
const WARMUP: usize = 21;

/// How many of the leading feature columns come from gold alone.
pub const GOLD_FEATURES: usize = 5;

/// Daily table aligned on gold's trading days.
#[derive(Debug, Clone)]
pub struct Dataset {
    pub dates: Vec<NaiveDate>,
    /// Gold closing price.
    pub close: Vec<f64>,
    /// `features[day][column]`; the first [`GOLD_FEATURES`] columns use gold only.
    pub features: Vec<Vec<f64>>,
    pub names: Vec<String>,
    /// Same-day moves of gold followed by each driver, for descriptive charts only.
    pub moves: Vec<Vec<f64>>,
}

/// Last known close on or before each date. `None` until the series starts.
fn align(bars: &[Bar], dates: &[NaiveDate]) -> Vec<Option<f64>> {
    let mut next = 0;
    let mut last = None;
    dates
        .iter()
        .map(|date| {
            while next < bars.len() && bars[next].date <= *date {
                // WTI closed below zero in April 2020, where log returns are undefined.
                if bars[next].close > 0.0 {
                    last = Some(bars[next].close);
                }
                next += 1;
            }
            last
        })
        .collect()
}

fn mean_std(x: &[f64]) -> (f64, f64) {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
    (mean, var.sqrt())
}

impl Dataset {
    /// Loads cached data. `driver_lag` delays the other markets by that many days.
    pub fn load(dir: &Path, driver_lag: usize) -> Result<Self> {
        let gold = market::load(dir, GOLD)?;
        let drivers = DRIVERS.iter().map(|&a| Ok((a.id, market::load(dir, a)?))).collect::<Result<Vec<_>>>()?;
        Self::build(&gold, &drivers, driver_lag)
    }

    /// Builds the table.
    ///
    /// Gold's daily close is set early in the afternoon, New York time, while stocks,
    /// oil and the dollar trade for hours longer. Their same-day close therefore holds
    /// information from *after* the gold close, so experiments use `driver_lag = 1`.
    pub fn build(gold: &[Bar], drivers: &[(&str, Vec<Bar>)], driver_lag: usize) -> Result<Self> {
        let all_dates: Vec<_> = gold.iter().map(|b| b.date).collect();
        let aligned: Vec<_> = drivers.iter().map(|(_, bars)| align(bars, &all_dates)).collect();

        // Start when every driver has the history that its first feature needs.
        let first_known =
            aligned.iter().map(|s| s.iter().position(Option::is_some).unwrap_or(gold.len())).max().unwrap_or(0);
        let start = WARMUP.max(first_known + 1 + driver_lag);
        ensure!(start < gold.len(), "not enough overlapping history");

        let mut names: Vec<String> =
            ["gold_return", "gold_mom5", "gold_mom20", "gold_vol20", "gold_range"].map(String::from).into();
        names.extend(drivers.iter().map(|(id, _)| format!("{id}_move")));

        let ret = |i: usize| (gold[i].close / gold[i - 1].close).ln();
        // A yield is already a rate, so its move is a plain difference.
        let driver_move = |k: usize, i: usize| {
            let (now, before) = (aligned[k][i].unwrap(), aligned[k][i - 1].unwrap());
            if drivers[k].0 == "yield10y" { now - before } else { (now / before).ln() }
        };

        let mut table = Self { dates: vec![], close: vec![], features: vec![], names, moves: vec![] };
        for i in start..gold.len() {
            let month: Vec<f64> = (i - 19..=i).map(ret).collect();
            let mut row = vec![
                ret(i),
                (gold[i].close / gold[i - 5].close).ln(),
                (gold[i].close / gold[i - 20].close).ln(),
                mean_std(&month).1,
                (gold[i].high - gold[i].low) / gold[i].close,
            ];
            row.extend((0..drivers.len()).map(|k| driver_move(k, i - driver_lag)));
            let mut moves = vec![ret(i)];
            moves.extend((0..drivers.len()).map(|k| driver_move(k, i)));

            table.dates.push(gold[i].date);
            table.close.push(gold[i].close);
            table.features.push(row);
            table.moves.push(moves);
        }
        Ok(table)
    }

    pub fn len(&self) -> usize {
        self.dates.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dates.is_empty()
    }

    /// Log return from day `t` to day `t + 1`, which is what the models forecast on day `t`.
    pub fn target(&self, t: usize) -> f64 {
        (self.close[t + 1] / self.close[t]).ln()
    }
}

/// Forecast origins (day indices) for one walk-forward step.
#[derive(Debug, Clone)]
pub struct Fold {
    pub label: String,
    pub train: Vec<usize>,
    pub valid: Vec<usize>,
    pub test: Vec<usize>,
}

/// One fold per calendar year: everything before the year is used for fitting, with its
/// last `valid_days` held out for early stopping, and the year itself is the test.
///
/// Samples are assigned by the date being *forecast*, so no training target falls in a
/// later split.
pub fn yearly_folds(data: &Dataset, first_year: i32, window: usize, valid_days: usize) -> Result<Vec<Fold>> {
    let origins: Vec<usize> = (window - 1..data.len().saturating_sub(1)).collect();
    let year = |t: usize| data.dates[t + 1].year();
    let last_year = origins.last().map_or(first_year, |&t| year(t));
    let mut folds = Vec::new();
    for y in first_year..=last_year {
        let past: Vec<usize> = origins.iter().copied().filter(|&t| year(t) < y).collect();
        ensure!(past.len() > 2 * valid_days, "not enough history before {y}");
        let (train, valid) = past.split_at(past.len() - valid_days);
        folds.push(Fold {
            label: y.to_string(),
            train: train.to_vec(),
            valid: valid.to_vec(),
            test: origins.iter().copied().filter(|&t| year(t) == y).collect(),
        });
    }
    Ok(folds)
}

/// Per-column mean and standard deviation, fitted on training rows only.
#[derive(Debug, Clone)]
pub struct Scaler {
    columns: Vec<(f64, f64)>,
}

impl Scaler {
    pub fn fit(rows: &[Vec<f64>]) -> Self {
        let columns = (0..rows[0].len())
            .map(|c| {
                let (mean, std) = mean_std(&rows.iter().map(|r| r[c]).collect::<Vec<_>>());
                (mean, std.max(1e-12))
            })
            .collect();
        Self { columns }
    }

    /// Standardises a row, limiting extreme values to five standard deviations.
    pub fn transform(&self, row: &[f64]) -> Vec<f32> {
        row.iter().zip(&self.columns).map(|(v, (mean, std))| ((v - mean) / std).clamp(-5.0, 5.0) as f32).collect()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Deterministic, wiggly series that starts in January 2010.
    pub(crate) fn bars(n: usize, phase: f64) -> Vec<Bar> {
        let start = NaiveDate::from_ymd_opt(2010, 1, 1).unwrap();
        (0..n)
            .map(|i| {
                let close = 100.0 + 0.01 * i as f64 + 5.0 * (i as f64 * 0.7 + phase).sin();
                Bar { date: start + chrono::Days::new(i as u64), high: close + 1.0, low: close - 1.0, close }
            })
            .collect()
    }

    #[test]
    fn features_never_use_the_future() {
        let (gold, silver) = (bars(200, 0.0), bars(200, 1.0));
        let full = Dataset::build(&gold, &[("silver", silver.clone())], 1).unwrap();
        let cut = Dataset::build(&gold[..150], &[("silver", silver)], 1).unwrap();
        assert_eq!(cut.features[..], full.features[..cut.len()]);
    }

    #[test]
    fn drivers_are_lagged() {
        let drivers = [("silver", bars(100, 1.0))];
        let same_day = Dataset::build(&bars(100, 0.0), &drivers, 0).unwrap();
        let lagged = Dataset::build(&bars(100, 0.0), &drivers, 1).unwrap();
        assert_eq!(lagged.features[10][GOLD_FEATURES], same_day.features[9][GOLD_FEATURES]);
        assert_eq!(lagged.features[10][0], same_day.features[10][0]);
    }

    #[test]
    fn align_carries_the_last_positive_close_forward() {
        let mut series = bars(4, 0.0);
        series[2].close = -37.6;
        let dates: Vec<_> = bars(5, 0.0).iter().map(|b| b.date).collect();
        let out = align(&series[1..], &dates);
        assert_eq!(
            out,
            [None, Some(series[1].close), Some(series[1].close), Some(series[3].close), Some(series[3].close)]
        );
    }

    #[test]
    fn folds_are_ordered_and_cover_every_test_day_once() {
        let data = Dataset::build(&bars(1500, 0.0), &[], 1).unwrap();
        let folds = yearly_folds(&data, 2012, 20, 100).unwrap();
        let mut tested: Vec<usize> = Vec::new();
        for fold in &folds {
            assert!(fold.train.last() < fold.valid.first());
            assert!(fold.valid.last() < fold.test.first());
            assert!(fold.test.iter().all(|&t| data.dates[t + 1].year().to_string() == fold.label));
            tested.extend(&fold.test);
        }
        assert!(tested.windows(2).all(|w| w[1] == w[0] + 1));
        assert_eq!(*tested.last().unwrap(), data.len() - 2);
    }

    #[test]
    fn scaler_standardises_and_clips() {
        let rows = vec![vec![1.0, 7.0], vec![3.0, 7.0]];
        let scaler = Scaler::fit(&rows);
        assert_eq!(scaler.transform(&[3.0, 7.0]), [1.0, 0.0]);
        assert_eq!(scaler.transform(&[1e9, 7.0])[0], 5.0);
    }
}
